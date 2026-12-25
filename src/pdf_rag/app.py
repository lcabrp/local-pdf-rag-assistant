import json
import os
import re
import threading
from tkinter import filedialog, messagebox

import customtkinter as ctk
import pymupdf
from dotenv import load_dotenv

from pdf_rag.database_builder import DatabaseBuilder
from pdf_rag.document_handler import DocumentHandler
from pdf_rag.llm_client import LocalFirstLLMClient

_LABEL_NUMBER = re.compile(r"\d+")
_MAX_CHAT_HISTORY = 3
_MAX_ANSWER_CACHE = 64
_FULL_OCR_WARN_PAGES = 100
_FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(it|its|that|this|they|them|those|these|there)\b", re.IGNORECASE
)
_FOLLOWUP_LEAD_RE = re.compile(
    r"^(what about|how about|and\b|why\b|does\b|can\b|is\b|do\b|what else\b)",
    re.IGNORECASE,
)

# Load environment variables from .env file (used for OpenAI cloud fallback and optional Ollama overrides)
load_dotenv()


class AIHelperApp:
    def __init__(self, root):
        """
        Initialize the GUI application.
        """
        self.root = root
        self.root.title("Local PDF RAG Assistant")
        self.chat_history: list[tuple[str, str]] = []
        self._answer_cache: dict[tuple, dict] = {}
        self._index_revision: int = 0
        self._is_busy = False
        self.setup_gui()

        # Initialize modules
        self.doc_handler = None
        self.db_builder = DatabaseBuilder(index_dir="index")
        self.llm_client = LocalFirstLLMClient()

    def _ui(self, fn) -> None:
        """Schedule a UI mutation safely on Tkinter's main event loop."""
        self.root.after(0, fn)

    def _append_text(self, text: str) -> None:
        """Append text to the output pane and auto-scroll to the latest token."""

        def _insert() -> None:
            self.answer_text.insert("end", text)
            self.answer_text.see("end")

        self._ui(_insert)

    def _set_busy(self, busy: bool) -> None:
        """Disable action buttons while a background index or LLM job is running."""
        self._is_busy = busy
        state = "disabled" if busy else "normal"
        self._ui(
            lambda: (
                self.dir_button.configure(state=state),
                self.answer_button.configure(state=state),
            )
        )

    def _record_turn(self, query: str, answer: str) -> None:
        """Store a compact rolling window of recent Q&A turns for follow-up context."""
        self.chat_history.append((query, answer))
        if len(self.chat_history) > _MAX_CHAT_HISTORY:
            self.chat_history = self.chat_history[-_MAX_CHAT_HISTORY:]

    def clear_history(self) -> None:
        """Reset multi-turn follow-up memory."""
        self.chat_history.clear()
        self._append_text("\n🧹 Cleared follow-up conversation history.\n")

    @staticmethod
    def _build_retrieval_query(query: str, history: list[tuple[str, str]]) -> str:
        """Contextualize short or pronoun-heavy follow-ups with the prior user question.

        Why prepend the previous question instead of passing raw history to retrieval:
        Asking "Does it preserve order?" fails BM25/FAISS alone because "it" has no
        semantic meaning. Prepending the last question keeps retrieval grounded in
        the active topic with zero extra LLM calls, while leaving standalone questions
        untouched.
        """
        stripped = query.strip()
        if not history or not stripped:
            return stripped
        is_followup = (
            len(stripped.split()) <= 7
            or bool(_FOLLOWUP_PRONOUN_RE.search(stripped))
            or bool(_FOLLOWUP_LEAD_RE.search(stripped))
        )
        if not is_followup:
            return stripped
        last_question = history[-1][0].strip()
        return f"{last_question} {stripped}" if last_question else stripped

    def setup_gui(self):
        """
        Build the modern CustomTkinter card layout with Dark/Light mode and HiDPI scaling.
        """
        self.root.geometry("780x660")
        self.root.minsize(640, 520)

        def _switch_theme(choice: str) -> None:
            ctk.set_appearance_mode(choice.lower())

        main_frame = ctk.CTkFrame(self.root, fg_color="transparent")
        main_frame.pack(fill="both", expand=True, padx=16, pady=16)

        # Header row with app title and Dark / Light theme switcher
        header = ctk.CTkFrame(main_frame, fg_color="transparent")
        header.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(
            header,
            text="Local PDF RAG Assistant",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
        ).pack(side="left")
        self.theme_switch = ctk.CTkSegmentedButton(
            header,
            values=["Dark", "Light"],
            command=_switch_theme,
            width=120,
        )
        self.theme_switch.set("Dark")
        self.theme_switch.pack(side="right")

        # Document Library card
        self.doc_frame = ctk.CTkFrame(main_frame, corner_radius=10)
        self.doc_frame.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(
            self.doc_frame,
            text="Document Library",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(10, 4))

        doc_row = ctk.CTkFrame(self.doc_frame, fg_color="transparent")
        doc_row.pack(fill="x", padx=12)
        self.dir_button = ctk.CTkButton(
            doc_row,
            text="Browse Folder",
            width=130,
            corner_radius=8,
            command=self.load_directory,
        )
        self.dir_button.pack(side="left", padx=(0, 10))
        self.folder_status_label = ctk.CTkLabel(doc_row, text="No folder loaded yet")
        self.folder_status_label.pack(side="left")

        # Default (False) uses "auto" OCR: fast PyMuPDF on digital pages + automatic
        # Nemotron-3.5-Parse fallback on scanned pages (< 50 chars). Checking this
        # forces "full" Nemotron parsing on every page (preserves tables, slower).
        self.full_ocr_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            self.doc_frame,
            text="Full OCR / Table Parse (Nemotron — slower, best for small PDFs)",
            variable=self.full_ocr_var,
            corner_radius=6,
        ).pack(anchor="w", padx=12, pady=(8, 10))

        self.progress_bar = ctk.CTkProgressBar(self.doc_frame)
        self.progress_bar.set(0.0)

        # Ask Your Documents card
        query_frame = ctk.CTkFrame(main_frame, corner_radius=10)
        query_frame.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(
            query_frame,
            text="Ask Your Documents",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(10, 4))

        self.query_entry = ctk.CTkEntry(
            query_frame,
            height=34,
            corner_radius=8,
            placeholder_text="Ask a question about your PDFs...",
        )
        self.query_entry.pack(fill="x", padx=12, pady=(0, 8))
        self.query_entry.bind("<Return>", lambda _event: self.ask_question())

        # Grounding & retrieval-inspection controls
        options_row1 = ctk.CTkFrame(query_frame, fg_color="transparent")
        options_row1.pack(fill="x", padx=12, pady=(0, 6))
        self.strict_docs_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            options_row1,
            text="Documents only (refuse if not found)",
            variable=self.strict_docs_var,
            corner_radius=6,
        ).pack(side="left", padx=(0, 14))
        self.show_chunks_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            options_row1,
            text="Show retrieved passages",
            variable=self.show_chunks_var,
            corner_radius=6,
        ).pack(side="left", padx=(0, 14))
        self.expand_query_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            options_row1,
            text="Expand query (Multi-Query)",
            variable=self.expand_query_var,
            corner_radius=6,
        ).pack(side="left")

        options_row2 = ctk.CTkFrame(query_frame, fg_color="transparent")
        options_row2.pack(fill="x", padx=12, pady=(0, 10))
        self.follow_up_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(
            options_row2,
            text="Follow-up memory (multi-turn)",
            variable=self.follow_up_var,
            corner_radius=6,
        ).pack(side="left")

        buttons_frame = ctk.CTkFrame(query_frame, fg_color="transparent")
        buttons_frame.pack(fill="x", padx=12, pady=(0, 12))
        self.answer_button = ctk.CTkButton(
            buttons_frame,
            text="Get Answer",
            width=130,
            corner_radius=8,
            command=self.ask_question,
        )
        self.answer_button.pack(side="left", padx=(0, 8))
        self.clear_history_button = ctk.CTkButton(
            buttons_frame,
            text="Clear History",
            width=120,
            corner_radius=8,
            fg_color="transparent",
            border_width=1,
            text_color=("gray10", "gray90"),
            command=self.clear_history,
        )
        self.clear_history_button.pack(side="left")

        self.answer_text = ctk.CTkTextbox(
            main_frame,
            wrap="word",
            corner_radius=10,
            font=ctk.CTkFont(family="Segoe UI", size=13),
        )
        self.answer_text.pack(fill="both", expand=True)

    @staticmethod
    def _count_pdf_pages(pdf_paths: list[str]) -> int:
        """Fast metadata-only page count across a list of PDFs for Full OCR time warnings."""
        total = 0
        for path in pdf_paths:
            try:
                with pymupdf.open(path) as doc:
                    total += len(doc)
            except (RuntimeError, OSError):
                continue
        return total

    @staticmethod
    def _format_eta_range(page_count: int) -> str:
        """Format a realistic Full OCR time range (~5-15 s/page on laptop GPU)."""
        low_min = max(1, round(page_count * 5 / 60))
        high_min = max(low_min, round(page_count * 15 / 60))
        if high_min < 60:
            return f"~{low_min}-{high_min} min"
        return f"~{low_min / 60:.1f}-{high_min / 60:.1f} hours"

    def load_directory(self):
        """
        Loads and incrementally indexes the selected directory on a background thread
        so the UI stays responsive during PDF extraction, OCR, and embedding.
        """
        if self._is_busy:
            return
        dir_path = filedialog.askdirectory()
        if not dir_path:
            return

        full_ocr = self.full_ocr_var.get()
        ocr_mode = "full" if full_ocr else "auto"
        handler = DocumentHandler(base_dir=dir_path, ocr_mode=ocr_mode)

        if full_ocr:
            pdf_paths = handler.get_all_pdf_paths()
            total_pages = self._count_pdf_pages(pdf_paths)
            if total_pages > _FULL_OCR_WARN_PAGES:
                eta = self._format_eta_range(total_pages)
                proceed = messagebox.askyesno(
                    "Full OCR Confirmation",
                    f"Full OCR (Nemotron) will parse every page of {len(pdf_paths)} PDF(s) "
                    f"({total_pages:,} total pages).\n\n"
                    f"Estimated time on a laptop GPU: {eta}.\n\n"
                    "Tip: Uncheck 'Full OCR' to use fast 'auto' mode (PyMuPDF for digital pages, "
                    "Nemotron only for scanned/image pages).\n\n"
                    "Continue with Full OCR?",
                )
                if not proceed:
                    self._append_text(
                        f"⏹ Cancelled Full OCR ({total_pages:,} pages). "
                        "Uncheck 'Full OCR' for fast auto ingestion.\n"
                    )
                    return

        self.doc_handler = handler
        self.chat_history.clear()

        folder_name = os.path.basename(dir_path) or dir_path
        self.folder_status_label.configure(text=f"Loading {folder_name}...")
        self.progress_bar.set(0.0)
        self.progress_bar.pack(fill="x", padx=12, pady=(0, 12))
        self._set_busy(True)

        self._append_text("📂 Browsing and loading directory...\n")
        worker = threading.Thread(
            target=self._run_load_directory,
            args=(full_ocr, folder_name),
            daemon=True,
        )
        worker.start()

    def _run_load_directory(self, full_ocr: bool, folder_name: str) -> None:
        """Background worker for PDF discovery, MD5 diffing, OCR, and incremental indexing."""
        try:
            self._append_text("📄 Scanning for PDF files...\n")
            self._ui(lambda: self.progress_bar.set(0.33))
            pdf_paths = self.doc_handler.get_all_pdf_paths()
            self._append_text(f"✅ Found {len(pdf_paths)} PDFs in the directory.\n")

            self._append_text("📊 Checking for changes & managing index...\n")
            self._ui(lambda: self.progress_bar.set(0.66))

            missing_faiss = not os.path.exists(self.db_builder.index_file)
            missing_metadata = not os.path.exists(self.db_builder.metadata_file)
            diff = self.db_builder.diff_files(pdf_paths)

            if missing_faiss or missing_metadata or full_ocr or diff["full_rebuild"]:
                self._append_text(
                    "🔄 Full build needed. Extracting pages & building index...\n"
                )
                all_pages = []
                total_files = len(pdf_paths)
                try:
                    for file_idx, pdf_path in enumerate(pdf_paths, start=1):
                        fname = os.path.basename(pdf_path)
                        if full_ocr:
                            self._append_text(
                                f"  👁️ [{file_idx}/{total_files}] OCR parsing {fname}...\n"
                            )
                        else:
                            self._append_text(
                                f"  📄 [{file_idx}/{total_files}] Reading {fname}...\n"
                            )
                        pages = self.doc_handler.extract_pages_from_pdf(pdf_path)
                        all_pages.extend(pages)
                        frac = file_idx / max(1, total_files)
                        self._ui(lambda f=frac: self.progress_bar.set(f * 0.85))
                finally:
                    # Guarantee Nemotron (~1.44 GB VRAM) unloads before embeddings run
                    self.doc_handler.release_ocr_resources()

                if self.doc_handler.last_ocr_pages > 0:
                    self._append_text(
                        f"👁️ Nemotron OCR parsed {self.doc_handler.last_ocr_pages} "
                        "page(s) and released GPU VRAM.\n"
                    )

                self.db_builder.build_embeddings(all_pages, pdf_paths)
                self._index_revision += 1
                self._answer_cache.clear()
                self._ui(lambda: self.progress_bar.set(1.0))
                self._append_text("✅ Index built successfully.\n")
            elif diff["added"] or diff["modified"] or diff["removed"]:
                self._append_text(
                    f"⚡ Incremental update: +{len(diff['added'])} added, "
                    f"~{len(diff['modified'])} modified, -{len(diff['removed'])} removed "
                    f"({len(diff['unchanged'])} unchanged skipped).\n"
                )
                changed_paths = diff["added"] + diff["modified"]
                changed_pages = []
                total_changed = len(changed_paths)
                try:
                    for file_idx, pdf_path in enumerate(changed_paths, start=1):
                        fname = os.path.basename(pdf_path)
                        self._append_text(
                            f"  📄 [{file_idx}/{total_changed}] Updating {fname}...\n"
                        )
                        changed_pages.extend(
                            self.doc_handler.extract_pages_from_pdf(pdf_path)
                        )
                        frac = file_idx / max(1, total_changed)
                        self._ui(lambda f=frac: self.progress_bar.set(f * 0.85))
                finally:
                    self.doc_handler.release_ocr_resources()

                if self.doc_handler.last_ocr_pages > 0:
                    self._append_text(
                        f"👁️ Nemotron OCR parsed {self.doc_handler.last_ocr_pages} "
                        "page(s) and released GPU VRAM.\n"
                    )

                stats = self.db_builder.update_index_incrementally(
                    changed_pages,
                    pdf_paths,
                    removed_paths=diff["removed"],
                    modified_paths=diff["modified"],
                )
                self._index_revision += 1
                self._answer_cache.clear()
                self._ui(lambda: self.progress_bar.set(1.0))
                self._append_text(
                    f"✅ Index updated incrementally "
                    f"(kept {stats['kept_children']} existing, added {stats['added_children']} new chunks).\n"
                )
            else:
                self.db_builder.load_index()
                self._ui(lambda: self.progress_bar.set(1.0))
                self._append_text("✅ No changes detected. Loaded existing index.\n")

            pdf_count = len(pdf_paths)
            self._ui(
                lambda: self.folder_status_label.configure(
                    text=f"{folder_name} — {pdf_count} PDF(s) ready"
                )
            )
            # Pre-warm the Cross-Encoder reranker off-thread so the first question
            # does not pause to load weights onto GPU/CPU.
            threading.Thread(
                target=self.db_builder._get_reranker,
                daemon=True,
            ).start()
        except Exception as exc:  # noqa: BLE001
            self._append_text(f"⚠ Error loading directory: {exc}\n")
            self._ui(
                lambda: self.folder_status_label.configure(
                    text=f"Error loading {folder_name}"
                )
            )
        finally:
            self._ui(self.progress_bar.pack_forget)
            self._set_busy(False)

    def ask_question(self):
        """Validate input on the main thread and run retrieval + streaming LLM off-thread."""
        if self._is_busy:
            return
        query = self.query_entry.get().strip()

        if not query:
            self._append_text("❗ Please enter a valid question.\n")
            return

        if not self.doc_handler:
            self._append_text("❗ Please load documents before asking questions.\n")
            return

        expand_query = self.expand_query_var.get()
        strict_docs = self.strict_docs_var.get()
        show_chunks = self.show_chunks_var.get()
        follow_up = self.follow_up_var.get()
        history_snapshot = list(self.chat_history) if follow_up else []

        self._set_busy(True)
        worker = threading.Thread(
            target=self._run_ask_question,
            args=(query, expand_query, strict_docs, show_chunks, history_snapshot),
            daemon=True,
        )
        worker.start()

    def _run_ask_question(
        self,
        query: str,
        expand_query: bool,
        strict_docs: bool,
        show_chunks: bool,
        history: list[tuple[str, str]],
    ) -> None:
        # Multi-Stage Retrieval Pipeline:
        #   Stage 1 & 2: Hybrid Search (FAISS + Okapi BM25 merged via RRF, top 80 children)
        #   Stage 3:     Two-Tier Parent Expansion (up to 30 diverse 1,500-char parents, max 8/PDF)
        #   Stage 4:     MaxP Cross-Encoder Reranking (bge-reranker-base) on original query -> top 3 (<=3.5B) or 6 (8B+) diverse parents (max 2/PDF)
        try:
            retrieval_query = self._build_retrieval_query(query, history)
            if retrieval_query != query:
                self._append_text(f"\n🔗 Follow-up context: {retrieval_query}\n")

            cache_key = self._make_answer_cache_key(
                retrieval_query,
                expand_query=expand_query,
                strict_docs=strict_docs,
            )
            cached = self._answer_cache.get(cache_key)
            if cached is not None:
                self._render_cached_answer(query, cached, show_chunks=show_chunks)
                return

            extra_queries: list[str] = []
            if expand_query:
                extra_queries = self.llm_client.expand_query(
                    retrieval_query, max_variants=2
                )
                if extra_queries:
                    self._append_text(
                        f"\n🔀 Expanded queries: {' | '.join(extra_queries)}\n"
                    )

            max_parents = self.llm_client.recommended_max_parents()
            # Thresholds calibrated for BAAI/bge-reranker-base's [0.0, 1.0] sigmoid scale
            # (relevant technical hits score ~0.55-0.99; unrelated noise drops below ~0.25).
            matched_children, relevant_parents = self.db_builder.retrieve_for_query(
                retrieval_query,
                candidate_k=80,
                rerank_candidates=30,
                candidate_max_per_source=8,
                max_parents=max_parents,
                extra_queries=extra_queries or None,
                min_rerank_score=0.25,
                max_score_drop=0.60,
                max_per_source=2,
            )

            if not matched_children or not relevant_parents:
                if strict_docs:
                    self._append_text(
                        "\n🚫 No relevant passages found in the loaded PDFs. "
                        "Refusing to guess outside your documents.\n"
                    )
                else:
                    self._append_text(
                        "❗ No relevant document found. Fetching answer from LLM...\n"
                    )
                    self.fetch_openai_answer(query)
                return

            if show_chunks:
                self._append_text("\n🔎 Retrieved Parent Passages:\n")
                for pos, item in enumerate(relevant_parents, start=1):
                    source = item.get("source", "document")
                    page = item.get("page", 1)
                    snippet = item.get("text", "")[:220].replace("\n", " ")
                    self._append_text(f"  [{pos}] {source}, p.{page}: {snippet}...\n")

            # Stage 5: Stream grounded JSON answer + quote-verified page citations
            self.refine_with_openai(
                query,
                relevant_parents,
                history=history,
                strict_docs=strict_docs,
                cache_key=cache_key,
                extra_queries=extra_queries,
            )

        except Exception as e:  # noqa: BLE001
            self._append_text(f"⚠ Error searching index: {e}\n")
            if not strict_docs:
                self.fetch_openai_answer(query)
        finally:
            self._set_busy(False)

    def fetch_openai_answer(self, query):
        """
        Fetches a general-knowledge answer using local Ollama first (with OpenAI cloud
        fallback) when 'Documents only' is unchecked and the PDFs do not cover the topic.
        """
        try:
            stream_state = {"started": False}

            def _on_token(delta: str) -> None:
                if not stream_state["started"]:
                    stream_state["started"] = True
                    self._append_text(f"\n✨ Answer (general knowledge):\n{delta}")
                else:
                    self._append_text(delta)

            result = self.llm_client.chat(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions clearly and concisely.",
                    },
                    {"role": "user", "content": query},
                ],
                json_mode=False,
                on_token=_on_token,
            )
            model_badge = f"{result.provider}/{result.model}"
            if result.fallback_reason:
                model_badge += f" (fallback: {result.fallback_reason})"

            if stream_state["started"]:
                self._append_text("\n")
                if result.provider != "ollama":
                    self._append_text(
                        f"\n✨ Answer (general knowledge fallback):\n{result.content}\n"
                    )
            else:
                self._append_text(
                    f"\n✨ Answer (general knowledge):\n{result.content}\n"
                )
            self._append_text(f"🤖 Model: {model_badge}\n")
            self._ui(lambda: self._record_turn(query, str(result.content)))
        except Exception as e:  # noqa: BLE001
            self._append_text(f"⚠ Error fetching response from LLM: {e}\n")

    @staticmethod
    def _parse_confidence(value) -> float:
        """Parse confidence into [0.0, 1.0], handling small models that emit strings like 'High'."""
        if isinstance(value, (int, float)):
            return max(0.0, min(1.0, float(value)))
        if isinstance(value, str):
            text = value.strip().lower().rstrip("%")
            named = {"high": 0.85, "medium": 0.55, "moderate": 0.55, "low": 0.25}
            if text in named:
                return named[text]
            try:
                num = float(text)
                return max(0.0, min(1.0, num / 100.0 if num > 1.0 else num))
            except ValueError:
                return 0.0
        return 0.0

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Collapse whitespace and lowercase text for whitespace-insensitive quote checks."""
        return " ".join(text.lower().split())

    def _resolve_sources(self, labels, parent_records, quote: str | None = None):
        """Map the model's "[1]" labels back to real file & page citations, verified by quote.

        Why quote-verification helps compact local LLMs:
        Compact 2B-3B models sometimes extract the right answer from Passage [4] (or [1])
        while miscounting its bracket number as "[3]". When the model also returns a short
        verbatim `"quote"`, verifying which retrieved passages actually contain that quote
        deterministically drops stray labels and corrects label-counting errors.
        """
        if isinstance(labels, str):
            labels = [labels]
        elif not isinstance(labels, list):
            labels = []

        cited_positions: list[int] = []
        for label in labels:
            match = _LABEL_NUMBER.search(str(label))
            if match is None:
                continue
            position = int(match.group())
            if 1 <= position <= len(parent_records) and position not in cited_positions:
                cited_positions.append(position)

        final_positions = cited_positions
        if isinstance(quote, str):
            norm_quote = self._normalize_text(quote)
            if len(norm_quote) >= 12:
                quote_positions = []
                for pos, item in enumerate(parent_records, start=1):
                    text = item.get("text", "") if isinstance(item, dict) else str(item)
                    if norm_quote in self._normalize_text(text):
                        quote_positions.append(pos)
                if quote_positions:
                    verified = [p for p in cited_positions if p in quote_positions]
                    final_positions = verified or quote_positions

        resolved = []
        for position in final_positions:
            item = parent_records[position - 1]
            if isinstance(item, dict):
                citation = (
                    f"{item.get('source', 'document')}, page {item.get('page', 1)}"
                )
            else:
                citation = f"Passage [{position}]"
            if citation not in resolved:
                resolved.append(citation)
        return resolved

    def _make_answer_cache_key(
        self,
        retrieval_query: str,
        expand_query: bool,
        strict_docs: bool,
    ) -> tuple:
        """Build a session-local cache key invalidated automatically on index or setting changes."""
        model_name = self.llm_client.resolve_ollama_model()
        return (
            self._normalize_text(retrieval_query),
            self._index_revision,
            model_name,
            bool(expand_query),
            bool(strict_docs),
        )

    def _render_cached_answer(
        self, query: str, cached: dict, show_chunks: bool = False
    ) -> None:
        """Replay a verified in-memory answer immediately for an identical repeat question."""
        if cached.get("extra_queries"):
            self._append_text(
                f"\n🔀 Expanded queries: {' | '.join(cached['extra_queries'])}\n"
            )
        if show_chunks and cached.get("relevant_parents"):
            self._append_text("\n🔎 Retrieved Parent Passages:\n")
            for pos, item in enumerate(cached["relevant_parents"], start=1):
                source = item.get("source", "document")
                page = item.get("page", 1)
                snippet = item.get("text", "")[:220].replace("\n", " ")
                self._append_text(f"  [{pos}] {source}, p.{page}: {snippet}...\n")
        self._append_text(f"\n✨ Answer (cached):\n{cached['answer']}\n")
        self._append_text(f"🤖 Model: {cached['model_badge']}\n")
        self._append_text(f"📊 Confidence: {cached['confidence']:.0%}\n")
        sources = cached.get("sources") or []
        if sources:
            self._append_text(f"📚 Sources: {'; '.join(sources)}\n")
        else:
            self._append_text("📚 Sources: None cited\n")
        self._ui(lambda: self._record_turn(query, str(cached["answer"])))

    def refine_with_openai(
        self,
        query,
        relevant_parents,
        history: list[tuple[str, str]] | None = None,
        strict_docs: bool = True,
        cache_key: tuple | None = None,
        extra_queries: list[str] | None = None,
    ):
        """
        Synthesizes an answer from the retrieved parent contexts using JSON mode,
        streaming readable `"answer"` tokens live while returning a confidence score
        and quote-verified page-level citations.
        """
        try:
            passages = []
            # Why `=== Passage [pos] ===` + `Key excerpt:` + closing delimiters:
            # Small local LLMs can miscount bare `[1]` labels amid Python list literals
            # (`[1, 2, 3]`) or get distracted by unrelated code at the top of a 1,500-char
            # parent. Highlighting the highest-scoring MaxP `matched_span` and closing
            # each block explicitly keeps 2B-3B models focused on the right evidence.
            for pos, item in enumerate(relevant_parents, start=1):
                header = f"=== Passage [{pos}] ==="
                footer = f"=== End Passage [{pos}] ==="
                if isinstance(item, dict):
                    text = item.get("text", "")
                    matched_span = str(item.get("matched_span", "")).strip()
                    if matched_span and len(matched_span) < len(text) - 40:
                        passages.append(
                            f"{header}\nKey excerpt: {matched_span}\n\n{text}\n{footer}"
                        )
                    else:
                        passages.append(f"{header}\n{text}\n{footer}")
                else:
                    passages.append(f"{header}\n{item}\n{footer}")
            context = "\n\n".join(passages)

            history_block = ""
            if history:
                lines = [
                    f"- User: {prev_q}\n  Assistant: {prev_a[:240]}"
                    for prev_q, prev_a in history[-2:]
                ]
                history_block = (
                    "Recent conversation (context for follow-ups only; facts must come from Passages):\n"
                    + "\n".join(lines)
                    + "\n\n"
                )

            prompt = f"""Answer the question using only the numbered passages below.

{history_block}Passages:
{context}

Question: {query}

Rules:
- Use ONLY the passages. NEVER answer from outside knowledge. If the passages do not contain the answer, set "answer" to "Not found in the provided documents.", "quote" to "", "sources" to [], and "confidence" to 0.0.
- "quote" is one short verbatim phrase copied from the passage that supports your answer (or "" if not found).
- "sources" must repeat the bracket labels you used, exactly as written, for example ["[1]", "[2]"]. Never invent a label.
- "confidence" is a number between 0 and 1 saying how well the passages support the answer.
- Reply with a single JSON object and nothing else.

Response format:
{{"answer": "text", "quote": "verbatim phrase", "sources": ["[1]"], "confidence": 0.9}}"""

            stream_state = {"started": False}

            def _on_token(delta: str) -> None:
                if not stream_state["started"]:
                    stream_state["started"] = True
                    self._append_text(f"\n✨ Answer:\n{delta}")
                else:
                    self._append_text(delta)

            llm_result = self.llm_client.chat(
                messages=[{"role": "user", "content": prompt}],
                json_mode=True,
                on_token=_on_token,
            )
            raw = llm_result.content or "{}"
            parsed = json.loads(raw)

            answer = parsed.get("answer", raw)
            raw_sources = parsed.get("sources", [])
            raw_quote = parsed.get("quote")
            confidence = self._parse_confidence(parsed.get("confidence", 0.0))
            # Never print a stray page citation on a 0% confidence refusal
            sources = (
                []
                if confidence <= 0.0
                else self._resolve_sources(
                    raw_sources, relevant_parents, quote=raw_quote
                )
            )

            if confidence <= 0.0 and not strict_docs:
                if stream_state["started"]:
                    self._append_text("\n")
                self._append_text(
                    'ℹ Not found in loaded PDFs — answering from general LLM knowledge ("Documents only" is unchecked)...\n'
                )
                self.fetch_openai_answer(query)
                return

            model_badge = f"{llm_result.provider}/{llm_result.model}"
            if llm_result.fallback_reason:
                model_badge += f" (fallback: {llm_result.fallback_reason})"

            unverified_in_docs = strict_docs and (confidence <= 0.0 or not sources)

            if stream_state["started"]:
                self._append_text("\n")
                if unverified_in_docs:
                    self._append_text(
                        "⚠ Grounding check: Not verified in the loaded PDFs "
                        "(0% confidence / no cited passage). Try enabling "
                        '"Expand query (Multi-Query)" or unchecking "Documents only".\n'
                    )
                elif llm_result.provider != "ollama":
                    self._append_text(f"\n✨ Answer (fallback verified):\n{answer}\n")
            else:
                displayed_answer = (
                    "Not found in the provided documents."
                    if unverified_in_docs
                    else answer
                )
                self._append_text(f"\n✨ Answer:\n{displayed_answer}\n")

            self._append_text(f"🤖 Model: {model_badge}\n")
            self._append_text(f"📊 Confidence: {confidence:.0%}\n")
            if sources and not unverified_in_docs:
                self._append_text(f"📚 Sources: {'; '.join(sources)}\n")
            else:
                self._append_text("📚 Sources: None cited\n")

            if confidence > 0.0 and not unverified_in_docs:
                self._ui(lambda: self._record_turn(query, str(answer)))
                if cache_key is not None and hasattr(self, "_answer_cache"):
                    if len(self._answer_cache) >= _MAX_ANSWER_CACHE:
                        oldest_key = next(iter(self._answer_cache))
                        self._answer_cache.pop(oldest_key, None)
                    self._answer_cache[cache_key] = {
                        "answer": answer,
                        "model_badge": model_badge,
                        "confidence": confidence,
                        "sources": sources,
                        "extra_queries": list(extra_queries or []),
                        "relevant_parents": list(relevant_parents),
                    }
        except Exception as e:  # noqa: BLE001
            self._append_text(f"⚠ Error refining answer with LLM: {e}\n")


def main():
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    root = ctk.CTk()
    AIHelperApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
