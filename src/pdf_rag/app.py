import json
import os
import re
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from dotenv import load_dotenv

from pdf_rag.database_builder import DatabaseBuilder
from pdf_rag.document_handler import DocumentHandler
from pdf_rag.llm_client import LocalFirstLLMClient

_LABEL_NUMBER = re.compile(r"\d+")
_MAX_CHAT_HISTORY = 3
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
            self.answer_text.insert(tk.END, text)
            self.answer_text.see(tk.END)

        self._ui(_insert)

    def _set_busy(self, busy: bool) -> None:
        """Disable action buttons while a background index or LLM job is running."""
        self._is_busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self._ui(
            lambda: (
                self.dir_button.config(state=state),
                self.answer_button.config(state=state),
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
        Sets up the GUI components.
        """
        tk.Label(self.root, text="Select Document Directory:").pack(pady=10)
        self.dir_button = tk.Button(
            self.root, text="Browse", command=self.load_directory
        )
        self.dir_button.pack(pady=5)

        # Default (False) uses "auto" OCR: fast PyMuPDF on digital pages + automatic
        # Nemotron-3.5-Parse fallback on scanned pages (< 50 chars). Checking this
        # forces "full" Nemotron parsing on every page (preserves tables, slower).
        self.full_ocr_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            self.root,
            text="Full OCR / Table Parse (Nemotron — slower, best for small PDFs)",
            variable=self.full_ocr_var,
        ).pack(pady=2)

        self.query_label = tk.Label(self.root, text="Ask your question:")
        self.query_label.pack(pady=10)
        self.query_entry = tk.Entry(self.root, width=50)
        self.query_entry.pack(pady=5)

        # Grounding & retrieval-inspection controls:
        # - strict_docs_var: refuses to answer from general LLM weights when no PDF chunk matches
        # - show_chunks_var: prints the top retrieved parents so retrieval vs. generation errors are visible
        # - expand_query_var: uses the LLM to generate 2 synonym/concept queries before FAISS + BM25 search
        options_frame = tk.Frame(self.root)
        options_frame.pack(pady=2)
        self.strict_docs_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            options_frame,
            text="Documents only (refuse if not found)",
            variable=self.strict_docs_var,
        ).pack(side=tk.LEFT, padx=6)
        self.show_chunks_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            options_frame,
            text="Show retrieved passages",
            variable=self.show_chunks_var,
        ).pack(side=tk.LEFT, padx=6)
        self.expand_query_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            options_frame,
            text="Expand query (Multi-Query)",
            variable=self.expand_query_var,
        ).pack(side=tk.LEFT, padx=6)

        options_row2 = tk.Frame(self.root)
        options_row2.pack(pady=1)
        self.follow_up_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            options_row2,
            text="Follow-up memory (multi-turn)",
            variable=self.follow_up_var,
        ).pack(side=tk.LEFT, padx=6)

        buttons_frame = tk.Frame(self.root)
        buttons_frame.pack(pady=10)
        self.answer_button = tk.Button(
            buttons_frame, text="Get Answer", command=self.ask_question
        )
        self.answer_button.pack(side=tk.LEFT, padx=6)
        self.clear_history_button = tk.Button(
            buttons_frame, text="Clear History", command=self.clear_history
        )
        self.clear_history_button.pack(side=tk.LEFT, padx=6)

        self.answer_text = tk.Text(self.root, height=12, width=70)
        self.answer_text.pack(pady=10)

    def load_directory(self):
        """
        Loads and incrementally indexes the selected directory on a background thread
        so Tkinter stays responsive during PDF extraction, OCR, and embedding.
        """
        if self._is_busy:
            return
        dir_path = filedialog.askdirectory()
        if not dir_path:
            return

        ocr_mode = "full" if self.full_ocr_var.get() else "auto"
        full_ocr = self.full_ocr_var.get()
        self.doc_handler = DocumentHandler(base_dir=dir_path, ocr_mode=ocr_mode)
        self.chat_history.clear()

        progress_bar = ttk.Progressbar(
            self.root, orient="horizontal", length=300, mode="determinate"
        )
        progress_bar.pack(pady=10)
        progress_bar["maximum"] = 3
        self._set_busy(True)

        self._append_text("📂 Browsing and loading directory...\n")
        worker = threading.Thread(
            target=self._run_load_directory,
            args=(full_ocr, progress_bar),
            daemon=True,
        )
        worker.start()

    def _run_load_directory(
        self, full_ocr: bool, progress_bar: ttk.Progressbar
    ) -> None:
        """Background worker for PDF discovery, MD5 diffing, OCR, and incremental indexing."""
        try:
            self._append_text("📄 Scanning for PDF files...\n")
            self._ui(lambda: progress_bar.config(value=1))
            pdf_paths = self.doc_handler.get_all_pdf_paths()
            self._append_text(f"✅ Found {len(pdf_paths)} PDFs in the directory.\n")

            self._append_text("📊 Checking for changes & managing index...\n")
            self._ui(lambda: progress_bar.config(value=2))

            missing_faiss = not os.path.exists(self.db_builder.index_file)
            missing_metadata = not os.path.exists(self.db_builder.metadata_file)
            diff = self.db_builder.diff_files(pdf_paths)

            if missing_faiss or missing_metadata or full_ocr or diff["full_rebuild"]:
                self._append_text(
                    "🔄 Full build needed. Extracting pages & building index...\n"
                )
                self._ui(lambda: progress_bar.config(value=3))
                all_pages = []
                try:
                    for pdf_path in pdf_paths:
                        pages = self.doc_handler.extract_pages_from_pdf(pdf_path)
                        all_pages.extend(pages)
                finally:
                    # Guarantee Nemotron (~1.44 GB VRAM) unloads before embeddings run
                    self.doc_handler.release_ocr_resources()

                if self.doc_handler.last_ocr_pages > 0:
                    self._append_text(
                        f"👁️ Nemotron OCR parsed {self.doc_handler.last_ocr_pages} "
                        "page(s) and released GPU VRAM.\n"
                    )

                self.db_builder.build_embeddings(all_pages, pdf_paths)
                self._append_text("✅ Index built successfully.\n")
            elif diff["added"] or diff["modified"] or diff["removed"]:
                self._append_text(
                    f"⚡ Incremental update: +{len(diff['added'])} added, "
                    f"~{len(diff['modified'])} modified, -{len(diff['removed'])} removed "
                    f"({len(diff['unchanged'])} unchanged skipped).\n"
                )
                self._ui(lambda: progress_bar.config(value=3))
                changed_paths = diff["added"] + diff["modified"]
                changed_pages = []
                try:
                    for pdf_path in changed_paths:
                        changed_pages.extend(
                            self.doc_handler.extract_pages_from_pdf(pdf_path)
                        )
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
                self._append_text(
                    f"✅ Index updated incrementally "
                    f"(kept {stats['kept_children']} existing, added {stats['added_children']} new chunks).\n"
                )
            else:
                self._ui(lambda: progress_bar.config(value=3))
                self.db_builder.load_index()
                self._append_text("✅ No changes detected. Loaded existing index.\n")
        except Exception as exc:  # noqa: BLE001
            self._append_text(f"⚠ Error loading directory: {exc}\n")
        finally:
            self._ui(progress_bar.destroy)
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
        #   Stage 1 & 2: Hybrid Search (FAISS + Okapi BM25 merged via RRF, top 50 children)
        #   Stage 3:     Two-Tier Parent Expansion (maps child hits -> up to 15 unique 1,500-char parents)
        #   Stage 4:     MaxP Cross-Encoder Reranking (scores (query, child_span) pairs on GPU -> top 3-4 parents)
        try:
            retrieval_query = self._build_retrieval_query(query, history)
            if retrieval_query != query:
                self._append_text(f"\n🔗 Follow-up context: {retrieval_query}\n")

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
            matched_children, relevant_parents = self.db_builder.retrieve_for_query(
                retrieval_query,
                candidate_k=50,
                rerank_candidates=15,
                max_parents=max_parents,
                extra_queries=extra_queries or None,
                min_rerank_score=0.0,
                max_score_drop=3.0,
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
                query, relevant_parents, history=history, strict_docs=strict_docs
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

    def refine_with_openai(
        self,
        query,
        relevant_parents,
        history: list[tuple[str, str]] | None = None,
        strict_docs: bool = True,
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
- Use only the passages. If they do not contain the answer, say so plainly and return an empty sources list.
- "quote" is one short verbatim phrase copied from the passage that supports your answer (or "" if not found).
- "sources" must repeat the bracket labels you used, exactly as written, for example ["[1]", "[2]"]. Never invent a label.
- "confidence" is a number between 0 and 1 saying how well the passages support the answer.
- Reply with a single JSON object and nothing else.

Response format:
{{"answer": "text", "quote": "verbatim phrase", "sources": ["[1]"], "confidence": 0.0}}"""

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

            if stream_state["started"]:
                self._append_text("\n")
                if llm_result.provider != "ollama":
                    self._append_text(f"\n✨ Answer (fallback verified):\n{answer}\n")
            else:
                self._append_text(f"\n✨ Answer:\n{answer}\n")

            self._append_text(f"🤖 Model: {model_badge}\n")
            self._append_text(f"📊 Confidence: {confidence:.0%}\n")
            if sources:
                self._append_text(f"📚 Sources: {'; '.join(sources)}\n")
            else:
                self._append_text("📚 Sources: None cited\n")

            if confidence > 0.0:
                self._ui(lambda: self._record_turn(query, str(answer)))
        except Exception as e:  # noqa: BLE001
            self._append_text(f"⚠ Error refining answer with LLM: {e}\n")


def main():
    root = tk.Tk()
    AIHelperApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
