"""Two-Tier RAG index builder and multi-stage hybrid + cross-encoder retriever.

Architecture Overview:
----------------------
1. Two-Tier (Small-to-Big) Storage:
   - Child Chunks (~250 chars): Embedded into a 16-bit quantized FAISS index (`QT_fp16`)
     and indexed into an in-memory Okapi BM25 inverted index for sharp, granular matching.
   - Parent Store (~1,500 chars): Stored in a Python dictionary keyed by `parent_id` with
     provenance metadata (`source` filename and 1-based `page` number).

2. Four-Stage Retrieval Pipeline (`retrieve_for_query`):
   - Stage 1 (Dense + Lexical Retrieval): Queries FAISS (semantic similarity) and BM25
     (exact keywords/identifiers) for the top `candidate_k` child chunks each.
   - Stage 2 (Reciprocal Rank Fusion): Merges FAISS and BM25 rankings into a single
     scale-invariant candidate list using RRF.
   - Stage 3 (Two-Tier Parent Expansion): Maps matched child chunks back to their
     deduplicated ~1,500-character parent windows (`rerank_candidates`).
   - Stage 4 (Cross-Encoder Reranking - MaxP): Splits each candidate parent into
     ~250-character child spans, scores `(query, child_span)` pairs in one batched
     GPU/CPU pass, and ranks parents by their highest-scoring child span before
     returning the full ~1,500-character parents to the LLM.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading

import faiss
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from pdf_rag.hybrid_search import BM25Index, reciprocal_rank_fusion

DEFAULT_EMBEDDING_MODEL = "all-mpnet-base-v2"
# Why BAAI/bge-reranker-base (278M, XLM-RoBERTa) over ms-marco-MiniLM-L-6-v2 (22M):
# On code-heavy PDFs, MiniLM-L-6-v2 often favors surface prose matches (e.g., "Select
# specific column") over actual code examples (e.g., `df[df['CustID'] == 2]`).
# bge-reranker-base outputs calibrated [0.0, 1.0] scores and consistently ranks both
# cheat-sheet boolean indexing and SQL-to-Pandas filtering examples in the top 5 while
# keeping GPU rerank latency under ~0.7 s for 30 parents.
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"


class DatabaseBuilder:
    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        index_dir: str = "index",
        reranker_model_name: str | None = DEFAULT_RERANKER_MODEL,
    ) -> None:
        """Initialize the embedding model, storage paths, BM25 index, and lazy reranker.

        Why the Cross-Encoder is loaded lazily (`self.reranker = None`):
        ----------------------------------------------------------------
        Loading two Transformer models into VRAM at GUI startup slows down window launch
        even before the user selects a folder or asks a question. Deferring Cross-Encoder
        initialization until the first rerank call keeps startup snappy and allows offline
        or unit-test environments to run without downloading a second model upfront.
        """
        if torch.cuda.is_available():
            self.device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            print(f"🚀 Using NVIDIA GPU for embeddings & reranking: {gpu_name}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
            print("🚀 Using Apple Silicon GPU (MPS) for embeddings & reranking")
        else:
            self.device = "cpu"
            print("💻 Using CPU for embeddings & reranking")

        self.model = SentenceTransformer(model_name, device=self.device)
        self.reranker_model_name = reranker_model_name
        self.reranker: CrossEncoder | None = None
        self._reranker_load_failed: bool = False
        self._reranker_lock = threading.Lock()

        self.index_dir = index_dir
        self.index: faiss.Index | None = None
        self.bm25_index = BM25Index()
        self.child_chunks: list[
            str
        ] = []  # Small text snippets embedded into FAISS + BM25
        self.child_metadata: list[
            dict
        ] = []  # [{"parent_id": int, "source": str, "page": int, "char_len": int}]
        self.parent_store: dict[
            int, dict
        ] = {}  # {parent_id: {"text": str, "source": str, "page": int}}
        self.metadata_file = os.path.join(self.index_dir, "metadata.json")
        self.index_file = os.path.join(self.index_dir, "index.faiss")

        os.makedirs(self.index_dir, exist_ok=True)

    def compute_hash(self, file_path: str) -> str | None:
        """Compute MD5 hash of a file's contents for change detection."""
        hasher = hashlib.md5()
        try:
            with open(file_path, "rb") as f:
                while chunk := f.read(8192):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except OSError as e:
            print(f"Error computing hash for {file_path}: {e}")
            return None

    def save_metadata(self, pdf_paths: list[str]) -> None:
        """Save metadata: file hashes, child chunks, child metadata, and parent store."""
        try:
            metadata = {
                "schema_version": 2,
                "files": {pdf: self.compute_hash(pdf) for pdf in pdf_paths},
                "child_chunks": self.child_chunks,
                "child_metadata": self.child_metadata,
                "parent_store": self.parent_store,
            }
            with open(self.metadata_file, "w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False)
        except OSError as e:
            print(f"Error saving metadata: {e}")

    def load_metadata(self) -> dict:
        """Load metadata from disk, returning an empty dict if missing or corrupted."""
        if os.path.exists(self.metadata_file):
            try:
                with open(self.metadata_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                print("Metadata file is corrupted. Rebuilding index.")
                return {}
        return {}

    def diff_files(self, pdf_paths: list[str]) -> dict:
        """Compare current PDF MD5 hashes against persisted metadata for incremental updates.

        Why diff per file instead of a boolean `has_changes()`:
        A single boolean forces a full folder re-parse and re-embed even when only 1 PDF
        was added or deleted out of 15. Partitioning into `added`, `modified`, `removed`,
        and `unchanged` lets ingestion parse and embed only the changed files.
        """
        if not os.path.exists(self.index_file):
            return {
                "full_rebuild": True,
                "added": list(pdf_paths),
                "modified": [],
                "removed": [],
                "unchanged": [],
            }

        existing_metadata = self.load_metadata()
        if existing_metadata.get("schema_version") != 2:
            return {
                "full_rebuild": True,
                "added": list(pdf_paths),
                "modified": [],
                "removed": [],
                "unchanged": [],
            }

        existing_hashes = existing_metadata.get("files", {})
        if not existing_hashes:
            return {
                "full_rebuild": True,
                "added": list(pdf_paths),
                "modified": [],
                "removed": [],
                "unchanged": [],
            }

        current_hashes: dict[str, str] = {}
        for pdf in pdf_paths:
            file_hash = self.compute_hash(pdf)
            if file_hash:
                current_hashes[pdf] = file_hash

        added = [p for p in current_hashes if p not in existing_hashes]
        modified = [
            p
            for p, h in current_hashes.items()
            if p in existing_hashes and existing_hashes[p] != h
        ]
        unchanged = [
            p
            for p, h in current_hashes.items()
            if p in existing_hashes and existing_hashes[p] == h
        ]
        removed = [p for p in existing_hashes if p not in current_hashes]
        return {
            "full_rebuild": False,
            "added": added,
            "modified": modified,
            "removed": removed,
            "unchanged": unchanged,
        }

    def has_changes(self, pdf_paths: list[str]) -> bool:
        """Check if PDFs have changed, new files were added, or metadata schema upgraded."""
        diff = self.diff_files(pdf_paths)
        return bool(
            diff["full_rebuild"] or diff["added"] or diff["modified"] or diff["removed"]
        )

    def split_into_chunks(self, text: str, chunk_size: int = 250) -> list[str]:
        """Split text into word-boundary-safe child chunks for sharp embedding retrieval.

        Why word-boundary splitting matters:
        Slicing raw strings every N characters (`text[i:i+250]`) chops words in half
        (e.g., `"quantization"` -> `"quant"` + `"ization"`), which corrupts both
        subword tokenization in the embedding model and exact token matching in BM25.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected a string, but received {type(text)}")

        words = text.split()
        chunks: list[str] = []
        current_chunk: list[str] = []
        current_len = 0

        for w in words:
            if current_len + len(w) + 1 > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [w]
                current_len = len(w)
            else:
                current_chunk.append(w)
                current_len += len(w) + 1

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def _chunk_pages(
        self,
        pages_or_texts: list[dict | str],
        parent_window_size: int = 1500,
        child_chunk_size: int = 250,
        start_parent_id: int = 1,
    ) -> tuple[dict[int, dict], list[str], list[dict]]:
        """Split page records into Two-Tier parent windows and linked child chunks."""
        parent_store: dict[int, dict] = {}
        child_chunks: list[str] = []
        child_metadata: list[dict] = []
        parent_id = start_parent_id - 1

        for item in pages_or_texts:
            if isinstance(item, dict):
                full_text = item.get("text", "")
                source_name = item.get("source", "unknown")
                file_path = item.get("file_path", "")
                page_num = item.get("page", 1)
            elif isinstance(item, str):
                full_text = item
                source_name = "document"
                file_path = ""
                page_num = 1
            else:
                continue

            if not full_text or not full_text.strip():
                continue

            # Create overlapping Parent Windows (~1500 chars with 200-char overlap)
            # Why 200-char overlap: prevents sentences at the boundary of a long page
            # from being orphaned without their preceding context.
            step_size = max(parent_window_size - 200, 1)
            raw_parents = [
                full_text[i : i + parent_window_size]
                for i in range(0, len(full_text), step_size)
            ]

            for parent_text in raw_parents:
                clean_parent = parent_text.strip()
                if not clean_parent:
                    continue

                parent_id += 1
                parent_entry: dict = {
                    "text": clean_parent,
                    "source": source_name,
                    "page": page_num,
                }
                if file_path:
                    parent_entry["file_path"] = file_path
                parent_store[parent_id] = parent_entry

                # Create Child Chunks (~250 characters) linked to this Parent ID
                children = self.split_into_chunks(
                    clean_parent, chunk_size=child_chunk_size
                )

                for child in children:
                    clean_child = child.strip()
                    if (
                        len(clean_child) < 30
                    ):  # Skip trivial headers/footers/page numbers
                        continue

                    child_chunks.append(clean_child)
                    meta_entry: dict = {
                        "parent_id": parent_id,
                        "source": source_name,
                        "page": page_num,
                        "char_len": len(clean_child),
                    }
                    if file_path:
                        meta_entry["file_path"] = file_path
                    child_metadata.append(meta_entry)

        return parent_store, child_chunks, child_metadata

    def build_embeddings(
        self,
        pages_or_texts: list[dict | str],
        pdf_paths: list[str],
        parent_window_size: int = 1500,
        child_chunk_size: int = 250,
    ) -> None:
        """Build a Two-Tier RAG index (FAISS QT_fp16 + BM25) with page-level provenance."""
        self.parent_store, self.child_chunks, self.child_metadata = self._chunk_pages(
            pages_or_texts,
            parent_window_size=parent_window_size,
            child_chunk_size=child_chunk_size,
            start_parent_id=1,
        )

        if not self.child_chunks:
            print("⚠ No valid text chunks found to create embeddings.")
            return

        try:
            print(
                f"📊 Two-Tier Indexing: Created {len(self.parent_store)} Parents and {len(self.child_chunks)} Children."
            )
            print(
                f"🧠 Generating embeddings for {len(self.child_chunks)} child chunks on {self.device.upper()}..."
            )
            all_embeddings = self.model.encode(
                self.child_chunks, batch_size=64, show_progress_bar=True
            )

            emb_array = np.asarray(all_embeddings, dtype=np.float32)
            dimension = emb_array.shape[1]

            # Why QT_fp16 scalar quantization:
            # Compresses 32-bit floats (4 bytes/dim) to 16-bit floats (2 bytes/dim),
            # cutting index RAM and disk footprint by 50% with near-zero recall loss.
            self.index = faiss.IndexScalarQuantizer(
                dimension, faiss.ScalarQuantizer.QT_fp16
            )
            self.index.train(emb_array)
            self.index.add(emb_array)

            # Build in-memory BM25 inverted index over the exact same child_chunks list
            self.bm25_index.build(self.child_chunks)

            self.save_index()
            self.save_metadata(pdf_paths)
            print("✅ Two-Tier FAISS + BM25 index created successfully.")
        except Exception as e:  # noqa: BLE001
            print(f"⚠ Error creating FAISS index: {e}")

    def update_index_incrementally(
        self,
        changed_pages: list[dict],
        pdf_paths: list[str],
        removed_paths: list[str] | None = None,
        modified_paths: list[str] | None = None,
        parent_window_size: int = 1500,
        child_chunk_size: int = 250,
    ) -> dict[str, int]:
        """Add, modify, or delete documents without re-embedding unchanged PDFs.

        Why `reconstruct_n()` on `QT_fp16` FAISS avoids full rebuilds:
        `IndexScalarQuantizer(QT_fp16)` stores each 768-dim vector as lossless-enough
        16-bit floats (max abs err ~2.4e-4). When a PDF is deleted or modified, we
        reconstruct only the existing vectors in RAM, drop the removed file's rows,
        encode *only* the new/modified PDF pages, and rebuild the lightweight FAISS
        container in milliseconds—zero re-embedding of unchanged books and zero
        external database server (like OpenSearch/Chroma).
        """
        if self.index is None and os.path.exists(self.index_file):
            self.load_index()
        if self.index is None:
            self.build_embeddings(
                changed_pages,
                pdf_paths,
                parent_window_size=parent_window_size,
                child_chunk_size=child_chunk_size,
            )
            return {
                "kept_children": 0,
                "added_children": len(self.child_chunks),
                "total_parents": len(self.parent_store),
            }

        drop_paths = set(removed_paths or []) | set(modified_paths or [])
        drop_basenames = {os.path.basename(p) for p in drop_paths}

        def _is_dropped(meta_entry: dict) -> bool:
            entry_path = meta_entry.get("file_path")
            if entry_path:
                return entry_path in drop_paths
            # Backward compatibility for schema_version=2 indices created before file_path
            return str(meta_entry.get("source", "")) in drop_basenames

        if not drop_paths:
            kept_children_count = len(self.child_chunks)
            start_pid = max(self.parent_store, default=0) + 1
            new_parents, new_children, new_meta = self._chunk_pages(
                changed_pages,
                parent_window_size=parent_window_size,
                child_chunk_size=child_chunk_size,
                start_parent_id=start_pid,
            )
            if new_children:
                new_emb = np.asarray(
                    self.model.encode(
                        new_children, batch_size=64, show_progress_bar=True
                    ),
                    dtype=np.float32,
                )
                self.index.add(new_emb)
                self.parent_store.update(new_parents)
                self.child_chunks.extend(new_children)
                self.child_metadata.extend(new_meta)
                self.bm25_index.build(self.child_chunks)

            self.save_index()
            self.save_metadata(pdf_paths)
            return {
                "kept_children": kept_children_count,
                "added_children": len(new_children),
                "total_parents": len(self.parent_store),
            }

        keep_indices = [
            i for i, meta in enumerate(self.child_metadata) if not _is_dropped(meta)
        ]
        kept_chunks = [self.child_chunks[i] for i in keep_indices]
        kept_meta = [self.child_metadata[i] for i in keep_indices]
        kept_parent_ids = {m["parent_id"] for m in kept_meta}
        kept_parents = {
            pid: entry
            for pid, entry in self.parent_store.items()
            if pid in kept_parent_ids or not _is_dropped(entry)
        }

        kept_vecs: np.ndarray | None = None
        if keep_indices and self.index.ntotal > 0:
            all_vecs = self.index.reconstruct_n(0, self.index.ntotal)
            kept_vecs = np.asarray(all_vecs[keep_indices], dtype=np.float32)

        start_pid = max(kept_parents, default=0) + 1
        new_parents, new_children, new_meta = self._chunk_pages(
            changed_pages,
            parent_window_size=parent_window_size,
            child_chunk_size=child_chunk_size,
            start_parent_id=start_pid,
        )

        new_vecs: np.ndarray | None = None
        if new_children:
            new_vecs = np.asarray(
                self.model.encode(new_children, batch_size=64, show_progress_bar=True),
                dtype=np.float32,
            )

        if kept_vecs is not None and new_vecs is not None:
            combined_vecs = np.vstack([kept_vecs, new_vecs])
        elif kept_vecs is not None:
            combined_vecs = kept_vecs
        elif new_vecs is not None:
            combined_vecs = new_vecs
        else:
            combined_vecs = None

        kept_parents.update(new_parents)
        self.parent_store = kept_parents
        self.child_chunks = kept_chunks + new_children
        self.child_metadata = kept_meta + new_meta

        if combined_vecs is not None and len(combined_vecs) > 0:
            dimension = combined_vecs.shape[1]
            self.index = faiss.IndexScalarQuantizer(
                dimension, faiss.ScalarQuantizer.QT_fp16
            )
            self.index.train(combined_vecs)
            self.index.add(combined_vecs)
            self.bm25_index.build(self.child_chunks)
            self.save_index()
        else:
            self.index = None
            self.bm25_index.build([])
            if os.path.exists(self.index_file):
                os.remove(self.index_file)

        self.save_metadata(pdf_paths)
        return {
            "kept_children": len(kept_chunks),
            "added_children": len(new_children),
            "total_parents": len(self.parent_store),
        }

    def save_index(self) -> None:
        """Save FAISS index to disk if initialized."""
        try:
            if self.index is not None:
                faiss.write_index(self.index, self.index_file)
            else:
                print("Warning: Attempted to save an uninitialized index.")
        except Exception as e:  # noqa: BLE001
            print(f"Error saving FAISS index: {e}")

    def load_index(self) -> None:
        """Load FAISS index and two-tier dictionaries from disk, and build BM25 in memory.

        Why BM25 is rebuilt in memory on `load_index()` rather than pickled to disk:
        ----------------------------------------------------------------------------
        1. Backward compatibility: Existing `index/metadata.json` files already contain
           `child_chunks`, so upgrading to Hybrid Search requires zero re-embedding or
           schema migration.
        2. Speed & safety: Tokenizing 26,500 short child chunks takes ~150 ms in Python
           and avoids insecure `pickle` deserialization.
        """
        if os.path.exists(self.index_file):
            try:
                self.index = faiss.read_index(self.index_file)
                meta = self.load_metadata()
                self.child_chunks = meta.get("child_chunks", [])
                self.child_metadata = meta.get("child_metadata", [])
                # JSON keys are strings; convert parent_store keys back to int
                raw_parent = meta.get("parent_store", {})
                self.parent_store = {int(k): v for k, v in raw_parent.items()}
                self.bm25_index.build(self.child_chunks)
            except Exception as e:  # noqa: BLE001
                print(f"Error loading FAISS index: {e}")
                self.index = None
        else:
            print("FAISS index file missing. Rebuilding index is required.")

    def search_index(self, query: str, k: int = 5):
        """Dense-only FAISS vector search (kept for direct benchmarking & compatibility)."""
        if self.index is None:
            print(
                "Error: FAISS index not initialized. Try reloading or rebuilding the index."
            )
            return [], []

        try:
            query_embedding = self.model.encode([query])
            distances, indices = self.index.search(query_embedding, k)
            return distances, indices
        except Exception as e:  # noqa: BLE001
            print(f"Error searching index: {e}")
            return [], []

    def hybrid_search_index(self, query: str, candidate_k: int = 25):
        """Stage 1 & 2: Run Dense FAISS + Lexical BM25 search and fuse rankings via RRF.

        Why Hybrid Search outperforms Dense-only search:
        - FAISS (`all-mpnet-base-v2`) finds conceptually related chunks even when the
          user paraphrases the terminology.
        - BM25 (`self.bm25_index`) locks onto exact identifiers, acronyms, page/section
          numbers, and rare technical terms that dense embeddings blur together.
        - Reciprocal Rank Fusion (`reciprocal_rank_fusion`) merges both ranked lists
          without needing score calibration, promoting chunks that both systems agree on.
        """
        if self.index is None:
            print(
                "Error: FAISS index not initialized. Try reloading or rebuilding the index."
            )
            return [], []

        distances, faiss_indices = self.search_index(query, k=candidate_k)
        if faiss_indices is None or len(faiss_indices) == 0:
            return [], []

        faiss_ranked = [int(idx) for idx in faiss_indices[0] if idx >= 0]

        # Lazily ensure BM25 is built if child_chunks were populated outside load_index()
        if self.bm25_index.num_docs != len(self.child_chunks) and self.child_chunks:
            self.bm25_index.build(self.child_chunks)

        bm25_ranked = self.bm25_index.search(query, k=candidate_k)

        fused_ids = reciprocal_rank_fusion(
            [faiss_ranked, bm25_ranked],
            rrf_k=60,
            top_n=candidate_k,
        )
        if not fused_ids:
            return distances, faiss_indices

        # Return shape (1, len(fused_ids)) to match FAISS's 2D index array convention
        return distances, np.asarray([fused_ids], dtype=np.int64)

    def retrieve_parent_contexts(
        self,
        indices,
        max_parents: int = 3,
        max_per_source: int | None = None,
    ):
        """Stage 3: Map child chunk indices back to deduplicated parent contexts.

        Why we deduplicate by `parent_id` (and optionally cap `max_per_source`):
        A single 1,500-character parent passage typically spawns 5-7 child chunks.
        When a parent is highly relevant, multiple of its children will land in the top
        search results. Deduplicating by `parent_id` ensures we never send duplicate
        copies of the same paragraph to the reranker or LLM. When `max_per_source` is
        set, a two-pass cap stops a single repetitive workbook from monopolizing the
        pre-rerank pool while backfilling from overflow for single-PDF folders.
        """
        if indices is None or len(indices) == 0 or len(indices[0]) == 0:
            return [], []

        if max_per_source is None or max_per_source <= 0:
            matched_children: list[str] = []
            retrieved_parents: list[dict] = []
            seen_parent_ids: set[int] = set()

            for idx in indices[0]:
                if 0 <= idx < len(self.child_chunks):
                    child_text = self.child_chunks[idx]
                    matched_children.append(child_text)

                    pid = self.child_metadata[idx].get("parent_id")
                    if pid and pid in self.parent_store and pid not in seen_parent_ids:
                        seen_parent_ids.add(pid)
                        retrieved_parents.append(self.parent_store[pid])
                        if len(retrieved_parents) >= max_parents:
                            break

            return matched_children, retrieved_parents

        selected: list[tuple[str, dict]] = []
        overflow: list[tuple[str, dict]] = []
        seen_parent_ids = set()
        source_counts: dict[str, int] = {}

        for idx in indices[0]:
            if not (0 <= idx < len(self.child_chunks)):
                continue
            pid = self.child_metadata[idx].get("parent_id")
            if not (pid and pid in self.parent_store and pid not in seen_parent_ids):
                continue
            seen_parent_ids.add(pid)
            parent = self.parent_store[pid]
            child_text = self.child_chunks[idx]
            source_key = (
                str(parent.get("source", "")).strip().lower()
                if isinstance(parent, dict)
                else ""
            )
            if source_counts.get(source_key, 0) < max_per_source:
                source_counts[source_key] = source_counts.get(source_key, 0) + 1
                selected.append((child_text, parent))
                if len(selected) >= max_parents:
                    break
            else:
                overflow.append((child_text, parent))

        if len(selected) < max_parents:
            selected.extend(overflow[: max_parents - len(selected)])

        return [c for c, _p in selected], [p for _c, p in selected]

    def _get_reranker(self) -> CrossEncoder | None:
        """Lazily initialize the Cross-Encoder reranker on first use (thread-safe), degrading gracefully."""
        if not self.reranker_model_name or self._reranker_load_failed:
            return None
        if self.reranker is None:
            lock = getattr(self, "_reranker_lock", None)
            if lock is None:
                lock = threading.Lock()
                self._reranker_lock = lock
            with lock:
                if self.reranker is None and not self._reranker_load_failed:
                    try:
                        print(
                            f"🎯 Loading Cross-Encoder reranker ({self.reranker_model_name}) on {self.device.upper()}..."
                        )
                        self.reranker = CrossEncoder(
                            self.reranker_model_name, device=self.device
                        )
                    except Exception as e:  # noqa: BLE001
                        print(
                            f"⚠ Cross-Encoder unavailable ({e}); falling back to Hybrid RRF order."
                        )
                        self._reranker_load_failed = True
                        return None
        return self.reranker

    def _split_parent_for_rerank(
        self, parent_text: str, chunk_size: int = 250
    ) -> list[str]:
        """Split a parent window into focused ~250-char spans for MaxP Cross-Encoder scoring.

        Why keep spans above 30 chars with a full-text fallback:
        Matches the child-chunk filter used during indexing so trivial headers/footers do
        not skew scoring, while preserving short test fixtures and terse pages intact.
        """
        cleaned_parent = parent_text.strip()
        if not cleaned_parent:
            return [""]

        spans = [
            chunk.strip()
            for chunk in self.split_into_chunks(cleaned_parent, chunk_size=chunk_size)
            if len(chunk.strip()) >= 30
        ]
        return spans or [cleaned_parent]

    def rerank_parent_contexts(
        self,
        query: str,
        parent_contexts: list[dict],
        max_parents: int = 3,
        extra_queries: list[str] | None = None,
        min_score: float | None = None,
        max_score_drop: float | None = None,
        max_per_source: int | None = None,
    ) -> list[dict]:
        """Stage 4: Re-score candidate parents via MaxP (Max-Passage / Max-Child) Cross-Encoder reranking.

        Why MaxP (score child spans, rank & return full parents) beats full-parent scoring:
        ---------------------------------------------------------------------------------
        1. Eliminates false co-occurrence: In a 1,500-char parent window spanning multiple
           Q&As or sections, unrelated sentences 700 chars apart (e.g., "remove values
           from a list" + "duplicate any lists") can falsely excite a Cross-Encoder when
           scored together. Scoring ~250-char spans keeps local semantics coherent.
        2. Prevents signal dilution on MiniLM: Focused 2-sentence answers inside long
           reference pages keep sharp positive logits instead of being diluted by
           surrounding examples, while the LLM still receives the full 1,500-char parent
           and its highest-scoring `matched_span`.
        3. Multi-book diversity & score-gap pruning: Optional `min_score` / `max_score_drop`
           thresholds prune weak trailing distractors, while `max_per_source` prevents a
           single repetitive workbook from crowding out concise cheat sheets (with a
           second pass backfilling remaining slots so single-PDF folders are never starved).
        """
        if not parent_contexts:
            return []
        if len(parent_contexts) <= 1:
            return parent_contexts[:max_parents]

        reranker = self._get_reranker()
        if reranker is None:
            return parent_contexts[:max_parents]

        try:
            all_queries = [query, *(extra_queries or [])]
            parent_texts = [
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in parent_contexts
            ]
            parent_spans = [
                self._split_parent_for_rerank(text) for text in parent_texts
            ]

            pairs: list[tuple[str, str]] = []
            pair_parent_idx: list[int] = []
            pair_spans: list[str] = []
            for q in all_queries:
                for p_idx, spans in enumerate(parent_spans):
                    for span in spans:
                        pairs.append((q, span))
                        pair_parent_idx.append(p_idx)
                        pair_spans.append(span)

            # Score every (query_variant, child_span) pair in a single batched pass
            raw_scores = reranker.predict(pairs, show_progress_bar=False)

            best_scores = [float("-inf")] * len(parent_contexts)
            best_spans = [""] * len(parent_contexts)
            for p_idx, span, score in zip(
                pair_parent_idx, pair_spans, raw_scores, strict=False
            ):
                score_val = float(score)
                if score_val > best_scores[p_idx]:
                    best_scores[p_idx] = score_val
                    best_spans[p_idx] = span

            scored = sorted(
                zip(best_scores, best_spans, parent_contexts, strict=False),
                key=lambda triple: triple[0],
                reverse=True,
            )
            top_score = scored[0][0]
            eligible: list[tuple[dict, str]] = []
            for rank, (score, span, parent) in enumerate(scored):
                if rank > 0:
                    if min_score is not None and score < min_score:
                        continue
                    if (
                        max_score_drop is not None
                        and (top_score - score) > max_score_drop
                    ):
                        continue
                # Return a shallow copy so cached `self.parent_store` entries stay pristine
                item = (
                    {**parent, "matched_span": span}
                    if isinstance(parent, dict) and span
                    else parent
                )
                source_key = (
                    str(parent.get("source", "")).strip().lower()
                    if isinstance(parent, dict)
                    else ""
                )
                eligible.append((item, source_key))

            if max_per_source is None or max_per_source <= 0:
                return [item for item, _src in eligible[:max_parents]]

            # Two-pass diversity cap:
            # Pass 1 caps any single repetitive PDF (e.g., a 100-puzzle workbook) at
            # `max_per_source` slots so concise cheat sheets reach the LLM.
            # Pass 2 backfills remaining slots from overflow so single-PDF folders
            # keep full context.
            selected: list[dict] = []
            overflow: list[dict] = []
            source_counts: dict[str, int] = {}
            for item, source_key in eligible:
                if source_counts.get(source_key, 0) < max_per_source:
                    source_counts[source_key] = source_counts.get(source_key, 0) + 1
                    selected.append(item)
                    if len(selected) >= max_parents:
                        break
                else:
                    overflow.append(item)

            if len(selected) < max_parents:
                selected.extend(overflow[: max_parents - len(selected)])
            return selected
        except Exception as e:  # noqa: BLE001
            print(f"⚠ Error during Cross-Encoder reranking ({e}); using RRF order.")
            return parent_contexts[:max_parents]

    def retrieve_for_query(
        self,
        query: str,
        candidate_k: int = 25,
        rerank_candidates: int = 10,
        max_parents: int = 3,
        extra_queries: list[str] | None = None,
        min_rerank_score: float | None = None,
        max_score_drop: float | None = None,
        max_per_source: int | None = None,
        candidate_max_per_source: int | None = None,
    ) -> tuple[list[str], list[dict]]:
        """Execute the full 4-stage retrieval pipeline: Hybrid (FAISS + BM25 + RRF) -> Parent Expansion -> Cross-Encoder Rerank.

        Args:
            query: User's natural-language question.
            candidate_k: Number of top child chunks to retrieve from each of FAISS and BM25 (default: 25).
            rerank_candidates: Number of deduplicated parent windows to pass into the Cross-Encoder (default: 10).
            max_parents: Final number of top-ranked parent passages to send to the LLM (default: 3).
            extra_queries: Optional LLM-generated alternative queries for Multi-Query Expansion.
            min_rerank_score: Optional minimum Cross-Encoder logit required for trailing passages.
            max_score_drop: Optional maximum logit drop below `#1` allowed for trailing passages.
            max_per_source: Optional post-rerank cap per PDF filename (backfilled if fewer sources exist).
            candidate_max_per_source: Optional Stage-3 pre-rerank cap per PDF filename so repetitive
                workbooks cannot push concise references out before the Cross-Encoder sees them
                (backfilled from overflow so single-PDF folders are never starved).

        Returns:
            Tuple of `(matched_children, top_reranked_parents)`.
        """
        target_parents = max(rerank_candidates, max_parents)
        if extra_queries:
            # Why round-robin per-query parent pooling instead of RRF across queries:
            # RRF works great for combining *different retrievers* (FAISS + BM25) on the
            # *same* query. Across *multiple query variants*, however, the original query
            # and a close paraphrase double-vote the same generic chunks (~2/65),
            # outvoting a distinct concept/solution query's #1 hit (~1/61) before the
            # Cross-Encoder ever sees it. Interleaving each query's top unique parents
            # round-robin guarantees the Cross-Encoder evaluates every query's best hits.
            per_query_parents: list[list[tuple[str, dict]]] = []
            pool_depth = max(candidate_k, target_parents)
            # Why cap each query's front-of-line order at candidate_max_per_source // 2:
            # With Pass-2 backfill intact, this stops both (a) a repetitive book from
            # burying concise references deep in Query 0's list and (b) an expanded query
            # from consuming all `candidate_max_per_source` slots of a book before Query 0's
            # own top hits from that book are reached by round-robin.
            per_query_source_cap = (
                max(2, candidate_max_per_source // 2)
                if candidate_max_per_source is not None and candidate_max_per_source > 0
                else None
            )
            for q in [query, *extra_queries]:
                _dist, q_indices = self.hybrid_search_index(q, candidate_k=candidate_k)
                q_children, q_parents = self.retrieve_parent_contexts(
                    q_indices,
                    max_parents=pool_depth,
                    max_per_source=per_query_source_cap,
                )
                pairs: list[tuple[str, dict]] = []
                # retrieve_parent_contexts records matched children in lockstep until
                # max_parents unique parents are collected; pair each parent with its
                # representative child text.
                for idx, parent in enumerate(q_parents):
                    child_txt = q_children[idx] if idx < len(q_children) else ""
                    pairs.append((child_txt, parent))
                if pairs:
                    per_query_parents.append(pairs)

            if not per_query_parents:
                return [], []

            selected_pairs: list[tuple[str, dict]] = []
            overflow_pairs: list[tuple[str, dict]] = []
            seen_keys: set[tuple[str, int, str]] = set()
            source_counts: dict[str, int] = {}
            max_depth = max(len(plist) for plist in per_query_parents)
            enforce_cap = (
                candidate_max_per_source is not None and candidate_max_per_source > 0
            )
            for rank in range(max_depth):
                for plist in per_query_parents:
                    if rank >= len(plist):
                        continue
                    child_txt, parent = plist[rank]
                    key = (
                        str(parent.get("source", "")),
                        int(parent.get("page", 0)),
                        str(parent.get("text", ""))[:80],
                    )
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    if not enforce_cap:
                        selected_pairs.append((child_txt, parent))
                        if len(selected_pairs) >= target_parents:
                            break
                        continue
                    source_key = (
                        str(parent.get("source", "")).strip().lower()
                        if isinstance(parent, dict)
                        else ""
                    )
                    if (
                        source_counts.get(source_key, 0) < candidate_max_per_source  # type: ignore[operator]
                    ):
                        source_counts[source_key] = source_counts.get(source_key, 0) + 1
                        selected_pairs.append((child_txt, parent))
                        if len(selected_pairs) >= target_parents:
                            break
                    else:
                        overflow_pairs.append((child_txt, parent))
                if len(selected_pairs) >= target_parents:
                    break

            if len(selected_pairs) < target_parents:
                selected_pairs.extend(
                    overflow_pairs[: target_parents - len(selected_pairs)]
                )
            matched_children = [c for c, _p in selected_pairs]
            candidate_parents = [p for _c, p in selected_pairs]
        else:
            _distances, fused_indices = self.hybrid_search_index(
                query, candidate_k=candidate_k
            )
            if (
                fused_indices is None
                or len(fused_indices) == 0
                or len(fused_indices[0]) == 0
            ):
                return [], []

            matched_children, candidate_parents = self.retrieve_parent_contexts(
                fused_indices,
                max_parents=target_parents,
                max_per_source=candidate_max_per_source,
            )

        if not candidate_parents:
            return matched_children, []

        rerank_kwargs: dict = {}
        if min_rerank_score is not None:
            rerank_kwargs["min_score"] = min_rerank_score
        if max_score_drop is not None:
            rerank_kwargs["max_score_drop"] = max_score_drop
        if max_per_source is not None:
            rerank_kwargs["max_per_source"] = max_per_source

        # Why rerank strictly against the original `query` instead of `extra_queries`:
        # Multi-Query widens Stage 1-3 recall across vocabulary gaps, while raw MS-MARCO
        # Cross-Encoder logits are uncalibrated across different queries. Short keyword
        # expansions (e.g., "pandas .loc indexing") score far higher on literal `.loc`
        # pages than a natural-language question scores on the real answer, inflating
        # `top_score`, causing `max_score_drop` to prune the true answer, and wasting
        # ~3x GPU rerank work.
        top_parents = self.rerank_parent_contexts(
            query,
            candidate_parents,
            max_parents=max_parents,
            extra_queries=None,
            **rerank_kwargs,
        )
        return matched_children, top_parents
