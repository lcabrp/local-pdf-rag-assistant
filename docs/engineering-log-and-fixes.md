# Engineering Log: What We Built, What Was Fixed, and Why

This document records the architecture built so far in **`local-pdf-rag-assistant`**, the **15 concrete engineering issues & upgrades** uncovered during real multi-book & GPU testing, and **why each change was designed the way it was**.

---

## 1. What We Have Built So Far

The repository evolved from a single-script dense FAISS + OpenAI prototype into a modular, local-first multi-stage RAG + GPU OCR desktop application (`src/pdf_rag/`):

| Capability | Original Prototype | Current System | Primary Module(s) |
| :--- | :--- | :--- | :--- |
| **Package Layout** | Flat root scripts | Standard `src/` Python package + `scripts/` + `tests/` + `docs/` + `uv` entry point (`pdf-rag`) | `pyproject.toml`, `src/pdf_rag/` |
| **PDF Ingestion & OCR** | `PyMuPDF` digital text only (scanned pages = empty) | Hybrid **`auto` / `full` / `off`** extraction pairing `PyMuPDF` with **`nvidia/Nemotron-3.5-Parse` (631M, `bfloat16`)**, LaTeX $\to$ Markdown tables, and automatic VRAM unloading (`1.44 GB` $\to$ `0.009 GB`) | `document_handler.py`, `ocr_parser.py` |
| **Chunking & Indexing** | Float32 FAISS dense vectors only | Two-Tier (`~1,500`-char overlapping parents $\to$ `~250`-char word-safe children) in **16-bit `QT_fp16` FAISS** (`-50%` disk/RAM) + **Okapi BM25** inverted index | `database_builder.py`, `hybrid_search.py` |
| **Candidate Search** | Top-5 FAISS only | Hybrid **FAISS (`candidate_k=50`) + Okapi BM25 (`candidate_k=50`, light stemming)** fused via **Reciprocal Rank Fusion (`rrf_k=60`)** | `hybrid_search.py`, `database_builder.py` |
| **Vocabulary Bridging** | Single raw user query | Optional **Multi-Query Expansion** (`expand_query()` $\to$ paraphrase + concept query) with **round-robin per-query parent pooling** | `llm_client.py`, `database_builder.py` |
| **Precision Reranking** | None | **MaxP (Max-Child) Cross-Encoder Reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2` on GPU) scoring `~250`-char child spans and returning the top **4** full parent windows | `database_builder.py` |
| **Answer Synthesis** | Cloud-only OpenAI | **Local-first Ollama** (`/api/chat`, `format="json"`, `num_ctx=4096`) with **`/api/ps` 100% VRAM guard** and lazy **OpenAI (`gpt-6-luna`)** fallback | `llm_client.py` |
| **Grounding & UX** | Auto-fallback to OpenAI weights; bare `[1]` headers | **Documents only (refuse if not found)** default, **Show retrieved passages** inspector, **Full OCR** toggle, `=== Passage [pos] ===` delimiters, and deterministic `_resolve_sources()` | `app.py` |
| **Verification** | Manual trial runs | **13 automated unit tests** (`tests/`), `ruff` lint/format, `scripts/eval_retrieval.py`, and `scripts/test_nemotron_parse.py` | `tests/`, `scripts/` |

---

## 2. Issues Fixed and Why

### Fix 1: Exact Identifier, Compound Token & Inflection Blind Spots
- **Symptom:** Dense embeddings (`all-mpnet-base-v2`) compress 250 characters into 768 floats, blurring exact error codes (`ERR-409`, `0x80070005`), section numbers (`14.3`), and morphological variants (`"remove duplicates"` vs. `"duplicates are removed"`).
- **Fix (`src/pdf_rag/hybrid_search.py`):**
  - `tokenize_for_bm25()` preserves compound identifiers (`err-409`, `qt_fp16`, `14.3`) **and** emits split sub-tokens (`409`, `fp16`), while stripping `_STOPWORDS`.
  - `_light_stem()` normalizes common English inflections (`removed` $\to$ `remov`, `duplicates` $\to$ `duplicat`) so keyword matching does not miss minor tense/plural changes.
  - `BM25Index` builds an in-memory inverted index on `load_index()` (`~150 ms`), and `reciprocal_rank_fusion(rrf_k=60)` merges FAISS and BM25 without needing incompatible raw score normalization.
- **Why this way:** Zero external BM25 C dependencies, `< 2 ms` pure-Python query latency across 25k–34k chunks, and 100% backward compatibility with existing `index/metadata.json` files (no re-embedding required).

### Fix 2: Python 3.15 Blocked `faiss-cpu` Installation on Windows
- **Symptom:** Running `uv sync` against Python 3.15 failed because `faiss-cpu==1.16.0` did not publish Windows (`win_amd64`) wheels for 3.15.
- **Fix (`.python-version`, `pyproject.toml`):** Pinned `.python-version` to `3.14.10` and constrained `requires-python = ">=3.13,<3.15"`.
- **Why this way:** Ensures deterministic, wheel-backed installation across Windows laptops without building FAISS C++ extensions from source.

### Fix 3: Ollama CPU Spill & Unwanted Cloud API Usage
- **Symptom:** Models slightly larger than free VRAM (e.g., `gemma4:12b` at `7.6 GB` alongside PyTorch's `~0.81 GB` retrieval baseline on an 8 GB GPU) silently spilled layers to system RAM/CPU, cutting generation speed drastically, while OpenAI-first setups cost money even for simple local lookups.
- **Fix (`src/pdf_rag/llm_client.py`):**
  - `LocalFirstLLMClient` tries Ollama `/api/chat` first (`stream=False`, `think=False`, `format="json"`, `num_ctx=4096`), inspects `/api/ps` via `check_ollama_vram_fit()` (`size_vram >= 0.99 * size`), and triggers `_call_openai()` (`gpt-6-luna`) **only** when Ollama is unreachable, errors, or spills onto CPU.
  - `_get_openai_client()` lazily constructs `OpenAI()` only if fallback actually triggers.
- **Why this way:** Guarantees \$0 local API cost and full GPU speed, while still supporting offline local-only environments without an `OPENAI_API_KEY`.

### Fix 4: `LFM2.5-8B-A1B-GGUF` Returned Empty JSON (`done_reason: "length"`)
- **Symptom:** Querying `hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M` with a small `num_predict` budget (`150`) produced `message.content == ""` and truncated `done_reason: "length"`.
- **Root Cause:** Some HuggingFace GGUF templates ignore `"think": false` and count internal `message.thinking` reasoning tokens against `num_predict`. With a tight cap, the model exhausted its token budget before emitting `{...}` into `message.content`.
- **Fix (`src/pdf_rag/llm_client.py`):** Set default `num_predict=2048` in `chat()` / `_call_ollama()`, and `num_predict=1024` in `expand_query()`.
- **Why this way:** `num_predict` is a ceiling, not a minimum—non-thinking models (like `LiquidAI/lfm2.5-2.6b`) still stop at EOS right after the closing `}` with zero latency penalty, while reasoning GGUFs have plenty of headroom to finish emitting valid JSON.

### Fix 5: Compact Local Models Emitting Non-Standard JSON Field Types
- **Symptom:** Small local models (1B–3B) occasionally output `"confidence": "High"` instead of `0.85`, `"confidence": 90` instead of `0.9`, or `"sources": "[1]"` instead of `["[1]"]`.
- **Fix (`src/pdf_rag/app.py`):**
  - `_parse_confidence()` normalizes numbers, percentage values (`> 1.0` divided by `100`), and named strings (`"high"` $\to$ `0.85`, `"medium"`/`"moderate"` $\to$ `0.55`, `"low"` $\to$ `0.25`) into `[0.0, 1.0]`.
  - `_resolve_sources()` accepts either a `list` or a single `str`, extracts the integer bracket index cleanly, maps it back to `<filename>.pdf, page <N>`, and **discards** any label outside `1..len(parent_records)` so citations can never be fabricated.

### Fix 6: `Nemotron-3.5-Parse` Emitted Repeated `<s>` Tokens Instead of OCR Text
- **Symptom:** Our initial GPU smoke test on `nvidia/Nemotron-3.5-Parse` generated `<s><s><s>...` continuously without extracting text.
- **Root Cause:** `TASK_PROMPT` (`</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>`) already contains `</s><s>` at the start. Calling `self._processor(...)` with the default `add_special_tokens=True` appended a trailing `</s>` (`EOS` token ID `2`), signaling to the mBART decoder that generation had already ended.
- **Fix (`src/pdf_rag/ocr_parser.py`, `scripts/test_nemotron_parse.py`):** Explicitly passed `add_special_tokens=False` and `generation_config=GenerationConfig.from_pretrained(self.model_id)`.
- **Why this way:** Restores clean structured Markdown + LaTeX extraction (`2.74 s` synthetic / `6.04 s` real dense book page at `150 DPI`, `bfloat16`).

### Fix 7: GPU VRAM Contention & Unnecessary OCR on Blank / Divider Pages
- **Symptom & Risk:** Keeping Nemotron (`~1.44 GB` VRAM) loaded alongside embeddings (`~0.42 GB`) + Cross-Encoder (`~0.09 GB`) + Ollama (`1.70–4.90 GB`) would trigger OOM or CPU spill on 4 GB–8 GB laptop GPUs, and running vision OCR on blank or 1-line `"Chapter 5"` divider pages wastes `3–6 s/page`.
- **Fix (`src/pdf_rag/document_handler.py`, `src/pdf_rag/ocr_parser.py`, `src/pdf_rag/app.py`):**
  - Default `ocr_mode="auto"` runs fast `PyMuPDF` first and triggers Nemotron **only** when `len(pymupdf_text) < 50 and bool(page.get_images())`, skipping blank pages and image-free chapter-divider pages automatically.
  - `clean_nemotron_output()` + `latex_tabular_to_markdown()` strip `<x_...>` / `<class_...>` control tags and convert `\begin{tabular}` blocks into Markdown pipe tables (`| Col | ... |`) that tokenize cleanly for BM25 and small LLMs.
  - `app.py` wraps ingestion in `try ... finally: self.doc_handler.release_ocr_resources()`, calling `NemotronOCRParser.unload()` + `gc.collect()` + `torch.cuda.empty_cache()` (`1.44 GB` $\to$ `~0.009 GB` VRAM) before embeddings or Ollama run.

### Fix 8: Unchanged Folders Re-Parsed Every PDF & `Full OCR` Flag Ignored Cache State
- **Symptom:** Loading a directory parsed PDFs unnecessarily on unchanged folders, or checking `Full OCR / Table Parse` skipped re-indexing when file MD5 hashes hadn't changed.
- **Fix (`src/pdf_rag/app.py`):** `load_directory()` runs `has_changes(pdf_paths)` **before** PDF extraction so unchanged folders skip parsing completely—unless `index.faiss` / `metadata.json` is missing **or** `self.full_ocr_var.get()` is checked.

### Fix 9: Multi-Query Expansion Outvoted Its Own Concept Query via RRF Double-Voting
- **Symptom:** With **Expand query (Multi-Query)** enabled on `"How to remove duplicates in a list in Python?"`, `LFM2.5-8B-A1B` answered `"The passages do not contain the answer."`
- **Root Cause:** When `[original_query, paraphrase, concept_query]` (`"remove duplicates from a list using set"`) were merged into a single candidate pool via RRF *before* selecting `rerank_candidates=15`, `original_query` and `paraphrase` double-voted the same generic `"list"` passages (`~2/65` RRF score), pushing `concept_query`'s `#1` hit (`The Quick Python Book.pdf` p.86, `~1/61`) out before the Cross-Encoder ever saw it.
- **Fix (`src/pdf_rag/database_builder.py`):** `retrieve_for_query()` now preserves hybrid RRF *within* each query variant (`FAISS + BM25`), collects each variant's deduplicated top parents independently, and **interleaves them round-robin** (`rank 0` from every variant, then `rank 1`, etc.) into the 15-parent reranker pool.

### Fix 10: Cross-Encoder False Co-Occurrence & Signal Dilution on Full Parents
- **Symptom:** Even after Fix 9 got `The Quick Python Book.pdf` p.86 (`"When a sequence is made into a set, duplicates are removed"`) into the 15-parent pool, full-parent Cross-Encoder scoring (`ms-marco-MiniLM-L-6-v2` on `1,500`-char chunks) ranked unrelated passages ahead of it—knocks both p.86 (`#8`, score `4.18`) and p.49 (`#5`, score `4.55`) out of the top 4 on `"How to remove duplicates from a list in Python?"`.
- **Root Cause:**
  1. **False co-occurrence:** Unrelated review questions 700 chars apart inside one `1,500`-char parent (e.g., *Automate the Boring Stuff* p.475: Q11 `"remove values from a list"` + Q17 `"duplicate any lists"`) jointly scored `6.04`, and *Python Tricks* p.217 (`"clearing lists"` + `"duplicate everything"`) scored `6.30`.
  2. **Signal dilution:** Two crisp sentences explaining `set()` deduplication inside a `1,500`-char textbook page had their Cross-Encoder logits diluted by unrelated surrounding prose (`frozenset` examples, union/intersection operators).
- **Fix (`src/pdf_rag/database_builder.py`):** Upgraded Stage 4 in `rerank_parent_contexts()` (with `_split_parent_for_rerank()`) to **MaxP (Max-Passage / Max-Child) Cross-Encoder Reranking**:
  - Each candidate parent is split back into `~250`-char child spans (`>= 30` chars).
  - All `(query_variant, child_span)` pairs are scored in a single batched GPU pass, and each parent is ranked by its **maximum child score**—while the LLM still receives the full `1,500`-char parent window.
- **Measured Impact (RTX A4000, 12-PDF / 33,864-chunk index):**
  - `The Quick Python Book.pdf, p.86` jumped from **`#8` (`4.18`) to `#1` (`5.64`)** with Multi-Query **and `#1` (`5.49`)** without Multi-Query.
  - Because self-attention scales as $O(L^2)$, batching shorter `~250`-char spans also **cut Multi-Query rerank latency from `300 ms` to `180 ms` (`-40%`)**.

### Fix 11: Small-LLM Citation Miscounting (`[3]` vs. `[4]`)
- **Symptom:** In diagnostic testing with bare `[1]`..`[4]` context headers, `LFM2.5-8B-A1B` correctly extracted the `set()` answer from Passage `[4]` (`The Quick Python Book.pdf` p.49) but cited `"[3]"` in JSON because neighboring passages contained numbered textbook exercises (`9.`, `10.`, `11.`) and Python list literals (`[1, 2, 3]`).
- **Fix (`src/pdf_rag/app.py`):** Changed prompt passage headers in `refine_with_openai()` from `[{pos}]\n{text}` to unmistakable `=== Passage [{pos}] ===\n{text}` delimiters, while keeping `_resolve_sources()` regex extraction intact.

### Fix 12: Portable Auto-Model Selection & 2.6B Multi-Passage Distraction / Quote-Verified Citations
- **Symptom:** On a 15-PDF index (`27` Nemotron-parsed scanned pages + `PyMuPDF`), `LiquidAI/lfm2.5-2.6b` received `The Quick Python Book.pdf` p.86 as `[1]` and `Mastering.Python.2nd.Edition.pdf` p.132 (`primes` list filtering) as `[3]`. Because `[1]` opened with 15 lines of set-operator code before the `set()` deduplication sentence, the 2.6B model either got distracted by `[3]` (single-query) or extracted the `list(set(...))` answer from `[4]` while mis-citing `[3]` (Multi-Query). Meanwhile, switching laptops between `A1000` (4 GB), `A2000` (6 GB), and `A4000` (8 GB) required manual `.env` edits.
- **Fix (`src/pdf_rag/llm_client.py`, `src/pdf_rag/database_builder.py`, `src/pdf_rag/app.py`):**
  1. **VRAM-Aware `OLLAMA_MODEL=auto` (`llm_client.py`):** `resolve_ollama_model()` checks `detect_gpu_vram_gb()` + Ollama `GET /api/tags` to pick `LFM2.5-8B-A1B-GGUF:Q4_K_M` on `>= 7.5 GB` GPUs or `LiquidAI/lfm2.5-2.6b` (`LFM2.5-1.2B-Instruct`) on `4–6 GB` GPUs automatically.
  2. **Adaptive Context Budget & Score-Gap Pruning (`llm_client.py`, `database_builder.py`, `app.py`):** `recommended_max_parents()` trims compact models (`<= 3.5B`) from `4` passages to `3`, and `rerank_parent_contexts()` prunes weak trailing passages (`min_rerank_score=0.0`, `max_score_drop=3.0`) while keeping `#1` and attaching the winning MaxP `matched_span`.
  3. **Focused Prompting & Quote-Verified Citations (`app.py`, `llm_client.py`):** Switched `_call_ollama()` to greedy decoding (`temperature=0.0`), highlights `Key excerpt:` inside explicit `=== Passage [pos] === ... === End Passage [pos] ===` fences, requests a short verbatim `"quote"`, and cross-checks `_resolve_sources(..., quote=...)` so miscounted bracket labels are corrected deterministically against the retrieved text.

### Improvement 13: PDF Line-Break De-Hyphenation (`clean_extracted_text`)
- **Problem:** `PyMuPDF` preserves textbook column-wrap hyphens (e.g., `mem-\nbership`, `rem-\nedy`), splitting words across lines and breaking both BM25 exact-token matching and embedding subword tokenization.
- **Change (`src/pdf_rag/document_handler.py`):** Added `clean_extracted_text()` using `_LINEBREAK_HYPHEN_RE = re.compile(r"([A-Za-z]+)-\r?\n([a-z]+)")` and applied it in both `extract_pages_from_pdf()` and `extract_text_from_pdf()`.
- **Why this narrow regex:** Requiring letters before `-\n` and lowercase continuation after stitches broken prose words while leaving technical identifiers (`E-409`, `QT_fp16`), Python subtraction (`a -\nb`), and Markdown tables completely intact.

### Improvement 14: Incremental Per-Document Add / Modify / Delete in Pure FAISS (`QT_fp16`)
- **Problem:** Previously, adding, editing, or deleting 1 PDF inside a 15-PDF folder caused `has_changes()` to return `True` and re-parse + re-embed all 15 PDFs from scratch.
- **Change (`src/pdf_rag/database_builder.py`, `src/pdf_rag/document_handler.py`, `src/pdf_rag/app.py`):**
  - Attached `"file_path"` provenance to extracted page records and metadata entries (with basename fallback for older `schema_version=2` indices).
  - Added `diff_files()` to partition PDFs into `added`, `modified`, `removed`, and `unchanged`.
  - Added `update_index_incrementally()`: pure appends call `self.index.add()` directly; deletes/modifications reconstruct unchanged vectors in RAM via `self.index.reconstruct_n(0, self.index.ntotal)` (`QT_fp16` max abs error `~2.4e-4`), drop only the removed/modified file's rows, embed **only** changed pages, rebuild the lightweight FAISS container + in-memory `BM25Index`, and persist.
- **Why `reconstruct_n()` instead of OpenSearch/Chroma:** Keeps the entire application zero-server and single-directory (`index/`), avoids re-embedding unchanged books, and finishes updates in milliseconds.

### Improvement 15: Non-Blocking Tkinter Threads, JSON-Safe Live Streaming & Multi-Turn Follow-Up Memory
- **Problem:** Running ingestion or LLM calls directly on Tkinter's UI thread froze the window until the full JSON reply finished, and single-turn queries couldn't resolve follow-ups like *"Does it preserve order?"*.
- **Change (`src/pdf_rag/llm_client.py`, `src/pdf_rag/app.py`):**
  - Added `JsonAnswerStreamExtractor` + `_post_json_stream()` + optional `on_token` callback on `chat()` / `_call_ollama()` to stream only the unescaped `"answer"` string value live while keeping `"quote"`, `"sources"`, and `"confidence"` hidden until JSON validation and quote verification finish.
  - Moved `load_directory()` and `ask_question()` onto daemon `threading.Thread` workers with all Tkinter mutations marshaled safely through `self.root.after(0, ...)`.
  - Added rolling 3-turn `chat_history` with a **Follow-up memory (multi-turn)** toggle (default `True`) and **Clear History** button. `_build_retrieval_query()` prepends the prior user question for short/pronoun follow-ups (zero extra LLM calls), and `refine_with_openai()` appends the last 2 turns as context while still requiring facts to come exclusively from retrieved passages.
  - Fixed `strict_docs=False` so unchecking **Documents only** triggers streaming general-knowledge fallback whenever RAG returns `0%` confidence, while `0%` refusals always clear stray citations (`Sources: None cited`) and skip `chat_history`.

### Improvement 16: Modern CustomTkinter Desktop UI
- **Problem:** Classic `tkinter` widgets (`tk.Button`, `tk.Entry`, `tk.Checkbutton`, `tk.Text`) without Windows HiDPI awareness looked dated (Windows 95/XP styling) and lacked Dark/Light theming.
- **Change (`pyproject.toml`, `src/pdf_rag/app.py`):** Migrated the desktop GUI to **`CustomTkinter`** (`CTkFrame` rounded cards, `CTkEntry` with placeholder & `<Return>` submit, `CTkCheckBox`, `CTkProgressBar`, `CTkTextbox`, Dark/Light `CTkSegmentedButton`, native HiDPI scaling, and live folder status indicator) while keeping zero web-server overhead.

### Improvement 17: Multi-Book Diversity Cap (`max_per_source=2`) & Mechanism-Focused Query Expansion
- **Problem:** On `"How to filter a dataframe column by a value in Pandas?"`, `From_SQL_to_Pandas.pdf` p.5 (`Filter Rows`, `df[df['CustID']== 2]`) ranked **#11** in FAISS, yet repetitive `Coffee_Break_Pandas.pdf` puzzle boilerplate pushed it to hybrid rank **#21** (outside `rerank_candidates=15`) and filled all top-4 slots from a single book.
- **Change (`src/pdf_rag/database_builder.py`, `src/pdf_rag/app.py`, `src/pdf_rag/llm_client.py`):**
  - Widened retrieval in `app.py` from `50 -> 15` to **`60 -> 25`** and added a two-pass `max_per_source=2` diversity cap in `rerank_parent_contexts()` (Pass 1 ensures concise cheat sheets survive; Pass 2 backfills remaining slots so single-PDF folders are never starved).
  - Updated `expand_query()` so Query 2 explicitly avoids repeating the question's main verb and names the underlying textbook term (e.g., `"boolean indexing"` for filtering rows).

### Improvement 18: Stage-3 Pre-Rerank Diversity Cap & Original-Query-Only Reranking
- **Problem:** After shrinking the corpus to 14 PDFs, `"How to filter a pandas DataFrame column by a value?"` still missed `From_SQL_to_Pandas.pdf` p.5 in both single-query and Multi-Query modes (even though incremental delete kept all 29,534 vectors intact and p.5 stayed `#11` in FAISS):
  1. **Stage-3 candidate pool monopolization:** Post-rerank `max_per_source=2` only ran *after* reranking (`25 -> 4`). `Coffee_Break_Pandas.pdf` claimed **21 of 25** Hybrid RRF slots (and **13 of the top 13**), pushing `From_SQL_to_Pandas.pdf` p.5 to slot `#26`—one past `rerank_candidates=25`—so the Cross-Encoder never saw it.
  2. **Multi-Query logit hijacking:** Passing `extra_queries` into `rerank_parent_contexts()` took an uncalibrated `max()` over raw MS-MARCO Cross-Encoder logits across queries. Short keyword expansions like `"pandas .loc indexing"` scored far higher on literal `.loc` pages (`Coffee_Break_Pandas.pdf` pp. 43, 60, 68, 69) than a natural-language question scored on the real answer, inflating `top_score` and causing `max_score_drop=3.0` to prune `From_SQL_to_Pandas.pdf` p.5 before `max_per_source=2` ran.
- **Change (`src/pdf_rag/database_builder.py`, `src/pdf_rag/app.py`):**
  - Added two-pass `candidate_max_per_source` pre-rerank diversity capping to `retrieve_parent_contexts()` and `retrieve_for_query()` (both single-query and Multi-Query round-robin pooling, with overflow backfill so single-PDF folders still fill the pool). Widened `app.py` to `candidate_k=80, rerank_candidates=30, candidate_max_per_source=8` (post-rerank `max_per_source=2`).
  - Changed Stage 4 in `retrieve_for_query()` to pass `extra_queries=None` into `rerank_parent_contexts()`. Multi-Query still widens Stage 1–3 recall across vocabulary gaps, while the Cross-Encoder scores strictly against the user's original question—stopping tangential keyword expansions from hijacking `max_score_drop` and cutting Multi-Query GPU rerank work by ~3x.

### Improvement 19: `BAAI/bge-reranker-base` Reranker Upgrade & 6-Passage Budget for 8B+ Models
- **Problem:** On phrasing shifts such as `"How to filter a pandas dataframe column by an specific value?"`, the 22M-param prose reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` favored surface-word matches (`"Select specific column"` p.3 at `1.60`, unrelated regex cleanup at `1.19`) over `From_SQL_to_Pandas.pdf` p.5 (`1.08`), pushing the right answer out of the top-4 cutoff by `0.11` logits.
- **Change (`src/pdf_rag/database_builder.py`, `src/pdf_rag/llm_client.py`, `src/pdf_rag/app.py`, `tests/test_llm_client.py`):**
  - Switched `DEFAULT_RERANKER_MODEL` to **`BAAI/bge-reranker-base`** (278M XLM-RoBERTa). Benchmarked on the 14-PDF corpus, it ranked `Pandas_Cheat_Sheet.pdf` p.1 at `#2` (`0.90`) and `From_SQL_to_Pandas.pdf` p.5 at `#5` (`0.59`) for `"specific value"`, `#1` (`0.95`) and `#4` (`0.76`) for `"value"`, kept `The Quick Python Book.pdf` pp. 49/86 in the top 4 (`0.96–0.99`) for deduplication, and dropped unrelated `parquet` noise to `0.06–0.08` (~600–880 ms on RTX A4000).
  - Bumped `recommended_max_parents()` for 8B+ models from **`4` → `6`** (keeping compact `<=3.5B` models at `3`) and recalibrated `app.py`'s pruning thresholds for `bge-reranker-base`'s `[0.0, 1.0]` sigmoid scale (`min_rerank_score=0.25`, `max_score_drop=0.60`).

### Improvement 20: Background Reranker Pre-Warm & In-Memory Repeat-Question Cache
- **Change (`src/pdf_rag/database_builder.py`, `src/pdf_rag/app.py`, `tests/test_app_grounding.py`):**
  - Added a `threading.Lock()` in `DatabaseBuilder._get_reranker()` and launched a daemon pre-warm thread right after folder ingestion finishes so the first question skips the `BAAI/bge-reranker-base` load pause without double-loading weights.
  - Added a bounded in-memory repeat-question cache (`_MAX_ANSWER_CACHE = 64`, 0 bytes on disk) keyed on `(normalized_retrieval_query, index_revision, model_name, expand_query, strict_docs)`. Only verified answers (`confidence > 0.0` and cited sources) are cached, and the cache clears automatically whenever the index is rebuilt or incrementally updated.

### Improvement 21: Full OCR Confirmation Prompt & Per-File Ingestion Progress
- **Problem:** `Nemotron-3.5-Parse` was verified healthy (`5.28 s` on light pages, `21.54 s` on dense cheat sheets, `1.283 GB -> 0.010 GB` VRAM unload), yet checking **Full OCR** on a 23-PDF / `4,821`-page folder triggers ~7–28 hours of inference with zero per-file progress output.
- **Change (`src/pdf_rag/app.py`):**
  - Added a `messagebox.askyesno` confirmation prompt when **Full OCR** is checked on folders exceeding `100` pages, reporting exact PDF count, page count, and estimated GPU time (`~5–15 s/page`).
  - Added per-file progress logging (`[i/N] Reading/OCR parsing ...`) and smooth progress-bar updates during both full builds and incremental updates.

---

## 3. Verified Baseline (15-PDF Index, RTX A4000 8 GB)

- **Code Quality & Unit Tests:**
  - `ruff format src scripts tests` and `ruff check src scripts tests`: **0 issues**.
  - `tests/` (`test_app_grounding.py`, `test_hybrid_and_rerank.py`, `test_llm_client.py`, `test_ocr_parser.py`): **32/32 passing**.
- **Live End-to-End GUI / Pipeline Checks (`index/` with 7,936 parents & 33,864 children):**
  - **`hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M` (`4.90 GB` VRAM, Multi-Query ON):** Answered list deduplication accurately (`list(set(original_list))`) at **100% confidence**, citing **`The Quick Python Book.pdf, page 86`**.
  - **`LiquidAI/lfm2.5-2.6b` (`1.70 GB` VRAM, 4 GB-GPU-compatible, Multi-Query ON):**
    - Grounded query (list deduplication): **90% confidence**, citing `Mastering.Python.2nd.Edition.pdf, page 132; The Quick Python Book.pdf, page 49`.
    - Negative control (`"How do I open and read a Parquet file in Python using pandas?"`): Cleanly refused (**0% confidence**, `Sources: None cited`)—verified across all 4,488 pages that `"parquet"` appears only once in a format bullet list (`Mastering.Python.2nd.Edition.pdf`, p.554) with no code instructions.

---

## 4. Related Deep-Dive Documentation

- [`README.md`](../README.md) — Architecture diagram, two-phase workflow, and quick-start guide.
- [`why-hybrid-search-and-reranking.md`](why-hybrid-search-and-reranking.md) — Hybrid BM25+FAISS, RRF, Round-Robin Multi-Query, and MaxP Cross-Encoder design details.
- [`ocr-and-layout-parsing-guide.md`](ocr-and-layout-parsing-guide.md) — `nvidia/Nemotron-3.5-Parse` setup, `auto`/`full`/`off` modes, LaTeX table conversion, and VRAM isolation.
- [`local-llm-and-hardware-guide.md`](local-llm-and-hardware-guide.md) — Mobile GPU VRAM budgets (`4 GB / 6 GB / 8 GB`), Liquid AI benchmarks, and `.env` profiles.
- [`rag-landscape-and-enterprise-architecture.md`](rag-landscape-and-enterprise-architecture.md) — Industry RAG architecture patterns (storage, retrieval, evaluation, deployment).
