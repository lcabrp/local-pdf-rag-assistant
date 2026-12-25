# Local PDF RAG Assistant

**Privacy-First Local PDF RAG Assistant** — A native Python desktop application for querying local PDF collections with page-level citations using **PyMuPDF**, **NVIDIA Nemotron-3.5-Parse OCR**, **PyTorch embeddings & MaxP Cross-Encoder reranking** (`CUDA` / `MPS` / `CPU`), **FAISS `QT_fp16` + Okapi BM25 Hybrid Search (RRF)**, **Multi-Query expansion**, and **local-first Ollama (`LiquidAI/lfm2.5`)** with optional OpenAI (`gpt-6-luna`) cloud fallback.

---

## 1. Problem, Scope & Design Philosophy

- **Problem solved:** Extracting reliable, page-cited answers from dense local PDFs (technical manuals, reference books, scanned reports) without uploading sensitive documents to third-party servers.
- **How it works:** Runs ingestion, OCR, hybrid vector + lexical search, Cross-Encoder reranking, and LLM synthesis locally on consumer hardware—from **CPU-only laptops** to **4–8 GB mobile GPUs** (`RTX A1000 / A2000 / A4000`)—at **\$0 mandatory API cost**. Cloud fallback via OpenAI is strictly opt-in via `OPENAI_API_KEY`, keeping document privacy under the user's control.
- **Scope:** Built directly in transparent, inspectable Python (`src/pdf_rag/`) without orchestration frameworks (LangChain/LlamaIndex) or external database servers, targeting single-user local desktop workflows rather than multi-tenant cloud deployments.

### Key Highlights
1. **Zero Framework Bloat:** Written in clean, well-commented, inspectable Python (`src/pdf_rag/`).
2. **Two-Tier (Small-to-Big) Dictionary Retrieval:**
   - **Child Chunks (~250 chars, word-boundary safe):** Embedded into FAISS and indexed into an in-memory Okapi BM25 inverted index for sharp, high-precision matching.
   - **Parent Store (`{parent_id: {"text", "source", "page"}}`):** Stores ~1,500-character overlapping page windows in a Python dictionary. When child chunks match, `retrieve_parent_contexts()` deduplicates their `parent_id`s and expands them into full surrounding parent sections.
3. **Hybrid Search (FAISS Dense Vector + Okapi BM25 with Light Stemming + RRF):**
   - Pure embeddings understand paraphrased concepts but blur exact technical strings (`E-409`, `Clause 14.3(b)`).
   - `hybrid_search.py` pairs FAISS L2 vector search with an inverted-index Okapi BM25 engine (with lightweight inflection stemming `_light_stem()` so `remove` matches `removed`) and merges candidates via **Reciprocal Rank Fusion (RRF)**.
4. **Round-Robin Multi-Query Expansion & MaxP Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`):**
   - When **Expand query (Multi-Query)** is checked, `expand_query()` generates 2 alternative queries (a paraphrase + a concept/solution query). Each variant searches independently and feeds candidates via **round-robin per-query parent pooling** so generic paraphrases cannot outvote concept hits.
   - `rerank_parent_contexts()` uses **MaxP (Max-Child) Cross-Encoder reranking**: scoring focused ~250-char child spans in one batched GPU pass against all query variants and ranking each parent by its highest child score (eliminating false co-occurrence and signal dilution) before returning the **top 4 full 1,500-char parents**.
5. **VRAM-Aware Auto-Model Selection & No-CPU-Spill Guard (`src/pdf_rag/llm_client.py`):**
   - With `OLLAMA_MODEL=auto` (default), `LocalFirstLLMClient` inspects CUDA VRAM and Ollama `/api/tags` to pick the strongest installed model that fits—`hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M` on **8 GB** GPUs (`4` parents) or `LiquidAI/lfm2.5-2.6b` on **4–6 GB** A1000/A2000 GPUs (`3` parents + score-gap pruning)—and checks `/api/ps` (`size_vram` vs. `size`) to fall back to OpenAI (`gpt-6-luna`) if Ollama is offline or spills to CPU.
6. **Anti-Hallucination Quote-Verified Citations, Refusal Mode & Inspection Controls:**
   - **Documents only (refuse if not found)** defaults to `True` so the model refuses rather than guessing from general weights.
   - **Show retrieved passages** displays the exact retrieved snippets sent to the LLM so you can distinguish retrieval errors from generation errors.
   - Each passage highlights its highest-scoring MaxP `Key excerpt:` inside explicit `=== Passage [pos] === ... === End Passage [pos] ===` tags, and `_resolve_sources()` cross-checks any verbatim `"quote"` against the passages to fix miscounted bracket labels deterministically.
7. **Hybrid Local OCR, Table Parsing & De-Hyphenation (`nvidia/Nemotron-3.5-Parse`, 631M):**
   - Defaults to **`auto` OCR mode**: uses instant `PyMuPDF` extraction on digital pages and automatically invokes `Nemotron-3.5-Parse` (~1.44 GB peak VRAM) on scanned/image-only pages (`< 50` chars).
   - Optional **Full OCR / Table Parse** GUI checkbox runs Nemotron on every page and converts LaTeX `\begin{tabular}` output into Markdown pipe tables.
   - Repairs split PDF line-break words (`mem-\nbership` $\to$ `membership`) via `clean_extracted_text()` while preserving error codes, code blocks, and Markdown tables.
   - Explicitly unloads OCR weights (`~0.009 GB` VRAM) before embeddings or Ollama run so **4 GB–8 GB** GPUs never collide.
8. **Incremental Per-Document FAISS Updates (`QT_fp16`) & Portable Acceleration (`CUDA` / `MPS` / `CPU`):**
   - Automatically detects `cuda` (any NVIDIA GPU), `mps` (Apple Silicon), or `cpu`.
   - Uses `faiss.IndexScalarQuantizer(dimension, faiss.ScalarQuantizer.QT_fp16)` (`float16`, 2 bytes/dim), cutting `index/index.faiss` in half (`77.67 MB` $\to$ **`38.84 MB`** for 26.5k chunks).
   - Diffs MD5 hashes per file (`diff_files()`): unchanged folders load instantly, pure additions append directly, and modifications/deletions reconstruct unchanged `QT_fp16` vectors in RAM so only changed PDFs are parsed and re-embedded.
9. **Modern CustomTkinter Desktop UI, Non-Blocking Streaming & Multi-Turn Memory (`app.py`, `llm_client.py`):**
   - Uses `CustomTkinter` rounded card layouts, native HiDPI scaling, Dark/Light theme switcher, and `<Enter>` submit—with no web server or browser required.
   - Ingestion and Q&A run on background threads so the UI stays responsive.
   - `JsonAnswerStreamExtractor` streams readable `"answer"` tokens live from Ollama's JSON stream while keeping `"quote"`, `"sources"`, and `"confidence"` hidden until verified.
   - Optional **Follow-up memory (multi-turn)** (default on, with **Clear History**) contextualizes short/pronoun follow-ups (e.g., *"Does it preserve order?"*) for retrieval without extra LLM calls.

---

## 2. Architecture & Order of Operations

The application operates in two distinct phases: **Phase 1: Ingestion** (run once when a folder changes) and **Phase 2: Querying** (run on every user question).

```
========================= PHASE 1: INGESTION (One-Time Per Folder) =========================
1. Curated PDF Folder (e.g., 2–5 related PDFs)
      │
      ▼ [MD5 Hash Check first; then PyMuPDF + auto/full Nemotron-3.5-Parse OCR -> unload VRAM]
2. Per-Page Records: [{"source": "Book.pdf", "page": 187, "text": "..."}]
   (Digital pages via PyMuPDF; scanned pages / Full OCR via Nemotron + Markdown tables)
      │
      ▼ [build_embeddings() in database_builder.py]
3. Two-Tier Split:
   ├─► Parent Store Dict: {parent_id: {"text": ~1500 chars, "source": "Book.pdf", "page": 187}}
   └─► Child Chunks List: ~250-char word-safe slices linked to parent_id
      │
      ▼ [PyTorch + SentenceTransformer ("all-mpnet-base-v2") on CUDA GPU (batch_size=64)]
4. Dense Child Vectors (768 dimensions per child chunk)
      │
      ▼ [faiss.IndexScalarQuantizer (QT_fp16 - 16-bit float compression)]
5. Disk Persistence:
   ├─► index/index.faiss   (Compacted 16-bit vector index: ~38.8 MB for 26.5k chunks)
   └─► index/metadata.json (MD5 file hashes + child_chunks + child_metadata + parent_store)


========================= PHASE 2: QUERYING (Per User Question) ============================
1. User Enters Question in CustomTkinter Desktop GUI (app.py)
      │
      ▼ [Optional: Expand query (Multi-Query) -> expand_query() generates 2 synonym/concept queries]
      ├─► [Stage 1A - Dense Search]: PyTorch SentenceTransformer ("all-mpnet-base-v2") + FAISS (Top 50)
      └─► [Stage 1B - Lexical Search]: Okapi BM25 (with light stemming) over child_chunks (Top 50)
      │
      ▼ [Stage 2 - Reciprocal Rank Fusion (RRF) in hybrid_search.py]
2. Top-50 Fused Child Chunk Indices (combining semantic similarity + exact/stemmed keyword matches)
      │
      ▼ [Stage 3 - Two-Tier Parent Expansion: retrieve_parent_contexts() / Round-Robin Pooling]
3. Up to 15 Deduplicated Parent Contexts (~1,500 chars each, with source filename & page number)
      │
      ▼ [Stage 4 - MaxP Cross-Encoder Reranking: ms-marco-MiniLM-L-6-v2 on GPU]
4. Top-4 Reranked Parent Contexts (parents ranked by max child-span score across all query variants)
      │
      ▼ [Stage 5 - Grounded Synthesis: LocalFirstLLMClient -> Ollama (100% VRAM guard) or OpenAI fallback]
5. Validated JSON Reply: {"answer": "...", "sources": ["[1]"], "confidence": 0.95}
      │
      ▼ [_resolve_sources(): maps "[1]" -> "Book.pdf, page 187"]
6. GUI Displays Clean Answer + Model Used + Confidence % + Page Citations
```

---

## 3. Setup & Usage

> **Python Requirement:** Pinned to **Python 3.14.10** in `.python-version` (`requires-python = ">=3.13,<3.15"`). Python 3.15 is currently excluded because `faiss-cpu==1.16.0` does not yet publish Windows `win_amd64` wheels for 3.15.

```powershell
# 1. Install dependencies (including CUDA-enabled PyTorch on Windows/Linux)
uv sync

# 2. Pull the local Ollama model matching your laptop hardware
#    8 GB GPUs (RTX A4000 / 2000): hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M
#    4-6 GB GPUs (RTX A1000 / A2000) or CPU-only laptops: LiquidAI/lfm2.5-2.6b (or LFM2.5-1.2B-Instruct)
ollama pull LiquidAI/lfm2.5-2.6b

# 3. Configure environment (`OLLAMA_MODEL=auto` picks the best installed model automatically,
#    and CPU-only laptops run compact Liquid models locally without needing any cloud API key)
Copy-Item .env.example .env
# Optional: set OPENAI_API_KEY=... for cloud fallback, or override OLLAMA_MODEL=...

# 4. Launch the desktop GUI
uv run pdf-rag

# 5. Run unit tests
uv run python -m unittest discover -s tests -v
```

1. Click **Browse** and select a folder containing your PDFs (e.g., `data/pdfs/`).
2. The app diffs MD5 file hashes per PDF on a background thread: unchanged folders load instantly, added/modified/deleted PDFs update the `QT_fp16` index **incrementally** without re-embedding unchanged books, and scanned pages automatically use Nemotron OCR.
3. Enter a question, toggle **Documents only**, **Show retrieved passages**, **Expand query (Multi-Query)**, or **Follow-up memory (multi-turn)** as needed, and click **Get Answer** to stream the response live (use **Clear History** to reset follow-up context).

### Example Local Output (15-PDF Corpus, 100% Local Ollama)

```text
🔀 Expanded queries: How can I eliminate duplicate elements from a Python list while preserving order? | ...

✨ Answer:
To remove duplicates from a list, you can convert the list to a set (which automatically removes duplicates) and then back to a list.
🤖 Model: ollama/LiquidAI/lfm2.5-2.6b
📊 Confidence: 90%
📚 Sources: The Quick Python Book.pdf, page 86

# Grounded negative control (topic absent from indexed books):
✨ Answer:
The provided passages do not contain instructions on how to read a parquet file using Pandas.
🤖 Model: ollama/LiquidAI/lfm2.5-2.6b
📊 Confidence: 0%
📚 Sources: None cited
```

For detailed VRAM budgets, CPU-only vs. 4–8 GB GPU profiles, and Liquid AI benchmarks, see [`docs/local-llm-and-hardware-guide.md`](docs/local-llm-and-hardware-guide.md).

---

## 4. Repository Layout

```
local-pdf-rag-assistant/
├── src/
│   └── pdf_rag/                # Core installable package
│       ├── __init__.py
│       ├── app.py              # CustomTkinter desktop GUI, prompt builder, and source resolver
│       ├── database_builder.py # Two-Tier chunker, FAISS + BM25 hybrid retriever, and Cross-Encoder reranker
│       ├── document_handler.py # PyMuPDF scanner & hybrid PyMuPDF/Nemotron-3.5-Parse extractor
│       ├── hybrid_search.py    # Inverted-index Okapi BM25 and Reciprocal Rank Fusion (RRF)
│       ├── llm_client.py       # Local-first Ollama client (no-CPU-spill guard) + OpenAI fallback
│       └── ocr_parser.py       # Lazy Nemotron-3.5-Parse OCR, LaTeX->Markdown tables, VRAM unload
├── scripts/
│   ├── eval_retrieval.py       # Benchmark Dense-only vs. Hybrid+Rerank Hit@3 accuracy locally
│   ├── preview_pdfs.py         # CLI utility to inspect extracted text from PDFs
│   └── test_nemotron_parse.py  # 1-page GPU smoke test for NVIDIA Nemotron-3.5-Parse
├── docs/
│   ├── engineering-log-and-fixes.md                  # Chronological engineering log: what we built, fixed, and why
│   ├── local-llm-and-hardware-guide.md               # Local-first Ollama / Liquid AI models & 4-8 GB GPU guide
│   ├── ocr-and-layout-parsing-guide.md               # Nemotron-3.5-Parse OCR, table conversion & VRAM lifecycle
│   ├── rag-landscape-and-enterprise-architecture.md  # RAG storage, retrieval, and enterprise architecture guide
│   ├── sibling-repo-comparison-pdf-rag-assistant.md  # Side-by-side comparison & future upgrade notes for pdf-rag-assistant
│   ├── why-hybrid-search-and-reranking.md            # Before vs. After analysis of Hybrid BM25 + Cross-Encoder improvements
│   └── reference/
│       └── ngxson-simple-rag/                        # Reference 77-line RAG from scratch (demo.py + cat-facts.txt)
├── data/
│   └── pdfs/                   # Local PDF input directory (contents gitignored)
├── tests/
│   ├── __init__.py
│   ├── eval_questions.example.json # Template for 10-question local retrieval evaluation
│   ├── test_app_grounding.py       # Unit tests for quote-verified citation resolution & refusals
│   ├── test_hybrid_and_rerank.py   # Unit tests for BM25, RRF, Round-Robin Multi-Query & MaxP reranking
│   ├── test_llm_client.py          # Unit tests for auto-model selection, CPU-only mode & OpenAI fallback
│   └── test_ocr_parser.py          # Unit tests for Nemotron table conversion & off/auto/full OCR modes
├── index/                      # Persisted QT_fp16 FAISS index and UTF-8 metadata dictionary
├── pyproject.toml              # Dependencies & `pdf-rag` entry point managed via uv
├── .env.example                # Environment variable template
└── .gitignore                  # Git ignore rules
```

