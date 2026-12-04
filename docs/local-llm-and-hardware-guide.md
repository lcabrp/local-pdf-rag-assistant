# Local-First LLM & Mobile GPU Configuration Guide

This document summarizes the complete **`local-pdf-rag-assistant`** architecture built so far, the **local-first / cloud-fallback** LLM design, and the recommended **Liquid AI (LFM2.5)** models and `.env` configurations for mobile GPUs (**4 GB A1000**, **6 GB A2000**, and **8 GB RTX 2000 / A4000**).

---

## 1. What We Have Built So Far

`local-pdf-rag-assistant` is a **100% local-first**, framework-free RAG system organized in a standard `src/` layout:

1. **Two-Tier (Small-to-Big) Storage (`src/pdf_rag/database_builder.py`):**
   - **Child Chunks (~250 chars, word-boundary safe):** Embedded with `all-mpnet-base-v2` into a 16-bit quantized FAISS index (`QT_fp16`, cutting index size by 50%) and indexed into an in-memory **Okapi BM25** inverted index.
   - **Parent Store (~1,500 chars, 200-char overlap):** Stored in `index/metadata.json` with `source` filename and 1-based `page` number.
2. **4-Stage Local Retrieval Pipeline (`retrieve_for_query`):**
   - **Optional Pre-Stage:** **Expand query (Multi-Query)** (`expand_query()`) generates 2 alternative queries (paraphrase + concept/solution query) to bridge vocabulary gaps before search.
   - **Stage 1:** Dense FAISS (`candidate_k=50`) + Lexical Okapi BM25 with light inflection stemming (`candidate_k=50` via `src/pdf_rag/hybrid_search.py`).
   - **Stage 2:** Scale-invariant **Reciprocal Rank Fusion (`rrf_k=60`)**.
   - **Stage 3:** Deduplicated Parent expansion (`rerank_candidates=15` unique 1,500-char windows, pooled round-robin across variants when Multi-Query is enabled).
   - **Stage 4:** Local GPU **MaxP Cross-Encoder Reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, scoring focused ~250-char child spans across all query variants and taking each parent's max score) $\to$ **top 4 parents**.
3. **Grounding, Inspection & Evaluation (`src/pdf_rag/app.py`, `scripts/eval_retrieval.py`):**
   - **Fast Unchanged-Folder Load:** Checks MD5 file hashes *before* PyMuPDF parsing so unchanged directories skip PDF extraction completely.
   - **Documents only (refuse if not found):** Defaults to `True` so the app refuses to guess from general LLM weights when no PDF passage matches.
   - **Show retrieved passages:** Optional GUI checkbox to inspect the exact 4 parent passages before the LLM answer (separating retrieval errors from generation errors).
   - **Expand query (Multi-Query):** Optional GUI checkbox to print and search 2 LLM-generated query variants alongside your original question.
   - **Verified Page Citations:** Maps `[1]..[4]` labels back to `<filename>.pdf, page <N>` and drops any ungrounded label.
   - **Defensive Small-Model JSON Parsing:** `_parse_confidence()` and `_resolve_sources()` gracefully handle string confidence levels (`"High"` $\to$ `85%`) and string `"sources"` fields emitted by compact local models.
   - **Local Retrieval Benchmark (`scripts/eval_retrieval.py`):** Evaluates Dense-only vs. Hybrid+Rerank Hit@3 latency and accuracy locally with zero OpenAI calls.
4. **Local-First LLM Generation with No-CPU-Spill Guard (`src/pdf_rag/llm_client.py`):**
   - Calls local **Ollama (`/api/chat`)** first with `"think": false`, `"format": "json"`, a fixed `"num_ctx": 4096`, and `num_predict: 2048` (`1024` for query expansion) so reasoning GGUFs like `LFM2.5-8B-A1B` never truncate before emitting `message.content`.
   - Inspects Ollama's **`/api/ps`** endpoint (`size_vram` vs `size`). If any layers spill to CPU (`size_vram < 99%` of `size`) or Ollama is unreachable/malformed, it automatically falls back to **OpenAI (`gpt-6-luna`)**.
5. **Python Environment Note:**
   - Pinned to **Python 3.14.10** (`.python-version`, `requires-python = ">=3.13,<3.15"` in `pyproject.toml`) because `faiss-cpu==1.16.0` does not yet ship Windows (`win_amd64`) wheels for Python 3.15.

---

## 2. VRAM Budget on Mobile GPUs

In this application, PyTorch shares the GPU with Ollama:

| Component | Approx. VRAM Usage |
| :--- | :---: |
| `SentenceTransformer("all-mpnet-base-v2")` | ~0.42 GB |
| `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` | ~0.09 GB |
| PyTorch CUDA Context | ~0.30 GB |
| **RAG Retrieval Baseline (before LLM)** | **~0.81 GB** |
| Windows Display / Desktop Overhead | ~0.40 – 0.80 GB |

That leaves roughly **~2.4 GB free on a 4 GB A1000**, **~4.4 GB free on a 6 GB A2000**, and **~6.4 GB free on an 8 GB 2000/A4000**.

---

## 3. Advised Liquid AI (LFM) & Fallback Models

### Recommended Models by Hardware Tier

| Hardware Tier | Recommended Model | Pull Command | Approx. Size | Why This Tier |
| :--- | :--- | :--- | :---: | :--- |
| **8 GB GPU (`RTX A4000`, `RTX 2000`)** | **`hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M`** *(Primary)* | `ollama pull hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M` | **~4.9 GB** | 8.3B MoE (**1.5B active**/token). Best multi-passage reasoning and exact citations across 4 full parent windows. *Requires Ollama v0.17.1+.* |
| **4 GB–6 GB GPU (`RTX A1000`, `RTX A2000`)** | **`LiquidAI/lfm2.5-2.6b`** *(Primary)* | `ollama pull LiquidAI/lfm2.5-2.6b` | **~1.7 GB** | Fits 100% in VRAM alongside PyTorch (`~0.81 GB`) with fast warm latency (~3 s) and clean grounded refusals. Uses `max_parents=3` + score-gap pruning in auto/compact mode. |
| **CPU-Only Laptop / Tight 4 GB GPU** | **`LiquidAI/lfm2.5-2.6b`** or **`hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF`** | `ollama pull hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF` | **< 1.0–1.7 GB** | Compact non-thinking Liquid models stay fast enough on modern laptop CPUs (16 GB+ system RAM) and tight 4 GB GPUs. When no CUDA GPU is detected, the CPU-spill guard automatically stands down so CPU-only laptops run 100% locally without an API key. |
| **6 GB+ Secondary** | `hf.co/LiquidAI/LFM3-1.7B-GGUF` | `ollama pull hf.co/LiquidAI/LFM3-1.7B-GGUF` | ~1.1 GB | Compact LFM3 fallback, though `lfm2.5-2.6b` outperformed it on Pandas code extraction. |
| **8 GB Borderline** | `gemma4:e4b-it-qat` | `ollama pull gemma4:e4b-it-qat` | ~6.1 GB | Strong 4B QAT model, but close to the 8 GB ceiling once PyTorch (~0.81 GB) + KV cache are loaded. |

### Automatic Hardware Selection (`OLLAMA_MODEL=auto`)
You do **not** have to manually change `.env` between laptops if `OLLAMA_MODEL=auto` (the default in `.env.example`):
1. `LocalFirstLLMClient.resolve_ollama_model()` reads your CUDA GPU's total VRAM (`detect_gpu_vram_gb()`) and inspects locally installed Ollama models (`GET /api/tags`).
2. **8 GB+ GPUs (`>= 7.5 GB`):** Picks `hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M` if pulled, otherwise falls back down the preference list to `LiquidAI/lfm2.5-2.6b`.
3. **4 GB–6 GB GPUs (A1000 / A2000) & CPU-Only Laptops:** Automatically skips 8B models and picks `LiquidAI/lfm2.5-2.6b` (or `LFM2.5-1.2B-Instruct`).
4. **Automatic GPU-Spill Guard (`_should_enforce_gpu_only()`):** On CUDA machines, `/api/ps` verifies `size_vram >= 99% * size` so an oversized model falls back instead of crawling on CPU; on CPU-only laptops (no CUDA GPU), the guard automatically allows CPU execution so compact Liquid models run completely offline with zero `OPENAI_API_KEY`. Override anytime with `OLLAMA_REQUIRE_GPU_ONLY=true|false`.
5. **Adaptive Context & Citation Hardening for Compact Models (`<= 3.5B`):**
   - `recommended_max_parents()` drops the prompt context from **4** to **3** passages for compact models (`<= 3.5B`), and `rerank_parent_contexts()` prunes weak trailing passages (`min_rerank_score=0.0`, `max_score_drop=3.0`) so off-topic distractors don't confuse a 2.6B model.
   - Prompts wrap each passage with explicit `=== Passage [pos] === ... === End Passage [pos] ===` tags + MaxP `Key excerpt:` hints, run with greedy decoding (`temperature=0.0`), and cross-check any returned verbatim `"quote"` in `_resolve_sources()` to deterministically correct miscounted bracket labels.

### Models to Avoid for This Pipeline

| Model | Why to Avoid |
| :--- | :--- |
| **`lfm2.5-thinking:1.2b`** *(731 MB)* | Although it fits 100% in VRAM (`0.79/0.79 GB`), it is a reasoning (`-thinking`) model. Forcing `"think": false` + `"format": "json"` over 3 parent passages caused it to echo the user's question back at `0%` confidence. Use **Instruct** variants instead. |
| **`gemma4:12b`** *(7.6 GB)* | Exceeds available VRAM on 4 GB, 6 GB, and 8 GB GPUs once PyTorch + KV cache + OS overhead are included, causing CPU spill. |

---

## 4. `.env` Configurations

Copy `.env.example` to `.env` and configure the target model for the laptop you are testing on.

### A. Recommended Portable Default (All Laptops — `auto`)
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=auto

# Cloud fallback (only called if Ollama is offline or spills to CPU)
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-6-luna
```

### B. Pin 4 GB / 6 GB Laptops Explicitly (Liquid 2.6B)
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=LiquidAI/lfm2.5-2.6b

# Cloud fallback (only called if Ollama is offline or spills to CPU)
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-6-luna
```

### C. Ultra-Low-VRAM 4 GB Laptop (Liquid 1.2B Instruct)
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF

OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-6-luna
```

### D. Pin 8 GB Laptop MoE Explicitly (Liquid 8B-A1B)
```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M

OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-6-luna
```

### E. 100% Offline Mode (No Cloud Key)
Omit `OPENAI_API_KEY` (or leave it unset). As long as Ollama is running and the model fits 100% in VRAM, `LocalFirstLLMClient` never instantiates the OpenAI client.

---

## 5. Live Benchmark Results & Takeaways (RTX A4000 Laptop)

### Initial Model Sweep (11-PDF Corpus, Fixed 4-Passage Context)
All three Liquid AI models were benchmarked side-by-side on the same retrieved parent passages across 3 queries (2 grounded Python/Pandas questions, 1 out-of-scope Kubernetes refusal):

| Model | VRAM Used | Warm Latency | Q1 (Set Duplicates) | Q2 (Pandas `read_csv`) | Q3 (Kubernetes Refusal) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`hf.co/LiquidAI/LFM3-1.7B-GGUF`** | **1.09 GB** (100% GPU) | 2.8–3.4 s *(8.1 s cold)* | 75% `['[1]', '[2]']` *(Accurate)* | **0% `[]` *(Missed passage)*** | 0% `[]` *(Clean refusal)* |
| **`LiquidAI/lfm2.5-2.6b`** | **1.70 GB** (100% GPU) | **2.9–3.1 s** *(5.0 s cold)* | **90%** `['[2]']` *(Accurate)* | **90%** `['[1]', '[2]']` *(Accurate)* | 0% `[]` *(Clean refusal)* |
| **`hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M`** | **4.90 GB** (100% GPU) | 3.9–5.8 s *(29.1 s cold)* | **100%** `['[1]']` *(Crisp)* | **100%** `[3]` *(Crisp)* | 0% `[]` *(Clean refusal)* |

### Post-Hardening Verification (15-PDF Corpus w/ `auto` Nemotron OCR)
After adding MaxP child-span reranking, `max_parents=3` + score-gap pruning, `Key excerpt:` highlighting, and quote-verified citations, **`LiquidAI/lfm2.5-2.6b`** solved the exact list-deduplication query cleanly in both Single-Query and Multi-Query mode (**90%** confidence, `The Quick Python Book.pdf, page 86`).

### Key Takeaways
1. **Use `OLLAMA_MODEL=auto` across all hardware tiers:**
   - **8 GB GPUs (`RTX A4000 / RTX 2000`):** Picks **`hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M`** (~4.90 GB VRAM, `100%` confidence and highest multi-passage accuracy).
   - **4 GB–6 GB GPUs (`A1000 / A2000`) & CPU-Only Laptops:** Picks **`LiquidAI/lfm2.5-2.6b`** (~1.70 GB, fast even on CPU-only systems, and uses `max_parents=3` + score-gap pruning + `Key excerpt:` + quote verification).
2. **Skip `hf.co/LiquidAI/LFM3-1.7B-GGUF` when `lfm2.5-2.6b` fits:**
   - Although `LFM3-1.7B` uses only 1.09 GB, it missed `pd.read_csv("Cars.csv")` in Passage `[2]`/`[3]`, whereas `lfm2.5-2.6b` costs only +0.61 GB and answered reliably.
