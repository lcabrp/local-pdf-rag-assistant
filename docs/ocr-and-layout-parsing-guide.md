# Local OCR & Layout Parsing Guide (`nvidia/Nemotron-3.5-Parse`)

This document explains *why* **`nvidia/Nemotron-3.5-Parse`** was chosen for OCR and table/layout extraction in `local-pdf-rag-assistant`, the runtime lessons learned on Windows, measured GPU benchmarks, and how the **Load $\to$ Parse $\to$ Unload** VRAM lifecycle fits 4 GB–8 GB mobile GPUs.

---

## 1. Why `nvidia/Nemotron-3.5-Parse` (vs. Parse 2.0 or Legacy OCR)

1. **Compact Sub-1B Footprint (631M parameters):**
   Combines a **C-RADIOv4-SO400M** vision encoder with an **mBART** decoder (`bfloat16`), using only **~1.41–1.44 GB peak VRAM** during inference—fitting easily on 4 GB (`A1000`), 6 GB (`A2000`), and 8 GB (`RTX 2000 / A4000`) laptop GPUs.
2. **Supersedes Nemotron Parse 2.0:**
   Released October 2026, Nemotron 3.5 Parse jumps from `63.91` to `72.74` (single-pass) on ParseBench and lowers character error rates across dense technical layouts and tables.
3. **Structure & Visual Callouts (Not Just Raw Strings):**
   Unlike legacy OCR engines (e.g., Tesseract), Nemotron preserves headings, code blocks, reading order, visual callout badges (`➊`, `➋`, `❸`), and structured tables.

---

## 2. Why Native Windows PyTorch (`transformers`) Instead of Ollama

- **Architecture Constraint:** `Nemotron-3.5-Parse` is a specialized encoder-decoder parser (`C-RADIOv4 + mBART`) loaded via `transformers` with `trust_remote_code=True`, rather than a standard causal LLM supported out-of-the-box by Ollama.
- **Zero Server Overhead:** It runs directly inside the project's `.venv` (`torch==2.11.0+cu128`, `transformers==5.22.2`, `torchvision`, `timm`, `pillow`, `beautifulsoup4`).

### Critical Inference Gotcha (`add_special_tokens=False` + `GenerationConfig`)
During our initial smoke test, calling `processor(text=[TASK_PROMPT], images=[image])` with the default `add_special_tokens=True` produced only `<s><s><s>...` tokens.
- **Why:** `TASK_PROMPT` (`</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>`) already starts with `</s><s>`. `add_special_tokens=True` appends a **trailing `</s>` (`EOS` token ID `2`)** to the prompt, causing the decoder to immediately emit `</s>` and stall.
- **Fix (in `src/pdf_rag/ocr_parser.py` & `scripts/test_nemotron_parse.py`):** Always pass `add_special_tokens=False` and `GenerationConfig.from_pretrained("nvidia/Nemotron-3.5-Parse")`.

---

## 3. Measured GPU Benchmarks (`NVIDIA RTX A4000 Laptop GPU`, 150 DPI, `bfloat16`)

| Test Page | Image Size | Load Time (Cached) | Inference Time | Peak VRAM | VRAM After `.unload()` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Synthetic Maintenance PDF (Prose + 3-Col Table)** | `1275x1650 px` | `3.82 s` | `2.74 s` | **1.44 GB** (`1.48 GB` reserved) | **0.009 GB** (`0.021 GB` reserved) |
| **`The Quick Python Book.pdf` (Page 86, Dense Code + Prose)** | `1107x1388 px` | `3.43 s` | `6.04 s` | **1.41 GB** (`1.44 GB` reserved) | **0.009 GB** (`0.021 GB` reserved) |

---

## 4. Architecture: Hybrid `auto` / `full` / `off` Modes & VRAM Lifecycle

### Why Three OCR Modes (`DocumentHandler` in `src/pdf_rag/document_handler.py`)
Running a vision Transformer at ~3–6 s/page across an 11-book digital textbook folder (~3,000 pages) would take ~3–5 hours, whereas `PyMuPDF` extracts clean digital pages in milliseconds.

| Mode | Behavior | Best For |
| :--- | :--- | :--- |
| **`auto` *(Default)*** | Runs fast `PyMuPDF` `page.get_text()` first. Triggers `Nemotron-3.5-Parse` **only** when a page yields `< 50` chars (`min_text_chars=50`) **and** contains at least one embedded image (`bool(page.get_images())`), skipping blank and text-only chapter-divider pages. | Mixed directories and large digital book folders—zero slowdown on digital/divider pages, automatic OCR on scanned/image pages. |
| **`full`** *(GUI checkbox: `Full OCR / Table Parse`)* | Rasterizes every page at `150 DPI` and runs `Nemotron-3.5-Parse`. | Smaller PDFs (5–30 pages) packed with bordered tables, multi-column layouts, or embedded diagrams. |
| **`off`** | `PyMuPDF` text extraction only; never loads Nemotron weights. | Purely digital corpora or CPU-constrained environments. |

### LaTeX Table Normalization & Line-Break De-Hyphenation
- `clean_nemotron_output()` in `src/pdf_rag/ocr_parser.py` strips bounding-box/class control tags (`<x_...>`, `<y_...>`, `<class_...>`) and converts every `\begin{tabular}` block into a **GitHub-Flavored Markdown table** (`| Col1 | Col2 |`), which tokenizes cleanly for BM25 keyword search and is immediately readable by compact local LLMs.
- `clean_extracted_text()` in `src/pdf_rag/document_handler.py` then repairs column-wrap hyphens (`mem-\nbership` $\to$ `membership`) using a strict letter-hyphen-newline-lowercase regex so broken prose words are restored for BM25 and embeddings without touching error codes (`E-409`), code blocks, or Markdown tables.

### Phase 1 VRAM Isolation (`Load -> Parse -> Unload`)
```text
Phase 1A: PDF Ingestion (DocumentHandler)
  └─► Lazily loads Nemotron-3.5-Parse (~1.44 GB VRAM) only if a page needs OCR
  └─► `finally: doc_handler.release_ocr_resources()` deletes weights + flushes CUDA cache (~0.009 GB)
Phase 1B: Chunking & Embedding (DatabaseBuilder)
  └─► Loads all-mpnet-base-v2 (~0.42 GB) -> builds FAISS QT_fp16 + BM25
Phase 2: Interactive Querying
  └─► Cross-Encoder (~0.09 GB) + Ollama LiquidAI/lfm2.5 (~1.70 - 4.90 GB)
```
Because OCR runs *only* during Phase 1 and unloads immediately afterward, **0 GB of OCR VRAM** competes with embeddings, reranking, or Ollama during Q&A—keeping the full stack compatible with **4 GB RTX A1000** laptops.
