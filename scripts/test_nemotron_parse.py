"""1-page smoke test for NVIDIA Nemotron-3.5-Parse (OCR + layout/table parsing) on local GPU.

Why this script exists before modifying DocumentHandler:
--------------------------------------------------------
`nvidia/Nemotron-3.5-Parse` (631M params, C-RADIOv4 + mBART) uses
`trust_remote_code=True` and was validated by NVIDIA against `transformers 5.14.x`.
Running a standalone 1-page smoke test first lets us verify:
  1. Compatibility with our `.venv` (`torch 2.11+cu128`, `transformers 5.22+`).
  2. Exact latency (seconds/page) and peak VRAM (GB) on our laptop GPU.
  3. Clean VRAM release (`del model; torch.cuda.empty_cache()`) so Phase 1 OCR
     leaves 0 GB VRAM overhead during embedding, reranking, and Ollama Q&A.

Usage:
  # Self-contained synthetic PDF page (heading + paragraph + table)
  uv run python scripts/test_nemotron_parse.py

  # Or point at a specific PDF file and 1-based page number
  uv run python scripts/test_nemotron_parse.py "path/to/file.pdf" --page 1 --dpi 150
"""

from __future__ import annotations

import argparse
import gc
import re
import sys
import time
from pathlib import Path

import pymupdf
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, GenerationConfig

MODEL_ID = "nvidia/Nemotron-3.5-Parse"
TASK_PROMPT = (
    "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
)

# Quick cleaner to preview readable Markdown when NVIDIA's full postprocessing.py isn't used
_CONTROL_TAG_RE = re.compile(
    r"<(?:x|y)_[\d.]+>|</?(?:s|predict_\w+|output_\w+|class_[^>]+)>"
)


def render_pdf_page(pdf_path: Path, page_num: int, dpi: int) -> Image.Image:
    """Render a 1-based page from an existing PDF to an RGB PIL Image."""
    with pymupdf.open(pdf_path) as doc:
        if page_num < 1 or page_num > len(doc):
            raise ValueError(
                f"Page {page_num} out of range (1..{len(doc)}) for {pdf_path}"
            )
        page = doc[page_num - 1]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def render_synthetic_test_page(dpi: int) -> Image.Image:
    """Create an in-memory 1-page PDF with heading, prose, and a bordered table, then render it."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)  # US Letter

    page.insert_text((50, 70), "Warehouse Hydraulic Maintenance Guide", fontsize=18)
    page.insert_text(
        (50, 110),
        "Section 14.3(b): Relief Valve Troubleshooting",
        fontsize=13,
    )
    page.insert_text(
        (50, 140),
        "When pressure exceeds 240 PSI during cold startup, inspect the manifold B relief valve.",
        fontsize=11,
    )

    # Draw a simple 3-column table to verify structured table extraction
    rows = [
        ("Error Code", "Component", "Recommended Action"),
        ("E-409", "Manifold B Relief Valve", "Clear blockage and recalibrate"),
        ("E-512", "Primary Pressure Sensor", "Replace sensor and zero gauge"),
    ]
    col_x = [50, 150, 330, 560]
    row_y = 185
    row_h = 28
    for r_idx, row in enumerate(rows):
        y0 = row_y + r_idx * row_h
        y1 = y0 + row_h
        for c_idx, cell in enumerate(row):
            rect = pymupdf.Rect(col_x[c_idx], y0, col_x[c_idx + 1], y1)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((col_x[c_idx] + 6, y0 + 18), cell, fontsize=10)

    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    doc.close()
    return img


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="1-page smoke test for NVIDIA Nemotron-3.5-Parse."
    )
    parser.add_argument("pdf_path", nargs="?", help="Optional path to a PDF file.")
    parser.add_argument(
        "--page", type=int, default=1, help="1-based page number (default: 1)."
    )
    parser.add_argument(
        "--dpi", type=int, default=150, help="Render DPI (default: 150)."
    )
    args = parser.parse_args()

    if args.pdf_path:
        pdf_file = Path(args.pdf_path)
        print(f"Rendering {pdf_file.name} page {args.page} at {args.dpi} DPI...")
        image = render_pdf_page(pdf_file, args.page, args.dpi)
    else:
        print(f"Rendering synthetic 1-page PDF (prose + table) at {args.dpi} DPI...")
        image = render_synthetic_test_page(args.dpi)

    print(f"Rendered image size: {image.width}x{image.height} px")

    use_cuda = torch.cuda.is_available()
    device = "cuda:0" if use_cuda else "cpu"
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if use_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        print(f"Device: {gpu_name} ({device}, dtype={dtype})")
        torch.cuda.reset_peak_memory_stats()
    else:
        print("Device: CPU (CUDA not available)")

    t_load0 = time.perf_counter()
    print(f"Loading {MODEL_ID}...")
    model = AutoModel.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        dtype=dtype,
    ).to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    gen_config = GenerationConfig.from_pretrained(MODEL_ID)
    gen_config.max_new_tokens = 2048
    load_s = time.perf_counter() - t_load0
    print(f"Model loaded in {load_s:.2f} s")

    t_inf0 = time.perf_counter()
    # Why add_special_tokens=False: TASK_PROMPT already includes leading </s><s>;
    # the default add_special_tokens=True appends a trailing </s> (EOS), breaking generation.
    inputs = processor(
        text=[TASK_PROMPT],
        images=[image],
        add_special_tokens=False,
        return_tensors="pt",
    )
    inputs = {
        k: v.to(device=device, dtype=dtype)
        if torch.is_floating_point(v)
        else v.to(device=device)
        for k, v in inputs.items()
    }

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            generation_config=gen_config,
        )

    raw_output = processor.decode(output_ids[0], skip_special_tokens=False)
    inf_s = time.perf_counter() - t_inf0

    print("\n--- Performance & VRAM ---")
    print(f"Inference time: {inf_s:.2f} s (1 page)")
    if use_cuda:
        peak_alloc = torch.cuda.max_memory_allocated() / (1024**3)
        peak_res = torch.cuda.max_memory_reserved() / (1024**3)
        print(f"Peak VRAM allocated: {peak_alloc:.2f} GB | reserved: {peak_res:.2f} GB")

    cleaned = _CONTROL_TAG_RE.sub("", raw_output).strip()
    print("\n--- Extracted Output (control tags stripped) ---")
    print(cleaned if cleaned else raw_output)

    # Prove we can cleanly release VRAM before Phase 2 embeddings / Ollama
    del inputs, output_ids, model, processor
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
        after_alloc = torch.cuda.memory_allocated() / (1024**3)
        after_res = torch.cuda.memory_reserved() / (1024**3)
        print(
            f"\nAfter unload -> VRAM allocated: {after_alloc:.3f} GB | reserved: {after_res:.3f} GB"
        )


if __name__ == "__main__":
    main()
