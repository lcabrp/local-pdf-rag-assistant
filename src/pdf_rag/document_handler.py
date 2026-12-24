"""PDF discovery and hybrid page-text extraction (PyMuPDF + Nemotron-3.5-Parse OCR).

Why hybrid extraction (`off` / `auto` / `full`):
------------------------------------------------
- `PyMuPDF` (`page.get_text()`) extracts clean digital PDFs in <1 ms per page,
  but returns empty strings for scanned pages, screenshots, or embedded images.
- `nvidia/Nemotron-3.5-Parse` accurately OCRs scanned pages and preserves
  complex tables (~1.44 GB peak VRAM on GPU), at ~3-6 seconds per page.

Using `ocr_mode="auto"` by default gives you instant ingestion across large
digital textbook folders while automatically falling back to Nemotron OCR only on
pages that have fewer than `min_text_chars` (default 50) extracted characters
**and** contain at least one embedded image (skipping blank and chapter-divider pages).
"""

from __future__ import annotations

import os
import re

import pymupdf  # PyMuPDF for PDF text extraction

from pdf_rag.ocr_parser import NemotronOCRParser

VALID_OCR_MODES = frozenset({"off", "auto", "full"})

# Match word fragments split across PDF line breaks (e.g. "mem-\nbership").
# Intentionally requires letters before `-\n` and a lowercase continuation after so
# compound technical codes ("E-409"), expressions ("a -\nb"), and Markdown tables
# are left completely intact.
_LINEBREAK_HYPHEN_RE = re.compile(r"([A-Za-z]+)-\r?\n([a-z]+)")


def clean_extracted_text(text: str) -> str:
    """Repair PDF line-break hyphenation without altering identifiers or layout.

    Why we do this after extraction:
    PDF text streams preserve column-wrap hyphens (e.g., "mem-\\nbership" or
    "rem-\\nedy"). Leaving them split breaks both BM25 exact-token matching and
    embedding subword tokenization. Joining only letter-hyphen-newline-lowercase
    sequences recovers the true word while keeping error codes, code blocks, and
    Markdown tables untouched.
    """
    if not text:
        return ""
    return _LINEBREAK_HYPHEN_RE.sub(r"\1\2", text).strip()


class DocumentHandler:
    def __init__(
        self,
        base_dir: str,
        ocr_mode: str = "auto",
        min_text_chars: int = 50,
        ocr_dpi: int = 150,
        ocr_parser=None,
    ) -> None:
        """Initialize with base directory and OCR strategy.

        Args:
            base_dir: Root folder scanned recursively for `.pdf` files.
            ocr_mode:
                - `"auto"` (default): PyMuPDF first; invoke Nemotron OCR only on
                  pages with `< min_text_chars` characters (scanned/image pages).
                - `"full"`: Render every page and parse via Nemotron OCR (best for
                  small table-heavy or complex layout PDFs).
                - `"off"`: PyMuPDF text extraction only (never loads OCR model).
            min_text_chars: Character threshold below which `"auto"` treats a page
                as scanned/image-only and triggers OCR (default: 50).
            ocr_dpi: DPI used when rasterizing PDF pages for Nemotron (default: 150).
            ocr_parser: Optional pre-built parser instance (useful for testing).
        """
        if ocr_mode not in VALID_OCR_MODES:
            raise ValueError(
                f"Invalid ocr_mode {ocr_mode!r}; expected one of {sorted(VALID_OCR_MODES)}"
            )
        self.base_dir = base_dir
        self.ocr_mode = ocr_mode
        self.min_text_chars = min_text_chars
        self.ocr_dpi = ocr_dpi
        self._ocr_parser = ocr_parser
        self.last_ocr_pages: int = 0

    def _get_ocr_parser(self) -> NemotronOCRParser:
        """Lazily create `NemotronOCRParser` only when a page actually needs OCR."""
        if self._ocr_parser is None:
            self._ocr_parser = NemotronOCRParser(dpi=self.ocr_dpi)
        return self._ocr_parser

    def release_ocr_resources(self) -> None:
        """Unload Nemotron OCR weights from VRAM once PDF ingestion completes.

        Why this matters:
        Keeping Nemotron (~1.44 GB) in VRAM would squeeze Ollama or embeddings on
        4 GB (A1000) and 6 GB (A2000) laptop GPUs. Unloading right after Phase 1
        returns VRAM back to ~0.009 GB before `build_embeddings()` runs.
        """
        if self._ocr_parser is not None:
            self._ocr_parser.unload()

    def get_all_pdf_paths(self) -> list[str]:
        """Recursively find all PDF files in the base directory."""
        pdf_paths: list[str] = []
        for root, _dirs, files in os.walk(self.base_dir):
            for file in files:
                if file.lower().endswith(".pdf"):
                    pdf_paths.append(os.path.join(root, file))
        return pdf_paths

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract concatenated text from a single PDF using PyMuPDF."""
        try:
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"File not found: {pdf_path}")
            if not pdf_path.lower().endswith(".pdf"):
                raise ValueError(f"Invalid file type: {pdf_path} is not a PDF")
            with pymupdf.open(pdf_path) as doc:
                return clean_extracted_text(" ".join(page.get_text() for page in doc))
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as e:
            print(f"Error reading {pdf_path}: {e}")
            return ""

    def extract_pages_from_pdf(self, pdf_path: str) -> list[dict]:
        """Extract text per page with 1-based page numbers and source filename.

        Applies `self.ocr_mode` (`"off"`, `"auto"`, or `"full"`) per page and
        increments `self.last_ocr_pages` whenever Nemotron OCR supplies the text.
        """
        pages: list[dict] = []
        ocr_used_in_file = 0
        try:
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"File not found: {pdf_path}")
            if not pdf_path.lower().endswith(".pdf"):
                raise ValueError(f"Invalid file type: {pdf_path} is not a PDF")
            source_name = os.path.basename(pdf_path)
            with pymupdf.open(pdf_path) as doc:
                for page_num, page in enumerate(doc, start=1):
                    pymupdf_text = (page.get_text() or "").strip()
                    text = pymupdf_text

                    if self.ocr_mode == "full":
                        ocr_text = self._get_ocr_parser().parse_pdf_page(page).strip()
                        if ocr_text:
                            text = ocr_text
                            ocr_used_in_file += 1
                    elif (
                        self.ocr_mode == "auto"
                        and len(pymupdf_text) < self.min_text_chars
                        and bool(page.get_images())
                    ):
                        # Only run Nemotron OCR when the page has sparse selectable text
                        # AND actually contains an embedded image. Blank pages and short
                        # text-only chapter-divider pages (e.g., "Chapter 5") have 0 images,
                        # so skipping them avoids wasting ~2-6 s/page of GPU inference.
                        ocr_text = self._get_ocr_parser().parse_pdf_page(page).strip()
                        if len(ocr_text) > len(pymupdf_text):
                            text = ocr_text
                            ocr_used_in_file += 1

                    cleaned_text = clean_extracted_text(text)
                    if cleaned_text:
                        pages.append(
                            {
                                "source": source_name,
                                "file_path": pdf_path,
                                "page": page_num,
                                "text": cleaned_text,
                            }
                        )
        except (FileNotFoundError, ValueError, RuntimeError, OSError) as e:
            print(f"Error reading {pdf_path}: {e}")
        self.last_ocr_pages += ocr_used_in_file
        return pages
