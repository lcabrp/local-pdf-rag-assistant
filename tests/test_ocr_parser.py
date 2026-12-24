"""Unit tests for Nemotron OCR post-processing and DocumentHandler OCR modes."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import pymupdf
from PIL import Image

from pdf_rag.document_handler import DocumentHandler, clean_extracted_text
from pdf_rag.ocr_parser import clean_nemotron_output, latex_tabular_to_markdown


class _FakeOCRParser:
    """Lightweight stub replacing NemotronOCRParser without touching GPU/weights."""

    def __init__(self, reply: str = "Scanned OCR page text with full details.") -> None:
        self.reply = reply
        self.calls: int = 0
        self.unloaded: bool = False

    def parse_pdf_page(self, _page) -> str:
        self.calls += 1
        return self.reply

    def unload(self) -> None:
        self.unloaded = True


def _build_mixed_three_page_pdf(pdf_path: Path) -> None:
    """Create a 3-page PDF: digital (>50 chars), image-only, and short divider (<50 chars, no image)."""
    doc = pymupdf.open()

    # Page 1: rich digital text (>50 chars, 0 images)
    page1 = doc.new_page(width=612, height=792)
    page1.insert_text(
        (50, 80),
        "Chapter 1: Digital PDF page with plenty of selectable text for PyMuPDF extraction.",
        fontsize=12,
    )

    # Page 2: pure raster image, 0 selectable text chars
    page2 = doc.new_page(width=612, height=792)
    img = Image.new("RGB", (200, 100), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    page2.insert_image(pymupdf.Rect(50, 50, 250, 150), stream=buf.getvalue())

    # Page 3: short chapter-divider page (<50 chars, 0 images) — must NOT trigger auto OCR
    page3 = doc.new_page(width=612, height=792)
    page3.insert_text((50, 80), "Chapter 5", fontsize=18)

    doc.save(pdf_path)
    doc.close()


class TestOCRParserAndDocumentHandler(unittest.TestCase):
    def test_latex_tabular_to_markdown_converts_nemotron_table(self) -> None:
        raw = (
            "Maintenance table:\n\n"
            "\\begin{tabular}{ccc}\n"
            "\\thead{Error Code} & \\thead{Component} & \\thead{Recommended Action}\\\\\n"
            "E-409 & Manifold B Relief Valve & Clear blockage and recalibrate\\\\\n"
            "E-512 & Primary Pressure Sensor & Replace sensor and zero gauge\\\\\n"
            "\\end{tabular}"
        )
        converted = latex_tabular_to_markdown(raw)
        expected_table = (
            "| Error Code | Component | Recommended Action |\n"
            "| --- | --- | --- |\n"
            "| E-409 | Manifold B Relief Valve | Clear blockage and recalibrate |\n"
            "| E-512 | Primary Pressure Sensor | Replace sensor and zero gauge |"
        )
        self.assertIn(expected_table, converted)

    def test_clean_nemotron_output_strips_control_and_bbox_tags(self) -> None:
        raw = (
            "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
            "<x_0.083><y_0.0703># Warehouse Hydraulic Guide<x_0.4482><y_0.0938><class_Title>\n\n"
            "<x_0.082><y_0.1266>Section 14.3<x_0.3838><y_0.1422><class_Section-header>\n\n"
            "<x_0.082><y_0.2000>\\begin{tabular}{cc}\n"
            "\\thead{Code} & \\thead{Action}\\\\\n"
            "E-409 & Inspect valve\\\\\n"
            "\\end{tabular}<x_0.500><y_0.300><class_Table></s>"
        )
        cleaned = clean_nemotron_output(raw)
        self.assertNotIn("<x_", cleaned)
        self.assertNotIn("<class_", cleaned)
        self.assertNotIn("<s>", cleaned)
        self.assertNotIn("<predict_bbox>", cleaned)
        self.assertIn("# Warehouse Hydraulic Guide", cleaned)
        self.assertIn("Section 14.3", cleaned)
        self.assertIn(
            "| Code | Action |\n| --- | --- |\n| E-409 | Inspect valve |", cleaned
        )

    def test_document_handler_ocr_modes_off_auto_full(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "mixed.pdf"
            _build_mixed_three_page_pdf(pdf_path)

            # 1. off: PyMuPDF only -> page 2 (image-only) skipped, 0 OCR calls
            fake_off = _FakeOCRParser()
            handler_off = DocumentHandler(tmpdir, ocr_mode="off", ocr_parser=fake_off)
            pages_off = handler_off.extract_pages_from_pdf(str(pdf_path))
            self.assertEqual(len(pages_off), 2)
            self.assertEqual([p["page"] for p in pages_off], [1, 3])
            self.assertEqual(fake_off.calls, 0)
            self.assertEqual(handler_off.last_ocr_pages, 0)

            # 2. auto: page 1 (digital) & page 3 (image-free divider) skip OCR; page 2 triggers OCR (1 call)
            fake_auto = _FakeOCRParser(reply="OCR recovered scanned page 2 content.")
            handler_auto = DocumentHandler(
                tmpdir, ocr_mode="auto", min_text_chars=50, ocr_parser=fake_auto
            )
            pages_auto = handler_auto.extract_pages_from_pdf(str(pdf_path))
            self.assertEqual(len(pages_auto), 3)
            self.assertIn("Chapter 1:", pages_auto[0]["text"])
            self.assertEqual(
                pages_auto[1]["text"], "OCR recovered scanned page 2 content."
            )
            self.assertEqual(pages_auto[2]["text"], "Chapter 5")
            self.assertEqual(fake_auto.calls, 1)
            self.assertEqual(handler_auto.last_ocr_pages, 1)

            # 3. full: all 3 pages parsed via OCR (3 calls) + unload verified
            fake_full = _FakeOCRParser(reply="Full Nemotron parsed page.")
            handler_full = DocumentHandler(
                tmpdir, ocr_mode="full", ocr_parser=fake_full
            )
            pages_full = handler_full.extract_pages_from_pdf(str(pdf_path))
            self.assertEqual(len(pages_full), 3)
            self.assertEqual(fake_full.calls, 3)
            self.assertEqual(handler_full.last_ocr_pages, 3)

            handler_full.release_ocr_resources()
            self.assertTrue(fake_full.unloaded)

    def test_clean_extracted_text_joins_linebreak_hyphens_only(self) -> None:
        """Joins split PDF words across line breaks while preserving codes and tables."""
        raw = (
            "Python sets check mem-\nbership and rem-\nedy duplicates.\r\n"
            "Fault code E-409 uses QT_fp16.\n"
            "a -\nb\n"
            "| Col1 | Col2 |\n| --- | --- |\n| E-409 | OK |"
        )
        cleaned = clean_extracted_text(raw)
        self.assertIn("membership", cleaned)
        self.assertIn("remedy", cleaned)
        self.assertIn("E-409", cleaned)
        self.assertIn("QT_fp16", cleaned)
        self.assertIn("a -\nb", cleaned)
        self.assertIn("| E-409 | OK |", cleaned)


if __name__ == "__main__":
    unittest.main()
