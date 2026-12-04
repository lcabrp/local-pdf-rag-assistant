"""Local GPU OCR & layout-aware PDF page parser backed by NVIDIA Nemotron-3.5-Parse.

Why this module exists:
-----------------------
`PyMuPDF` (`page.get_text()`) extracts clean digital PDFs in <1 ms/page, but:
1. Scanned PDFs, embedded images, and diagrams yield 0 characters.
2. Complex bordered tables or multi-column layouts can get flattened.

`nvidia/Nemotron-3.5-Parse` (631M parameters: C-RADIOv4-SO400M vision encoder +
mBART decoder) converts a rendered PDF page image directly into structured
Markdown + LaTeX tables using ~1.44 GB peak VRAM (fitting even 4 GB mobile GPUs).

Memory Lifecycle ("Load -> Parse -> Unload"):
---------------------------------------------
Unlike embeddings and the Cross-Encoder—which stay loaded for interactive queries—
OCR runs *only* during Phase 1 (ingestion of new/changed PDFs). `NemotronOCRParser`
loads lazily on the first page that needs OCR and exposes `.unload()` to delete
model weights and flush CUDA cache (~1.44 GB -> ~0.009 GB VRAM) *before* Phase 1
embeddings or Phase 2 Ollama Q&A run.
"""

from __future__ import annotations

import gc
import re
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from PIL import Image

DEFAULT_OCR_MODEL = "nvidia/Nemotron-3.5-Parse"
TASK_PROMPT = (
    "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
)

# Nemotron-3.5-Parse emits spatial bounding boxes (<x_0.083><y_0.0703>), structural
# class tags (<class_Title>, <class_Section-header>, <class_Table>), and prompt/EOS
# tokens around extracted text. Stripping them produces clean prose + tables.
_CONTROL_TAG_RE = re.compile(
    r"<(?:x|y)_[\d.]+>|</?(?:s|predict_\w+|output_\w+|class_[^>]+)>"
)
_TABULAR_RE = re.compile(
    r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}",
    re.DOTALL,
)
_LATEX_RULE_RE = re.compile(
    r"\\(?:hline|toprule|midrule|bottomrule)\b|\\cline\{[^}]*\}"
)
_MULTI_SPAN_RE = re.compile(
    r"\\multi(?:column|row)\{[^}]*\}\{[^}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
)
_INLINE_CMD_RE = re.compile(
    r"\\(?:thead|textbf|textit|emph|texttt|underline)\{((?:[^{}]|\{[^{}]*\})*)\}"
)


def _strip_latex_cell_markup(cell: str) -> str:
    """Clean LaTeX formatting macros inside a single table cell."""
    text = _LATEX_RULE_RE.sub("", cell)
    # Apply iteratively in case commands are nested (e.g., \thead{\textbf{Name}})
    for _ in range(3):
        updated = _MULTI_SPAN_RE.sub(r"\1", text)
        updated = _INLINE_CMD_RE.sub(r"\1", updated)
        if updated == text:
            break
        text = updated
    for escaped, plain in (
        (r"\%", "%"),
        (r"\&", "&"),
        (r"\_", "_"),
        (r"\$", "$"),
        (r"\#", "#"),
    ):
        text = text.replace(escaped, plain)
    # Escape literal pipes so they cannot break Markdown table column alignment
    text = text.replace("|", r"\|")
    return " ".join(text.split())


def latex_tabular_to_markdown(text: str) -> str:
    """Convert LaTeX `\\begin{tabular}...\\end{tabular}` blocks to Markdown tables.

    Why we convert LaTeX tables to Markdown:
    ----------------------------------------
    Nemotron-3.5-Parse outputs tables as LaTeX `tabular` environments (`\\thead{...}`,
    `&` separators, `\\\\` row endings). Converting them to GitHub-Flavored Markdown
    pipe tables (`| Col1 | Col2 |`) keeps chunk tokenization clean for BM25 keyword
    search and makes rows/columns immediately readable for small local LLMs.
    """

    def _replace_tabular(match: re.Match[str]) -> str:
        body = match.group(1)
        raw_rows = re.split(r"\\\\", body)
        parsed_rows: list[list[str]] = []
        for raw_row in raw_rows:
            cleaned_row = _LATEX_RULE_RE.sub("", raw_row).strip()
            if not cleaned_row:
                continue
            # Split on unescaped '&' column delimiters
            raw_cells = re.split(r"(?<!\\)&", cleaned_row)
            cells = [_strip_latex_cell_markup(cell) for cell in raw_cells]
            if any(cells):
                parsed_rows.append(cells)

        if not parsed_rows:
            return ""

        num_cols = max(len(row) for row in parsed_rows)
        normalized = [row + [""] * (num_cols - len(row)) for row in parsed_rows]

        header = "| " + " | ".join(normalized[0]) + " |"
        separator = "| " + " | ".join(["---"] * num_cols) + " |"
        body_lines = ["| " + " | ".join(row) + " |" for row in normalized[1:]]
        return "\n".join([header, separator, *body_lines])

    return _TABULAR_RE.sub(_replace_tabular, text)


def clean_nemotron_output(raw_text: str) -> str:
    """Strip Nemotron control/bbox tokens and normalize tables into clean Markdown."""
    if not raw_text:
        return ""
    stripped = _CONTROL_TAG_RE.sub("", raw_text)
    with_tables = latex_tabular_to_markdown(stripped)
    collapsed = re.sub(r"\n{3,}", "\n\n", with_tables)
    return collapsed.strip()


class NemotronOCRParser:
    """Lazy-loaded GPU OCR & layout parser wrapping `nvidia/Nemotron-3.5-Parse`."""

    def __init__(
        self,
        model_id: str = DEFAULT_OCR_MODEL,
        dpi: int = 150,
        max_new_tokens: int = 2048,
    ) -> None:
        self.model_id = model_id
        self.dpi = dpi
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None
        self._gen_config = None
        self._device: str | None = None
        self._dtype = None
        self._load_failed: bool = False

    def _ensure_loaded(self) -> bool:
        """Lazily load model & processor on first OCR page; return False if unavailable."""
        if self._model is not None and self._processor is not None:
            return True
        if self._load_failed:
            return False

        try:
            import torch
            from transformers import AutoModel, AutoProcessor, GenerationConfig

            if torch.cuda.is_available():
                self._device = "cuda:0"
                self._dtype = torch.bfloat16
                print(
                    f"👁️ Loading OCR model ({self.model_id}) on "
                    f"{torch.cuda.get_device_name(0)} (bfloat16)..."
                )
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = "mps"
                self._dtype = torch.float16
                print(
                    f"👁️ Loading OCR model ({self.model_id}) on Apple MPS (float16)..."
                )
            else:
                self._device = "cpu"
                self._dtype = torch.float32
                print(f"👁️ Loading OCR model ({self.model_id}) on CPU (float32)...")

            self._model = AutoModel.from_pretrained(
                self.model_id,
                trust_remote_code=True,
                dtype=self._dtype,
            ).to(self._device)
            self._model.eval()
            self._processor = AutoProcessor.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            self._gen_config = GenerationConfig.from_pretrained(self.model_id)
            self._gen_config.max_new_tokens = self.max_new_tokens
            return True
        except Exception as exc:  # noqa: BLE001
            print(
                f"⚠ Could not load Nemotron OCR model ({exc}); "
                "continuing with PyMuPDF text only."
            )
            self._load_failed = True
            return False

    def parse_image(self, image: Image.Image) -> str:
        """Run Nemotron-3.5-Parse on an RGB PIL Image and return cleaned Markdown."""
        if not self._ensure_loaded():
            return ""

        import torch

        # Why add_special_tokens=False:
        # TASK_PROMPT already begins with `</s><s>`. Leaving the default
        # `add_special_tokens=True` appends a trailing `</s>` (EOS token ID 2),
        # causing `model.generate()` to emit repeated `<s>` tokens instead of OCR text.
        inputs = self._processor(
            text=[TASK_PROMPT],
            images=[image],
            add_special_tokens=False,
            return_tensors="pt",
        )
        inputs = {
            k: v.to(device=self._device, dtype=self._dtype)
            if torch.is_floating_point(v)
            else v.to(device=self._device)
            for k, v in inputs.items()
        }

        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                generation_config=self._gen_config,
            )

        raw_output = self._processor.decode(output_ids[0], skip_special_tokens=False)
        return clean_nemotron_output(raw_output)

    def parse_pdf_page(self, page) -> str:
        """Render a `pymupdf.Page` to RGB at `self.dpi` and parse it with Nemotron."""
        from PIL import Image

        pix = page.get_pixmap(dpi=self.dpi, alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return self.parse_image(image)

    def unload(self) -> None:
        """Release model weights and flush CUDA cache before Phase 2 / embeddings."""
        had_model = self._model is not None or self._processor is not None
        self._model = None
        self._processor = None
        self._gen_config = None
        if not had_model:
            return

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        self.unload()
