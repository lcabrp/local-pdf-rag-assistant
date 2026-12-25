"""Local-first LLM client (Ollama primary -> OpenAI cloud fallback).

Why this module exists:
-----------------------
`local-pdf-rag-assistant` is designed to run as much of the RAG pipeline as
possible on local hardware. While heavy coding/reasoning models require large
server GPUs, answering focused RAG questions from 3 pre-selected parent
passages (~1,200 tokens) fits comfortably inside a small local model.

Design decisions:
1. **Local-first, Cloud fallback:** Every query tries local Ollama first and only
   calls OpenAI (`gpt-6-luna`) if Ollama is unavailable, errors, returns
   malformed JSON, or spills layers onto the CPU.
2. **Native Ollama `/api/chat` instead of `/v1` shim:**
   - Supports `"think": false` so reasoning models (like Gemma 4) don't burn
     time/tokens on hidden chain-of-thought when a concise JSON reply is wanted.
   - Supports `"format": "json"` for grammar-constrained JSON output.
   - Pins a uniform `"num_ctx": 4096` so the KV cache stays small in VRAM and
     Ollama does not reload the model between calls.
3. **No-CPU-Spill Guard (`/api/ps`) with CPU-Only Support:**
   On an 8 GB GPU (e.g., RTX A4000 Laptop), PyTorch embeddings + Cross-Encoder
   use ~0.8 GB VRAM. A 4.9 GB model (`LFM2.5-8B-A1B`) fits in the remaining VRAM,
   whereas a 7.6 GB model (`gemma4:12b`) spills to system RAM/CPU and becomes
   painfully slow. When a CUDA GPU is present, checking `/api/ps` (`size_vram` vs
   `size`) detects accidental CPU spill and falls back to cloud; on CPU-only
   laptops (`detect_gpu_vram_gb() is None`), the guard automatically stands down
   so compact Liquid models (`lfm2.5-2.6b`, `LFM2.5-1.2B`) run locally with no API
   key (overridable via `OLLAMA_REQUIRE_GPU_ONLY`).
4. **Lazy OpenAI client initialization:**
   `OpenAI()` is only constructed if cloud fallback is actually needed, so
   local-only runs work even without `OPENAI_API_KEY` set.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from openai import OpenAI

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "auto"
DEFAULT_FALLBACK_OLLAMA_MODEL = "LiquidAI/lfm2.5-2.6b"
DEFAULT_OPENAI_MODEL = "gpt-6-luna"
DEFAULT_OLLAMA_NUM_CTX = 4096

# Ordered auto-selection preferences per GPU VRAM tier.
# 8 GB+ GPUs run the 8.3B-A1B MoE cleanly (~4.9 GB VRAM alongside ~0.81 GB PyTorch);
# 4-6 GB GPUs (RTX A1000 / A2000) stay 100% in VRAM with compact <=2.6B models.
HIGH_VRAM_MODEL_PREFERENCES: tuple[str, ...] = (
    "hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M",
    "LiquidAI/lfm2.5-2.6b",
    "hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
    "hf.co/LiquidAI/LFM3-1.7B-GGUF",
    "gemma4:e4b-it-qat",
)
COMPACT_VRAM_MODEL_PREFERENCES: tuple[str, ...] = (
    "LiquidAI/lfm2.5-2.6b",
    "hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
    "hf.co/LiquidAI/LFM3-1.7B-GGUF",
)
_PARAM_SIZE_RE = re.compile(r"(?:^|[-_/:])(\d+(?:\.\d+)?)b(?:\b|[-_/:])", re.IGNORECASE)


def detect_gpu_vram_gb() -> float | None:
    """Return total CUDA GPU VRAM in GiB, or None if unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return float(torch.cuda.get_device_properties(0).total_memory) / (1024**3)
    except Exception:  # noqa: BLE001
        return None


def is_compact_model(model_name: str) -> bool:
    """Return True when the model tag indicates <= 3.5B parameters (e.g., 1.2B, 2.6B)."""
    match = _PARAM_SIZE_RE.search(model_name or "")
    if not match:
        return False
    try:
        return float(match.group(1)) <= 3.5
    except ValueError:
        return False


def select_best_installed_model(
    installed_models: list[dict], vram_gb: float | None
) -> str | None:
    """Pick the strongest installed non-thinking Ollama model that fits local GPU VRAM."""
    named_entries = [
        (entry, str(entry.get("name") or entry.get("model") or "").strip())
        for entry in installed_models
    ]
    named_entries = [(entry, name) for entry, name in named_entries if name]
    if not named_entries:
        return None

    preferences = (
        HIGH_VRAM_MODEL_PREFERENCES
        if vram_gb is not None and vram_gb >= 7.5
        else COMPACT_VRAM_MODEL_PREFERENCES
    )

    for pref in preferences:
        pref_lower = pref.lower()
        allow_base_match = ":" not in pref_lower
        for _entry, raw_name in named_entries:
            name_lower = raw_name.lower()
            if name_lower == pref_lower or (
                allow_base_match and name_lower.split(":", 1)[0] == pref_lower
            ):
                return raw_name

    # Skip reasoning `-thinking` models in fallback selection because JSON RAG
    # extraction is degraded when `"think": false` suppresses chain-of-thought.
    non_thinking = [
        (entry, name) for entry, name in named_entries if "thinking" not in name.lower()
    ]
    pool = non_thinking or named_entries

    if vram_gb is not None:
        budget_bytes = max(vram_gb - 1.5, 1.0) * (1024**3)
        fitting = [
            (int(entry.get("size", 0) or 0), name)
            for entry, name in pool
            if 0 < int(entry.get("size", 0) or 0) <= budget_bytes
        ]
        if fitting:
            return max(fitting, key=lambda item: item[0])[1]

    sized = [
        (int(entry.get("size", 0) or 0) or float("inf"), name) for entry, name in pool
    ]
    return min(sized, key=lambda item: item[0])[1]


_ANSWER_KEY_RE = re.compile(r'"answer"\s*:\s*"')
_JSON_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class JsonAnswerStreamExtractor:
    """Incrementally extract readable `"answer"` text from a streamed JSON object.

    Why this exists:
    Ollama `format: "json"` enforces valid JSON syntax, so raw streamed chunks look
    like `{"answer": "Convert the list...", "quote": "...", "sources": ["[1]"]}`.
    Parsing the `"answer"` string incrementally lets the GUI stream tokens live to the
    user while keeping `"quote"`, `"sources"`, and `"confidence"` hidden until Python
    validates and resolves citations at the end.
    """

    def __init__(self) -> None:
        self._state = "searching"  # "searching" -> "in_string" -> "done"
        self._buf = ""
        self._in_escape = False
        self._unicode_buf: str | None = None

    def feed(self, chunk: str) -> str:
        if not chunk or self._state == "done":
            return ""

        if self._state == "searching":
            self._buf += chunk
            match = _ANSWER_KEY_RE.search(self._buf)
            if match is None:
                return ""
            chunk = self._buf[match.end() :]
            self._buf = ""
            self._state = "in_string"

        out: list[str] = []
        for ch in chunk:
            if self._unicode_buf is not None:
                self._unicode_buf += ch
                if len(self._unicode_buf) == 4:
                    try:
                        out.append(chr(int(self._unicode_buf, 16)))
                    except ValueError:
                        out.append("\\u" + self._unicode_buf)
                    self._unicode_buf = None
                continue

            if self._in_escape:
                self._in_escape = False
                if ch == "u":
                    self._unicode_buf = ""
                else:
                    out.append(_JSON_SIMPLE_ESCAPES.get(ch, ch))
                continue

            if ch == "\\":
                self._in_escape = True
                continue
            if ch == '"':
                self._state = "done"
                break
            out.append(ch)

        return "".join(out)


@dataclass(frozen=True)
class LLMResult:
    """Response payload paired with which backend actually answered."""

    content: str
    provider: str  # "ollama" or "openai"
    model: str
    fallback_reason: str | None = None


class LocalFirstLLMClient:
    """Tries local Ollama first (enforcing 100% GPU residency) and falls back to OpenAI."""

    def __init__(
        self,
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
        openai_model: str | None = None,
        ollama_num_ctx: int = DEFAULT_OLLAMA_NUM_CTX,
        require_gpu_only: bool | None = None,
        timeout_seconds: int = 120,
    ) -> None:
        raw_url = (
            ollama_base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        )
        self.ollama_base_url = raw_url.removesuffix("/v1").rstrip("/")
        self.ollama_model = (
            ollama_model or os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
        )
        self.openai_model = (
            openai_model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL
        )
        self.ollama_num_ctx = ollama_num_ctx
        if require_gpu_only is None:
            env_guard = os.getenv("OLLAMA_REQUIRE_GPU_ONLY", "").strip().lower()
            if env_guard in {"1", "true", "yes"}:
                require_gpu_only = True
            elif env_guard in {"0", "false", "no"}:
                require_gpu_only = False
        self.require_gpu_only: bool | None = require_gpu_only
        self.timeout_seconds = timeout_seconds
        self._openai_client: OpenAI | None = None
        self._resolved_ollama_model: str | None = None

    def _should_enforce_gpu_only(self) -> bool:
        """Enforce 99% VRAM guard on CUDA GPUs, while allowing CPU-only machines to run locally."""
        if self.require_gpu_only is not None:
            return bool(self.require_gpu_only)
        return detect_gpu_vram_gb() is not None

    def resolve_ollama_model(self) -> str:
        """Return explicit `OLLAMA_MODEL`, or auto-select best installed GPU-fitting model."""
        raw_model = (self.ollama_model or "").strip()
        if raw_model and raw_model.lower() != "auto":
            return raw_model
        if self._resolved_ollama_model is not None:
            return self._resolved_ollama_model

        vram_gb = detect_gpu_vram_gb()
        chosen: str | None = None
        try:
            tags_data = self._get_json("/api/tags")
            installed = tags_data.get("models", [])
            if isinstance(installed, list):
                chosen = select_best_installed_model(installed, vram_gb)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            chosen = None

        self._resolved_ollama_model = chosen or DEFAULT_FALLBACK_OLLAMA_MODEL
        vram_label = (
            f"{vram_gb:.1f} GB VRAM" if vram_gb is not None else "CPU/unknown VRAM"
        )
        print(
            f"🤖 Auto-selected Ollama model ({vram_label}): {self._resolved_ollama_model}"
        )
        return self._resolved_ollama_model

    def recommended_max_parents(self) -> int:
        """Keep compact <=3.5B models focused on top 3 passages; 8B+ models handle 6."""
        return 3 if is_compact_model(self.resolve_ollama_model()) else 6

    def _get_openai_client(self) -> OpenAI:
        """Lazily instantiate the OpenAI client only when cloud fallback is triggered."""
        if self._openai_client is None:
            self._openai_client = OpenAI()
        return self._openai_client

    def _post_json(self, path: str, payload: dict) -> dict:
        req = urllib.request.Request(
            f"{self.ollama_base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json_stream(self, path: str, payload: dict) -> Iterator[dict]:
        """Yield parsed NDJSON events from Ollama's streaming `/api/chat` endpoint."""
        req = urllib.request.Request(
            f"{self.ollama_base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line:
                    yield json.loads(line)

    def _get_json(self, path: str) -> dict:
        req = urllib.request.Request(f"{self.ollama_base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def check_ollama_vram_fit(self, model_name: str) -> tuple[bool, str]:
        """Inspect Ollama's `/api/ps` to verify the loaded model is 100% in GPU VRAM.

        Returns:
            `(fits_in_vram, human_detail)` — returns `(True, ...)` if `size_vram >= 99%`
            of `size` or if `/api/ps` cannot report sizes.
        """
        try:
            ps_data = self._get_json("/api/ps")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return True, "ps unavailable"

        for entry in ps_data.get("models", []):
            name = entry.get("name", "") or entry.get("model", "")
            if name == model_name or name.split(":")[0] == model_name.split(":")[0]:
                size = int(entry.get("size", 0) or 0)
                size_vram = int(entry.get("size_vram", 0) or 0)
                if size > 0:
                    ratio = size_vram / size
                    vram_gb = size_vram / (1024**3)
                    total_gb = size / (1024**3)
                    detail = f"{vram_gb:.2f}/{total_gb:.2f} GB in VRAM ({ratio:.0%})"
                    return ratio >= 0.99, detail
        return True, "model not listed in /api/ps"

    def _call_ollama(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        temperature: float = 0.0,
        num_predict: int = 2048,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        # Why `num_predict` defaults to 2048 (not 150-512) and `temperature=0.0`:
        # `num_predict` is an upper bound; non-thinking models stop at EOS right after
        # the closing `}` with zero extra latency. However, some HuggingFace GGUF
        # reasoning models (e.g. LFM2.5-8B-A1B) ignore `"think": false` and count
        # `message.thinking` tokens against `num_predict`—if the cap is too low, they
        # hit `done_reason: "length"` before emitting `message.content` (returning "").
        # Greedy decoding (`temperature=0.0`) prevents compact models from drifting
        # across identical runs when citing bracket labels.
        model_name = self.resolve_ollama_model()
        streaming = on_token is not None
        payload: dict = {
            "model": model_name,
            "stream": streaming,
            "think": False,
            "messages": messages,
            "options": {
                "num_ctx": self.ollama_num_ctx,
                "num_predict": num_predict,
                "temperature": temperature,
            },
        }
        if json_mode:
            payload["format"] = "json"

        if streaming:
            extractor = JsonAnswerStreamExtractor() if json_mode else None
            parts: list[str] = []
            for event in self._post_json_stream("/api/chat", payload):
                delta = event.get("message", {}).get("content", "")
                if delta:
                    parts.append(delta)
                    visible = extractor.feed(delta) if extractor is not None else delta
                    if visible:
                        on_token(visible)
            content = "".join(parts)
        else:
            data = self._post_json("/api/chat", payload)
            content = data.get("message", {}).get("content", "")

        if not content or not content.strip():
            raise RuntimeError("Ollama returned an empty response")

        if json_mode:
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise RuntimeError("Ollama JSON response was not an object")

        if self._should_enforce_gpu_only():
            fits_vram, detail = self.check_ollama_vram_fit(model_name)
            if not fits_vram:
                raise RuntimeError(f"CPU spill detected for {model_name}: {detail}")

        return content

    def _call_openai(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
    ) -> str:
        kwargs: dict = {
            "model": self.openai_model,
            "messages": messages,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = self._get_openai_client().chat.completions.create(**kwargs)
        return response.choices[0].message.content or ("{}" if json_mode else "")

    def chat(
        self,
        messages: list[dict[str, str]],
        json_mode: bool = False,
        prefer_local: bool = True,
        num_predict: int = 2048,
        on_token: Callable[[str], None] | None = None,
    ) -> LLMResult:
        """Send chat messages using local Ollama first, falling back to OpenAI on error or CPU spill."""
        fallback_reason: str | None = None

        if prefer_local:
            model_name = self.resolve_ollama_model()
            try:
                content = self._call_ollama(
                    messages,
                    json_mode=json_mode,
                    num_predict=num_predict,
                    on_token=on_token,
                )
                return LLMResult(
                    content=content,
                    provider="ollama",
                    model=model_name,
                )
            except (
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
                RuntimeError,
                OSError,
            ) as exc:
                fallback_reason = str(exc)
                print(
                    f"⚠ Local Ollama ({model_name}) unavailable or spilled to CPU "
                    f"({fallback_reason}); falling back to OpenAI ({self.openai_model})."
                )

        content = self._call_openai(messages, json_mode=json_mode)
        return LLMResult(
            content=content,
            provider="openai",
            model=self.openai_model,
            fallback_reason=fallback_reason,
        )

    def expand_query(self, query: str, max_variants: int = 2) -> list[str]:
        """Generate alternative search queries using synonyms and related technical concepts.

        Why Multi-Query Expansion helps RAG recall:
        -------------------------------------------
        Users often phrase questions differently from textbook chapter titles
        (e.g., asking "how to remove duplicates in a list" when the book documents
        deduplication under "Sets" and "unique elements"). Generating 2 short
        alternative queries bridges that vocabulary gap before FAISS + BM25 search.
        """
        prompt = (
            f"Write {max_variants} short search queries to find the answer to the question "
            "below in technical documentation or textbooks:\n"
            "1. A different wording of the same question.\n"
            "2. A keyword query naming the underlying technical concept, data structure, "
            "API, or textbook section name (do NOT merely repeat the question's main verb "
            "— e.g. 'boolean indexing' for filtering rows, 'set' for removing duplicates).\n\n"
            f"Question: {query}\n\n"
            'Reply with a single JSON object only: {"queries": ["query 1", "query 2"]}'
        )
        try:
            result = self.chat(
                messages=[{"role": "user", "content": prompt}],
                json_mode=True,
                num_predict=1024,
            )
            parsed = json.loads(result.content or "{}")
            raw_queries = parsed.get("queries", [])
            if not isinstance(raw_queries, list):
                return []

            variants: list[str] = []
            seen = {query.strip().lower()}
            for item in raw_queries:
                text = str(item).strip()
                if text and text.lower() not in seen:
                    seen.add(text.lower())
                    variants.append(text)
                    if len(variants) >= max_variants:
                        break
            return variants
        except Exception:  # noqa: BLE001 - expansion is best-effort; never block retrieval
            return []
