"""Unit tests for LocalFirstLLMClient (Ollama primary + no-CPU-spill guard + OpenAI fallback)."""

from __future__ import annotations

import json
import unittest
import urllib.error
from unittest.mock import patch

from pdf_rag.llm_client import (
    JsonAnswerStreamExtractor,
    LocalFirstLLMClient,
    is_compact_model,
    select_best_installed_model,
)


class TestLocalFirstLLMClient(unittest.TestCase):
    def test_uses_local_ollama_when_100_percent_in_vram(self) -> None:
        client = LocalFirstLLMClient(ollama_model="gemma4:e4b-it-qat")
        expected_json = json.dumps(
            {"answer": "Relief valve blockage.", "sources": ["[1]"], "confidence": 0.92}
        )

        with (
            patch.object(
                client,
                "_post_json",
                return_value={"message": {"content": expected_json}},
            ),
            patch.object(
                client,
                "_get_json",
                return_value={
                    "models": [
                        {
                            "name": "gemma4:e4b-it-qat",
                            "size": 6_100_000_000,
                            "size_vram": 6_100_000_000,
                        }
                    ]
                },
            ),
            patch.object(client, "_call_openai") as mock_openai,
        ):
            result = client.chat([{"role": "user", "content": "hi"}], json_mode=True)

        self.assertEqual(result.provider, "ollama")
        self.assertEqual(result.model, "gemma4:e4b-it-qat")
        self.assertIsNone(result.fallback_reason)
        mock_openai.assert_not_called()

    def test_falls_back_to_openai_when_ollama_spills_to_cpu(self) -> None:
        client = LocalFirstLLMClient(
            ollama_model="gemma4:12b",
            openai_model="gpt-6-luna",
            require_gpu_only=True,
        )
        valid_json = json.dumps({"answer": "ok", "sources": [], "confidence": 0.5})

        with (
            patch.object(
                client,
                "_post_json",
                return_value={"message": {"content": valid_json}},
            ),
            patch.object(
                client,
                "_get_json",
                return_value={
                    "models": [
                        {
                            "name": "gemma4:12b",
                            "size": 8_000_000_000,
                            "size_vram": 5_600_000_000,
                        }
                    ]
                },
            ),
            patch.object(
                client,
                "_call_openai",
                return_value=valid_json,
            ) as mock_openai,
        ):
            result = client.chat([{"role": "user", "content": "hi"}], json_mode=True)

        self.assertEqual(result.provider, "openai")
        self.assertEqual(result.model, "gpt-6-luna")
        self.assertIn("CPU spill detected", result.fallback_reason or "")
        mock_openai.assert_called_once()

    def test_falls_back_to_openai_when_ollama_unreachable(self) -> None:
        client = LocalFirstLLMClient(openai_model="gpt-6-luna")
        valid_json = json.dumps(
            {"answer": "cloud", "sources": ["[1]"], "confidence": 0.9}
        )

        with (
            patch.object(
                client,
                "_post_json",
                side_effect=urllib.error.URLError("connection refused"),
            ),
            patch.object(
                client,
                "_call_openai",
                return_value=valid_json,
            ) as mock_openai,
        ):
            result = client.chat([{"role": "user", "content": "hi"}], json_mode=True)

        self.assertEqual(result.provider, "openai")
        self.assertEqual(result.model, "gpt-6-luna")
        self.assertIsNotNone(result.fallback_reason)
        mock_openai.assert_called_once()

    def test_expand_query_returns_deduplicated_variants(self) -> None:
        client = LocalFirstLLMClient()
        payload = json.dumps(
            {
                "queries": [
                    "How to remove duplicates in a list in Python?",
                    "Python remove duplicate items using set",
                    "Python unique elements from sequence",
                    "extra ignored variant",
                ]
            }
        )
        with (
            patch.object(
                client,
                "_post_json",
                return_value={"message": {"content": payload}},
            ),
            patch.object(
                client,
                "check_ollama_vram_fit",
                return_value=(True, "100%"),
            ),
        ):
            variants = client.expand_query(
                "How to remove duplicates in a list in Python?", max_variants=2
            )

        self.assertEqual(
            variants,
            [
                "Python remove duplicate items using set",
                "Python unique elements from sequence",
            ],
        )

    def test_select_best_installed_model_by_gpu_vram_tier(self) -> None:
        """Auto-selection picks 8B MoE on 8 GB GPUs and compact 2.6B on 4 GB A1000 GPUs."""
        installed = [
            {"name": "LiquidAI/lfm2.5-2.6b:latest", "size": 1_800_000_000},
            {
                "name": "hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M",
                "size": 5_200_000_000,
            },
            {"name": "hf.co/LiquidAI/LFM3-1.7B-GGUF", "size": 1_200_000_000},
        ]

        # 8 GB RTX A4000 / 2000 selects the 8B-A1B MoE
        self.assertEqual(
            select_best_installed_model(installed, vram_gb=8.0),
            "hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M",
        )
        # 4 GB RTX A1000 skips 8B and picks 2.6B
        self.assertEqual(
            select_best_installed_model(installed, vram_gb=4.0),
            "LiquidAI/lfm2.5-2.6b:latest",
        )

    def test_is_compact_model_and_recommended_max_parents(self) -> None:
        """Compact <=3.5B models get max_parents=3; 8B+ models get max_parents=4."""
        self.assertTrue(is_compact_model("LiquidAI/lfm2.5-2.6b:latest"))
        self.assertTrue(is_compact_model("hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF"))
        self.assertFalse(is_compact_model("hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M"))

        client_compact = LocalFirstLLMClient(ollama_model="LiquidAI/lfm2.5-2.6b")
        client_8b = LocalFirstLLMClient(
            ollama_model="hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q4_K_M"
        )
        self.assertEqual(client_compact.recommended_max_parents(), 3)
        self.assertEqual(client_8b.recommended_max_parents(), 4)

    def test_allows_cpu_execution_on_cpu_only_machine(self) -> None:
        """CPU-only laptops (no CUDA GPU) run local compact Liquid models without cloud fallback."""
        client = LocalFirstLLMClient(ollama_model="LiquidAI/lfm2.5-2.6b")
        valid_json = json.dumps(
            {"answer": "Use set(items).", "sources": ["[1]"], "confidence": 0.9}
        )

        with (
            patch("pdf_rag.llm_client.detect_gpu_vram_gb", return_value=None),
            patch.object(
                client,
                "_post_json",
                return_value={"message": {"content": valid_json}},
            ),
            patch.object(
                client,
                "_get_json",
                return_value={
                    "models": [
                        {
                            "name": "LiquidAI/lfm2.5-2.6b",
                            "size": 1_700_000_000,
                            "size_vram": 0,
                        }
                    ]
                },
            ),
            patch.object(client, "_call_openai") as mock_openai,
        ):
            result = client.chat([{"role": "user", "content": "hi"}], json_mode=True)

        self.assertEqual(result.provider, "ollama")
        self.assertIsNone(result.fallback_reason)
        mock_openai.assert_not_called()

    def test_json_answer_stream_extractor_handles_chunked_escapes(self) -> None:
        """Extracts only unescaped `"answer"` text across arbitrary chunk splits."""
        extractor = JsonAnswerStreamExtractor()
        chunks = [
            '{"ans',
            'wer": "Use ',
            "set(x)\\nNext",
            ': \\"caf\\u00',
            'e9\\"", "quote": "hidden", ',
            '"sources": ["[1]"], "confidence": 0.9}',
        ]
        emitted = "".join(extractor.feed(c) for c in chunks)
        self.assertEqual(emitted, 'Use set(x)\nNext: "café"')

    def test_chat_streams_answer_tokens_and_validates_json(self) -> None:
        """Streaming mode delivers readable answer deltas and still validates final JSON."""
        client = LocalFirstLLMClient(
            ollama_model="LiquidAI/lfm2.5-2.6b", require_gpu_only=False
        )
        events = [
            {"message": {"content": '{"answer": "Use '}},
            {"message": {"content": 'set(items).", "quote": "duplicates '}},
            {
                "message": {
                    "content": 'removed", "sources": ["[1]"], "confidence": 0.9}'
                }
            },
        ]
        streamed: list[str] = []

        with patch.object(client, "_post_json_stream", return_value=iter(events)):
            result = client.chat(
                [{"role": "user", "content": "hi"}],
                json_mode=True,
                on_token=streamed.append,
            )

        self.assertEqual(result.provider, "ollama")
        self.assertEqual("".join(streamed), "Use set(items).")
        self.assertEqual(json.loads(result.content)["sources"], ["[1]"])


if __name__ == "__main__":
    unittest.main()
