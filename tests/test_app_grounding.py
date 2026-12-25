"""Unit tests for quote-verified citation resolution in AIHelperApp."""

from __future__ import annotations

import json
import unittest

from pdf_rag.app import AIHelperApp
from pdf_rag.llm_client import LLMResult


class TestAppGrounding(unittest.TestCase):
    def setUp(self) -> None:
        self.app = object.__new__(AIHelperApp)
        self.parents = [
            {
                "source": "The Quick Python Book.pdf",
                "page": 86,
                "text": "When a sequence is made into a set, duplicates are removed.",
            },
            {
                "source": "Python Tricks.pdf",
                "page": 217,
                "text": "Creating a shallow copy means only the structure is copied.",
            },
            {
                "source": "Mastering.Python.2nd.Edition.pdf",
                "page": 132,
                "text": "Use a list comprehension to remove a set of primes from a list.",
            },
            {
                "source": "The Quick Python Book.pdf",
                "page": 49,
                "text": "A set in Python is an unordered collection of unique objects.",
            },
        ]

    def test_quote_verification_corrects_miscounted_bracket_label(self) -> None:
        """If a compact model pulls the quote from [4] or [1] but cites '[3]', quote matching fixes it."""
        citations = self.app._resolve_sources(
            ["[3]"],
            self.parents,
            quote="A set in Python is an unordered collection",
        )
        self.assertEqual(citations, ["The Quick Python Book.pdf, page 49"])

    def test_quote_verification_drops_unverified_stray_citations(self) -> None:
        """When the model cites '[1]' and '[3]' but the quote only exists in [1], keep only [1]."""
        citations = self.app._resolve_sources(
            ["[1]", "[3]"],
            self.parents,
            quote="When a sequence is made into a set, duplicates are removed.",
        )
        self.assertEqual(citations, ["The Quick Python Book.pdf, page 86"])

    def test_refusal_with_empty_sources_and_empty_quote_returns_empty(self) -> None:
        """Honest refusals with empty sources and empty quotes return no citations."""
        citations = self.app._resolve_sources([], self.parents, quote="")
        self.assertEqual(citations, [])

    def test_build_retrieval_query_contextualizes_followups_only(self) -> None:
        """Follow-ups prepend the prior question; standalone new questions stay untouched."""
        history = [
            ("How to remove duplicates from a list in Python?", "Convert it to a set.")
        ]
        self.assertEqual(
            self.app._build_retrieval_query("Does it preserve order?", history),
            "How to remove duplicates from a list in Python? Does it preserve order?",
        )
        self.assertEqual(
            self.app._build_retrieval_query(
                "How do Python decorators intercept function calls across modules?",
                history,
            ),
            "How do Python decorators intercept function calls across modules?",
        )

    def test_unchecked_strict_docs_falls_back_to_general_llm_on_zero_confidence(
        self,
    ) -> None:
        """Unchecking 'Documents only' answers from general LLM when PDFs lack the answer."""
        output: list[str] = []
        fallback_calls: list[str] = []

        class FakeLLM:
            def chat(self, messages, json_mode=True, on_token=None):
                return LLMResult(
                    content=json.dumps(
                        {
                            "answer": "The passages do not contain parquet info.",
                            "quote": "",
                            "sources": ["[1]"],
                            "confidence": 0.0,
                        }
                    ),
                    provider="ollama",
                    model="fake",
                )

        self.app.llm_client = FakeLLM()
        self.app.chat_history = []
        self.app._append_text = output.append  # type: ignore[method-assign]
        self.app._ui = lambda fn: fn()  # type: ignore[method-assign]
        self.app.fetch_openai_answer = fallback_calls.append  # type: ignore[method-assign]

        self.app.refine_with_openai(
            "How to read a parquet file in pandas?",
            self.parents[:1],
            strict_docs=False,
        )
        self.assertEqual(fallback_calls, ["How to read a parquet file in pandas?"])
        self.assertTrue(any("general LLM knowledge" in line for line in output))

    def test_strict_docs_zero_confidence_clears_stray_sources(self) -> None:
        """A 0% confidence refusal in Documents-only mode must print 'Sources: None cited'."""
        output: list[str] = []

        class FakeLLM:
            def chat(self, messages, json_mode=True, on_token=None):
                return LLMResult(
                    content=json.dumps(
                        {
                            "answer": "The passages do not contain parquet info.",
                            "quote": "",
                            "sources": ["[1]"],
                            "confidence": 0.0,
                        }
                    ),
                    provider="ollama",
                    model="fake",
                )

        self.app.llm_client = FakeLLM()
        self.app.chat_history = []
        self.app._append_text = output.append  # type: ignore[method-assign]
        self.app._ui = lambda fn: fn()  # type: ignore[method-assign]

        self.app.refine_with_openai(
            "How to read a parquet file in pandas?",
            self.parents[:1],
            strict_docs=True,
        )
        joined = "".join(output)
        self.assertIn("Sources: None cited", joined)
        self.assertNotIn("The Quick Python Book.pdf", joined)
        self.assertEqual(self.app.chat_history, [])

    def test_strict_docs_flags_unverified_memorized_answer_at_zero_confidence(
        self,
    ) -> None:
        """If streaming leaks an unverified memorized reply with 0% confidence, flag it."""
        output: list[str] = []

        class FakeStreamingLLM:
            def chat(self, messages, json_mode=True, on_token=None):
                if on_token is not None:
                    on_token("df[df['col'] == value]")
                return LLMResult(
                    content=json.dumps(
                        {
                            "answer": "df[df['col'] == value]",
                            "quote": "",
                            "sources": [],
                            "confidence": 0.0,
                        }
                    ),
                    provider="ollama",
                    model="fake",
                )

        self.app.llm_client = FakeStreamingLLM()
        self.app.chat_history = []
        self.app._append_text = output.append  # type: ignore[method-assign]
        self.app._ui = lambda fn: fn()  # type: ignore[method-assign]

        self.app.refine_with_openai(
            "How to filter a dataframe column by a value in Pandas?",
            self.parents[:1],
            strict_docs=True,
        )
        joined = "".join(output)
        self.assertIn("Grounding check:", joined)
        self.assertIn("Sources: None cited", joined)
        self.assertEqual(self.app.chat_history, [])

    def test_repeat_question_answer_cache_hits_and_skips_llm(self) -> None:
        """Identical repeat queries replay the verified in-memory answer without re-running retrieval or Ollama."""
        output: list[str] = []

        class CountingLLM:
            def __init__(self) -> None:
                self.calls = 0

            def resolve_ollama_model(self) -> str:
                return "fake-8b"

            def recommended_max_parents(self) -> int:
                return 6

            def chat(self, messages, json_mode=True, on_token=None):
                self.calls += 1
                return LLMResult(
                    content=json.dumps(
                        {
                            "answer": "Convert the list to a set.",
                            "quote": "When a sequence is made into a set",
                            "sources": ["[1]"],
                            "confidence": 0.95,
                        }
                    ),
                    provider="ollama",
                    model="fake-8b",
                )

        class FakeDB:
            def __init__(self, parents) -> None:
                self.parents = parents
                self.calls = 0

            def retrieve_for_query(self, *args, **kwargs):
                self.calls += 1
                return ["child"], self.parents

        self.app.llm_client = CountingLLM()
        self.app.db_builder = FakeDB(self.parents[:1])
        self.app.chat_history = []
        self.app._answer_cache = {}
        self.app._index_revision = 1
        self.app._append_text = output.append  # type: ignore[method-assign]
        self.app._ui = lambda fn: fn()  # type: ignore[method-assign]
        self.app._set_busy = lambda busy: None  # type: ignore[method-assign]

        self.app._run_ask_question("remove duplicates", False, True, False, [])
        self.app._run_ask_question("  Remove   Duplicates ", False, True, False, [])

        self.assertEqual(self.app.llm_client.calls, 1)
        self.assertEqual(self.app.db_builder.calls, 1)
        joined = "".join(output)
        self.assertIn("Answer (cached):", joined)
        self.assertEqual(len(self.app.chat_history), 2)


if __name__ == "__main__":
    unittest.main()
