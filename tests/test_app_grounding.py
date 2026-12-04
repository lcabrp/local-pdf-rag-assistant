"""Unit tests for quote-verified citation resolution in AIHelperApp."""

from __future__ import annotations

import unittest

from pdf_rag.app import AIHelperApp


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


if __name__ == "__main__":
    unittest.main()
