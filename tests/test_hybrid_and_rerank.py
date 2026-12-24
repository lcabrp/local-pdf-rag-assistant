"""Unit tests for Okapi BM25 lexical search, Reciprocal Rank Fusion, and Cross-Encoder reranking."""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np

from pdf_rag.database_builder import DatabaseBuilder
from pdf_rag.hybrid_search import BM25Index, reciprocal_rank_fusion, tokenize_for_bm25


class TestHybridSearchAndReranking(unittest.TestCase):
    def test_tokenize_for_bm25_preserves_technical_identifiers(self) -> None:
        """Compound identifiers (error codes, clauses, quantizers) should emit both full and split tokens."""
        tokens = tokenize_for_bm25(
            "The error code ERR-409 occurs in section 14.3 with QT_fp16."
        )
        self.assertIn("err-409", tokens)
        self.assertIn("409", tokens)
        self.assertIn("14.3", tokens)
        self.assertIn("qt_fp16", tokens)
        self.assertIn("fp16", tokens)
        # Common stopwords like "the", "in", "with" must be filtered out
        self.assertNotIn("the", tokens)
        self.assertNotIn("in", tokens)
        self.assertNotIn("with", tokens)

    def test_bm25_finds_exact_identifier_among_similar_passages(self) -> None:
        """BM25 should rank the chunk containing an exact rare identifier (#1) above generic topical matches."""
        corpus = [
            "The hydraulic pump system may experience pressure fluctuations during cold startup.",
            "General maintenance of the hydraulic valve and pressure sensor requires calibration.",
            "Fault code E-409 indicates a critical relief valve blockage on manifold B.",
            "Troubleshooting system error codes and diagnostic warnings in the control panel.",
        ]
        bm25 = BM25Index()
        bm25.build(corpus)

        top_hits = bm25.search("What does fault code E-409 mean?", k=2)
        self.assertGreaterEqual(len(top_hits), 1)
        # Chunk index 2 contains the exact identifier "E-409"
        self.assertEqual(top_hits[0], 2)

    def test_bm25_matches_inflected_forms_via_light_stemming(self) -> None:
        """Querying 'remove duplicates' should match a passage phrased as 'duplicates are removed'."""
        corpus = [
            "Lists in Python are ordered, mutable sequences of items.",
            "When a sequence is made into a set, duplicate items are removed automatically.",
            "Dictionaries store key-value pairs for fast lookup.",
        ]
        bm25 = BM25Index()
        bm25.build(corpus)

        top_hits = bm25.search("how to remove duplicates from a list", k=2)
        self.assertGreaterEqual(len(top_hits), 1)
        self.assertEqual(top_hits[0], 1)

    def test_reciprocal_rank_fusion_promotes_consensus_hits(self) -> None:
        """A chunk ranked near the top of BOTH FAISS and BM25 should beat a single-retriever hit."""
        # Chunk 42 is #2 in both FAISS and BM25; Chunk 10 is #1 in FAISS only; Chunk 99 is #1 in BM25 only.
        faiss_ranked = [10, 42, 7, 8]
        bm25_ranked = [99, 42, 12, 15]

        fused = reciprocal_rank_fusion([faiss_ranked, bm25_ranked], rrf_k=60, top_n=5)
        # Score(42) = 1/62 + 1/62 = 2/62 = 0.03225
        # Score(10) = 1/61 = 0.01639
        # Score(99) = 1/61 = 0.01639
        self.assertEqual(fused[0], 42)
        self.assertEqual(
            len(fused), len(set(fused)), "Fused list must not contain duplicates"
        )

    def test_multi_query_round_robin_prevents_concept_query_outvoting(self) -> None:
        """Concept query's top hit must reach the Cross-Encoder even if original + paraphrase agree."""
        db = object.__new__(DatabaseBuilder)
        db.parent_store = {
            1: {"source": "book.pdf", "page": 1, "text": "generic list 1"},
            2: {"source": "book.pdf", "page": 2, "text": "generic list 2"},
            3: {"source": "book.pdf", "page": 3, "text": "generic list 3"},
            4: {"source": "book.pdf", "page": 4, "text": "generic list 4"},
            5: {"source": "book.pdf", "page": 5, "text": "generic list 5"},
            99: {
                "source": "book.pdf",
                "page": 86,
                "text": "use set() to remove duplicates",
            },
        }
        # Child chunk i maps directly to parent_id (1..5 -> idx 0..4, 99 -> idx 5)
        db.child_chunks = [p["text"] for p in db.parent_store.values()]
        db.child_metadata = [{"parent_id": pid} for pid in db.parent_store]

        def fake_hybrid(query: str, candidate_k: int = 50):
            if "set" in query:
                return None, np.asarray([[5, 0, 1, 2, 3]], dtype=np.int64)
            return None, np.asarray([[0, 1, 2, 3, 4]], dtype=np.int64)

        seen_candidates: list[dict] = []

        def fake_rerank(query, parent_contexts, max_parents=3, extra_queries=None):
            seen_candidates.extend(parent_contexts)
            return parent_contexts[:max_parents]

        db.hybrid_search_index = fake_hybrid  # type: ignore[method-assign]
        db.rerank_parent_contexts = fake_rerank  # type: ignore[method-assign]

        matched_children, _top = db.retrieve_for_query(
            "remove duplicates from list",
            candidate_k=5,
            rerank_candidates=4,
            max_parents=3,
            extra_queries=[
                "eliminate duplicate entries in list",
                "remove duplicates using set",
            ],
        )

        self.assertTrue(matched_children)
        pages_sent_to_reranker = [p["page"] for p in seen_candidates]
        self.assertIn(86, pages_sent_to_reranker)

    def test_rerank_parent_contexts_uses_maxp_child_scoring(self) -> None:
        """MaxP scoring must rank a focused child hit above false co-occurrence across distant spans."""
        db = object.__new__(DatabaseBuilder)

        class FakeReranker:
            def predict(self, pairs, show_progress_bar=False):
                scores = []
                for _q, span in pairs:
                    lower = span.lower()
                    has_remove = "remove" in lower or "removed" in lower
                    has_dup = "duplicate" in lower or "duplicates" in lower
                    scores.append(10.0 if (has_remove and has_dup) else 1.0)
                return scores

        filler = " ".join(
            [
                "Python sequences support indexing, slicing, concatenation, and shallow copies."
            ]
            * 10
        )
        distractor = {
            "source": "distractor.pdf",
            "page": 475,
            "text": (
                "The del statement and remove() method remove values from a list. "
                + filler
                + " Only copy.deepcopy() will duplicate any lists inside the list."
            ),
        }
        true_answer = {
            "source": "quick_python.pdf",
            "page": 86,
            "text": (
                filler[:400]
                + " When a sequence is made into a set, duplicates are removed automatically. "
                + filler[:400]
            ),
        }

        db.reranker_model_name = "fake"
        db._reranker_load_failed = False
        db._get_reranker = lambda: FakeReranker()  # type: ignore[method-assign]

        ranked = db.rerank_parent_contexts(
            "How to remove duplicates from a list in Python?",
            [distractor, true_answer],
            max_parents=1,
        )
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["source"], "quick_python.pdf")
        self.assertEqual(ranked[0]["page"], 86)

    def test_rerank_score_gap_pruning_and_matched_span(self) -> None:
        """Score-gap pruning drops weak distractors and attaches matched_span without mutating input."""
        db = object.__new__(DatabaseBuilder)

        class FakeReranker:
            def predict(self, pairs, show_progress_bar=False):
                scores = []
                for _q, span in pairs:
                    lower = span.lower()
                    if "duplicates are removed" in lower:
                        scores.append(6.0)
                    elif "list comprehension" in lower:
                        scores.append(4.0)
                    elif "negative outlier" in lower:
                        scores.append(-1.0)
                    else:
                        scores.append(1.0)
                return scores

        strong = {
            "source": "strong.pdf",
            "page": 86,
            "text": "When a sequence is made into a set, duplicates are removed cleanly.",
        }
        mid = {
            "source": "mid.pdf",
            "page": 132,
            "text": "Use a list comprehension to filter specific items out.",
        }
        weak_drop = {
            "source": "drop.pdf",
            "page": 20,
            "text": "General unrelated introduction covering Python syntax basics only.",
        }
        weak_neg = {
            "source": "neg.pdf",
            "page": 5,
            "text": "A negative outlier chunk with no useful details at all.",
        }

        db.reranker_model_name = "fake"
        db._reranker_load_failed = False
        db._get_reranker = lambda: FakeReranker()  # type: ignore[method-assign]

        ranked = db.rerank_parent_contexts(
            "remove duplicates",
            [weak_neg, weak_drop, mid, strong],
            max_parents=4,
            min_score=0.0,
            max_score_drop=3.0,
        )
        self.assertEqual(
            [(p["source"], p["page"]) for p in ranked],
            [("strong.pdf", 86), ("mid.pdf", 132)],
        )
        self.assertIn("duplicates are removed", ranked[0].get("matched_span", ""))
        self.assertNotIn("matched_span", strong)

    def test_incremental_add_modify_and_delete_preserves_unchanged_vectors(
        self,
    ) -> None:
        """Incremental updates embed only added/modified PDFs and drop deleted PDFs."""

        class FakeEncoder:
            def __init__(self) -> None:
                self.encoded_calls: list[list[str]] = []

            def encode(self, texts, batch_size=64, show_progress_bar=False):
                self.encoded_calls.append(list(texts))
                vecs = np.zeros((len(texts), 8), dtype=np.float32)
                for idx, txt in enumerate(texts):
                    # Deterministic unit-ish hash embedding per chunk text
                    vecs[idx, idx % 8] = 1.0
                    vecs[idx, 7] = float(len(txt) % 10) / 10.0
                return vecs

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_a = os.path.join(tmpdir, "a.pdf")
            pdf_b = os.path.join(tmpdir, "b.pdf")
            pdf_c = os.path.join(tmpdir, "c.pdf")
            for p, content in (
                (pdf_a, b"alpha v1"),
                (pdf_b, b"beta v1"),
                (pdf_c, b"gamma v1"),
            ):
                with open(p, "wb") as fh:
                    fh.write(content)

            db = object.__new__(DatabaseBuilder)
            db.index_dir = tmpdir
            db.metadata_file = os.path.join(tmpdir, "metadata.json")
            db.index_file = os.path.join(tmpdir, "index.faiss")
            db.device = "cpu"
            db.model = FakeEncoder()
            db.bm25_index = BM25Index()
            db.index = None
            db.child_chunks = []
            db.child_metadata = []
            db.parent_store = {}

            pages_initial = [
                {
                    "source": "a.pdf",
                    "file_path": pdf_a,
                    "page": 1,
                    "text": "Alpha document content discussing hydraulic pumps and valves clearly.",
                },
                {
                    "source": "b.pdf",
                    "file_path": pdf_b,
                    "page": 1,
                    "text": "Beta document content discussing Python sets and unique items clearly.",
                },
            ]
            db.build_embeddings(pages_initial, [pdf_a, pdf_b])
            self.assertEqual(db.index.ntotal, 2)
            db.model.encoded_calls.clear()

            # 1. Pure append: add c.pdf only -> encodes only 1 chunk, keeps a & b
            diff_add = db.diff_files([pdf_a, pdf_b, pdf_c])
            self.assertFalse(diff_add["full_rebuild"])
            self.assertEqual(diff_add["added"], [pdf_c])
            self.assertEqual(set(diff_add["unchanged"]), {pdf_a, pdf_b})

            pages_c = [
                {
                    "source": "c.pdf",
                    "file_path": pdf_c,
                    "page": 1,
                    "text": "Gamma document content discussing pandas parquet files clearly.",
                }
            ]
            stats_add = db.update_index_incrementally(
                pages_c, [pdf_a, pdf_b, pdf_c], removed_paths=[], modified_paths=[]
            )
            self.assertEqual(stats_add["kept_children"], 2)
            self.assertEqual(stats_add["added_children"], 1)
            self.assertEqual(db.index.ntotal, 3)
            self.assertEqual(len(db.model.encoded_calls), 1)
            self.assertEqual(len(db.model.encoded_calls[0]), 1)
            db.model.encoded_calls.clear()

            # 2. Modify b.pdf and remove a.pdf -> encodes ONLY b.pdf, drops a.pdf, keeps c.pdf
            with open(pdf_b, "wb") as fh:
                fh.write(b"beta v2")
            diff_mod = db.diff_files([pdf_b, pdf_c])
            self.assertEqual(diff_mod["modified"], [pdf_b])
            self.assertEqual(diff_mod["removed"], [pdf_a])
            self.assertEqual(diff_mod["unchanged"], [pdf_c])

            pages_b_v2 = [
                {
                    "source": "b.pdf",
                    "file_path": pdf_b,
                    "page": 1,
                    "text": "Beta updated v2 document explaining frozenset immutability clearly.",
                }
            ]
            stats_mod = db.update_index_incrementally(
                pages_b_v2,
                [pdf_b, pdf_c],
                removed_paths=diff_mod["removed"],
                modified_paths=diff_mod["modified"],
            )
            self.assertEqual(stats_mod["kept_children"], 1)
            self.assertEqual(stats_mod["added_children"], 1)
            self.assertEqual(db.index.ntotal, 2)
            self.assertEqual(len(db.model.encoded_calls), 1)
            self.assertIn("frozenset", db.model.encoded_calls[0][0])
            sources = {m["source"] for m in db.child_metadata}
            self.assertEqual(sources, {"b.pdf", "c.pdf"})


if __name__ == "__main__":
    unittest.main()
