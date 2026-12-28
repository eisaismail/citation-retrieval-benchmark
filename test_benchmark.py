import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from benchmark import decisions, paired_interval, remove_overlap, retrieval_metrics
from retrieval import (
    Index,
    Query,
    bm25,
    labels,
    parse,
    rank,
    read_data,
    split,
    threshold,
)


class BenchmarkTests(unittest.TestCase):
    def test_equal_length_bm25(self):
        matrix = bm25(csr_matrix([[1, 1, 0], [1, 0, 1]]))
        self.assertAlmostEqual(matrix[0, 1], np.log(2))
        self.assertGreater(matrix[0, 1], matrix[0, 0])

    def test_stable_tie_and_zero(self):
        ranked = rank(np.array([[2, 2, 0]]))
        self.assertEqual(ranked.tolist(), [[0, 1, -1]])

    def test_no_evidence(self):
        ranks, x = Index(["red dog", "blue cat"]).search(["xyzzy"])
        self.assertTrue((ranks == -1).all())
        self.assertTrue(np.isfinite(x).all())

    def test_negative_with_same_source_is_still_negative(self):
        q = Query("id", "what?", "a", 0, False)
        self.assertFalse(labels([q], np.zeros((1, 3, 5))).any())

    def test_article_partitions(self):
        qs = [Query(str(i), "q", str(i), i, True) for i in range(35)]
        self.assertEqual(split(qs), split(qs[::-1]))
        self.assertEqual(list(split(qs).values()).count("test"), 10)

    def test_normalised_overlap(self):
        qs = [Query("1", "Which?", "a", 0, True), Query("2", " which? ", "b", 1, True)]
        self.assertEqual(remove_overlap(qs, {"a": "fit", "b": "test"}), qs[1:])

    def test_malformed_span(self):
        q = {
            "id": "x",
            "is_impossible": False,
            "answers": [{"answer_start": 1, "text": "red"}],
        }
        with self.assertRaisesRegex(ValueError, "offset"):
            parse([{"title": "t", "paragraphs": [{"context": "red", "qas": [q]}]}])

    def test_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "input"
            p.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                read_data(p)

    def test_top_five(self):
        m = retrieval_metrics(np.array([[0, 1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=bool))
        self.assertEqual(m, {"top1": 0, "top5": 0.5, "mrr5": 0.25})

    def test_tied_cutoff(self):
        self.assertEqual(threshold(np.array([1, 1, 0, 0])), 1)
        with self.assertRaises(ValueError):
            threshold([])

    def test_no_issued_results(self):
        f = np.array([False])
        self.assertIsNone(decisions(f, f, f)["precision"])

    def test_paired_resampling(self):
        x = np.array([True, False, True])
        self.assertEqual(paired_interval(x, x, ["a", "a", "b"])["ci95"], [0, 0])

    def test_replay_if_available(self):
        path = Path("results/audit.csv")
        if not path.exists():
            self.skipTest("Run benchmark.py to check row-level predictions")
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        data = json.loads(path.with_name("metrics.json").read_text())
        self.assertEqual(len({r["id"] for r in rows}), data["counts"]["test"])
        self.assertEqual(len(rows), data["counts"]["test"])
        policy = data["policies"]["logistic"]
        issued = [r for r in rows if int(r["issued"])]
        self.assertEqual(len(issued), policy["issued"])
        self.assertEqual(
            sum(r["fusion"] == r["source"] and int(r["answerable"]) for r in issued),
            policy["matched"],
        )
        for method in ("bm25", "tfidf", "fusion"):
            n = sum(r[method] == r["source"] and int(r["answerable"]) for r in rows)
            self.assertAlmostEqual(
                n / data["test_answerable"], data["retrieval"][method]["top1"]
            )


if __name__ == "__main__":
    unittest.main()
