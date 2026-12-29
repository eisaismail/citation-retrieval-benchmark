import unittest

import numpy as np

from bm25_holdout import sample_articles
from bm25_threshold import coverage_interval, fixed_threshold, fresh_holdout, policy_results
from retrieval import Query


def article(title, question):
    return {
        "title": title,
        "paragraphs": [{
            "context": "Answer.",
            "qas": [{
                "id": title,
                "question": question,
                "is_impossible": False,
                "answers": [{"text": "Answer", "answer_start": 0}],
            }],
        }],
    }


class FixedThresholdTests(unittest.TestCase):
    def test_holdout_excludes_old_articles_and_cross_split_question_duplicates(self):
        titles = ["A", "B", "C", "D", "E"]
        rows = [article(title, title) for title in titles]
        earlier = sample_articles(rows, set(), count=2)
        remaining = sample_articles(rows, {row["title"] for row in earlier}, count=2)
        for row, question in zip(earlier + remaining, ["OLD", "other", " old ", "new"], strict=True):
            row["paragraphs"][0]["qas"][0]["question"] = question
        rows.append(article(" dev ", "development title must be excluded"))
        development = [Query("dev", "development", "DEV", 0, True)]
        docs, fresh, excluded = fresh_holdout(rows, development, count=2)
        self.assertEqual(len(docs), 2)
        self.assertEqual([q.article for q in fresh], [remaining[1]["title"]])
        self.assertEqual(excluded, 1)
        self.assertEqual(fresh[0].source, 1)

    def test_cutoff_accepts_ties_and_requires_candidate(self):
        issued = fixed_threshold(
            np.array([3., 2., 2., 1.]), np.array([True, True, False, True]), 2.
        )
        np.testing.assert_array_equal(issued, [True, True, False, False])

    def test_bootstrap_retains_question_weights_within_articles(self):
        interval = coverage_interval(
            np.array([True, False, False, True]), np.array(["A", "A", "A", "B"])
        )
        np.testing.assert_allclose(interval, [1 / 3 - 0.25, 1 - 0.25])

    def test_abstention_counts_retrievable_annotated_matches(self):
        result = policy_results(
            np.array([True, True, False]),
            np.array([False, True, True]),
            np.array([True, True, False]),
        )
        self.assertEqual(result["annotated_matches_missed"], 1)
        self.assertEqual(result["fraction_of_top1_matches_reviewed"], 0.5)
        self.assertEqual(result["negative_issued"], 1)
