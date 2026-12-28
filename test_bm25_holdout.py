import unittest

import numpy as np

from bm25_holdout import bootstrap_delta, queue_order, rank_features, sample_articles, weighted_matches
from retrieval import Query


class HoldoutTests(unittest.TestCase):
    def test_article_selection_excludes_development_titles(self):
        titles = ["KNOWN ", "Dog", "Cat", "Ferret"]
        articles = [{"title": title} for title in titles]
        sampled = sample_articles(articles, {"known"}, count=2)
        self.assertNotIn("KNOWN ", [item["title"] for item in sampled])
        self.assertEqual(sampled, sample_articles(articles[::-1], {"known"}, count=2))

    def test_ineligible_rows_cannot_consume_review_budget(self):
        score = np.array([4.0, 0.5, 0.5, 0.6])
        eligible = np.array([False, True, True, True])
        ties = np.array([0.0, 0.9, 0.1, 0.7])
        np.testing.assert_array_equal(queue_order(score, eligible, ties), [3, 2, 1])

    def test_weighted_queue_matches_expanded_queue(self):
        order = np.array([2, 1, 0])
        correct = np.array([True, True, False])
        weights = np.array([1, 4, 2])
        expanded = [False, False, True, True, True, True, True]
        for budget in range(8):
            self.assertEqual(weighted_matches(order, correct, weights, budget), sum(expanded[:budget]))

    def test_bootstrap_identical_queues(self):
        order = np.arange(8)
        correct = order % 2 == 0
        articles = np.repeat(["a", "b"], 4)
        result = bootstrap_delta(order, order, correct, np.ones(8, dtype=bool), articles, draws=15)
        self.assertEqual(result["ci95"], [0.0, 0.0])
        self.assertEqual(result["usable_draws"], 15)

    def test_bm25_features_follow_bm25_candidate(self):
        queries = [
            Query("a", "xylophone violin", "a", 0, True),
            Query("b", "unseen", "a", 0, False),
        ]
        ranks, _, bm25 = rank_features(["xylophone violin", "violin piano"], queries)
        self.assertEqual(ranks[0, 1, 0], 0)
        self.assertEqual(list(bm25[0, :2]), [2, 1])
        self.assertGreater(bm25[0, 2], bm25[0, 3])
        self.assertGreater(bm25[0, 3], 0)
        self.assertEqual(ranks[1, 1, 0], -1)
        np.testing.assert_array_equal(bm25[1], np.zeros(4))
