"""Measure workload drift when reusing a fixed BM25 margin threshold."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from benchmark import decisions, remove_overlap
from bm25_holdout import (
    HOLDOUT_CHECKSUM,
    HOLDOUT_SOURCE,
    PRIMARY_BUDGET,
    SEED,
    normalise,
    queue_order,
    rank_features,
    sample_articles,
)
from retrieval import CHECKSUM, SOURCE, labels, parse, read_data, split, threshold

ARTICLE_COUNT = 35
DRAWS = 5000


def fresh_holdout(articles, development, count=ARTICLE_COUNT):
    titles = {q.article for q in development}
    earlier = sample_articles(articles, titles, count=count)
    _, _, earlier_queries = parse(earlier)
    titles.update(a["title"] for a in earlier)
    docs, _, queries = parse(sample_articles(articles, titles, count=count))
    seen = {normalise(q.question) for q in [*development, *earlier_queries]}
    fresh = [q for q in queries if normalise(q.question) not in seen]
    return docs, fresh, len(queries) - len(fresh)


def coverage_interval(issued, groups, draws=DRAWS):
    _, group = np.unique(groups, return_inverse=True)
    total = np.bincount(group)
    reviewed = np.bincount(group, weights=issued)
    sample = np.random.default_rng(SEED).integers(len(total), size=(draws, len(total)))
    drift = reviewed[sample].sum(axis=1) / total[sample].sum(axis=1)
    drift -= PRIMARY_BUDGET / 100
    return np.quantile(drift, [0.025, 0.975]).tolist()


def policy_results(correct, issued, answerable):
    summary = decisions(correct, issued, answerable)
    missed = int((correct & ~issued).sum())
    available = int(correct.sum())
    summary["annotated_matches_missed"] = missed
    summary["fraction_of_top1_matches_reviewed"] = (
        summary["matched"] / available if available else None
    )
    return summary


def fixed_threshold(margin, eligible, cutoff):
    return eligible & (margin >= cutoff)


def run(dev_path, holdout_path):
    dev_docs, _, development = read_data(dev_path)
    partitions = split(development)
    tuning = [
        q for q in remove_overlap(development, partitions)
        if partitions[q.article] == "tune"
    ]
    dev_ranks, _, dev_bm25 = rank_features(dev_docs, tuning)
    dev_eligible = dev_ranks[:, 1, 0] >= 0
    cutoff = threshold(dev_bm25[dev_eligible, 3], PRIMARY_BUDGET / 100)
    dev_issued = fixed_threshold(dev_bm25[:, 3], dev_eligible, cutoff)

    if holdout_path.exists():
        raw = holdout_path.read_bytes()
    else:
        with urlopen(HOLDOUT_SOURCE, timeout=60) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != HOLDOUT_CHECKSUM:
        raise ValueError("Unexpected SQuAD training file. Check version and raw bytes.")
    if not holdout_path.exists():
        holdout_path.write_bytes(raw)
    docs, queries, excluded = fresh_holdout(json.loads(raw)["data"], development)

    ranks, _, bm25 = rank_features(docs, queries)
    margin = bm25[:, 3]
    eligible = ranks[:, 1, 0] >= 0
    correct = labels(queries, ranks)[:, 1, 0]
    answerable = np.array([q.answerable for q in queries])
    groups = np.array([q.article for q in queries])
    issued = fixed_threshold(margin, eligible, cutoff)
    ties = np.random.default_rng(SEED).random(len(queries))
    budget = len(queries) * PRIMARY_BUDGET // 100
    batch = np.zeros(len(queries), dtype=bool)
    batch[queue_order(margin, eligible, ties)[:budget]] = True

    return {
        "data": {
            "development_source": SOURCE,
            "development_sha256": CHECKSUM,
            "holdout_source": HOLDOUT_SOURCE,
            "holdout_sha256": HOLDOUT_CHECKSUM,
        },
        "tuning": {
            "questions": len(tuning),
            "eligible": int(dev_eligible.sum()),
            "issued": int(dev_issued.sum()),
            "cutoff": cutoff,
        },
        "holdout": {
            "questions": len(queries),
            "eligible": int(eligible.sum()),
            "paragraphs": len(docs),
            "answerable_questions": int(answerable.sum()),
            "exact_overlaps_excluded": excluded,
            "top1_annotated_matches": int(correct.sum()),
            "articles": {
                title: {"questions": int((groups == title).sum()),
                        "issued": int(((groups == title) & issued).sum())}
                for title in np.unique(groups)
            },
        },
        "primary_coverage_drift": {
            "target": PRIMARY_BUDGET / 100,
            "delta": float(issued.mean() - PRIMARY_BUDGET / 100),
            "ci95": coverage_interval(issued, groups),
            "draws": DRAWS,
            "seed": SEED,
        },
        "fixed_threshold": policy_results(correct, issued, answerable),
        "batch_at_target": policy_results(correct, batch, answerable),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("dev-v2.0.json"))
    parser.add_argument("--holdout", type=Path, default=Path("train-v2.0.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.dumps(run(args.dev, args.holdout), indent=2, sort_keys=True, allow_nan=False)
    args.output.write_text(summary + "\n", encoding="utf-8")
