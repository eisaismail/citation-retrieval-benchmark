"""Evaluate BM25 review policies at equal coverage on a separate SQuAD corpus."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from benchmark import decisions, remove_overlap
from retrieval import CHECKSUM, SOURCE, Index, fit_gate, labels, parse, read_data, split

HOLDOUT_SOURCE = SOURCE.replace("dev-v2.0.json", "train-v2.0.json")
HOLDOUT_CHECKSUM = "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"
SEED = 42
BUDGETS = (10, 25, 50)
PRIMARY_BUDGET = 25


def normalise(text):
    return text.strip().casefold()


def sample_articles(articles, development_titles, count=35):
    excluded = {normalise(title) for title in development_titles}
    available = [a for a in articles if normalise(a["title"]) not in excluded]
    if len(available) < count:
        raise ValueError(f"Expected at least {count} unused articles")
    return sorted(available, key=lambda a: sha256(a["title"].encode()).digest())[:count]


def load_holdout(path, development):
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(HOLDOUT_SOURCE, timeout=60) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != HOLDOUT_CHECKSUM:
        raise ValueError("Unexpected SQuAD training file. Check version and raw bytes.")
    if not path.exists():
        path.write_bytes(raw)
    articles = sample_articles(
        json.loads(raw)["data"], {q.article for q in development}
    )
    docs, _, queries = parse(articles)
    seen = {normalise(q.question) for q in development}
    fresh = [q for q in queries if normalise(q.question) not in seen]
    return docs, fresh, len(queries) - len(fresh)


def rank_features(docs, queries):
    index = Index(docs)
    rank_batches, fusion_batches, bm25_batches = [], [], []
    for start in range(0, len(queries), 256):
        texts = [q.question for q in queries[start : start + 256]]
        ranks, fusion_features = index.search(texts)
        bm25_top = ranks[:, 1, 0]
        terms = index.vocab.transform(texts).sign()
        known = np.diff(terms.indptr)
        overlap = terms.multiply(index.presence[bm25_top.clip(min=0)]).sum(axis=1).A1
        fraction = np.where(bm25_top >= 0, overlap / np.maximum(1, known), 0)
        bm25_features = np.column_stack((known, fraction, fusion_features[:, 6:8]))
        rank_batches.append(ranks)
        fusion_batches.append(fusion_features)
        bm25_batches.append(bm25_features)
    return (
        np.concatenate(rank_batches),
        np.concatenate(fusion_batches),
        np.concatenate(bm25_batches),
    )


def queue_order(score, eligible, ties):
    rows = np.flatnonzero(eligible)
    return rows[np.lexsort((ties[rows], -score[rows]))]


def weighted_matches(order, correct, weights, budget):
    # A sampled article can appear multiple times. Split the final row's
    # multiplicity when it straddles the review budget.
    ranked_weights = weights[order]
    previous = np.cumsum(ranked_weights) - ranked_weights
    issued = np.clip(budget - previous, 0, ranked_weights)
    return int(issued[correct[order]].sum())


def bootstrap_delta(first, second, correct, eligible, articles, draws=5000):
    _, group = np.unique(articles, return_inverse=True)
    count = int(group.max()) + 1
    rng = np.random.default_rng(SEED)
    gaps = []
    for sample in rng.integers(count, size=(draws, count)):
        weights = np.bincount(sample, minlength=count)[group]
        budget = min(int(weights.sum()) * PRIMARY_BUDGET // 100, int(weights[eligible].sum()))
        if budget:
            difference = weighted_matches(first, correct, weights, budget)
            difference -= weighted_matches(second, correct, weights, budget)
            gaps.append(difference / budget)
    if not gaps:
        raise ValueError("No bootstrap resamples had a nonempty review queue")
    return {
        "draws": draws,
        "usable_draws": len(gaps),
        "ci95": np.quantile(gaps, [0.025, 0.975]).tolist(),
    }


def run(dev_path, holdout_path):
    dev_docs, _, development = read_data(dev_path)
    partitions = split(development)
    fitting = [
        q for q in remove_overlap(development, partitions)
        if partitions[q.article] == "fit"
    ]
    ranks, fusion, bm25 = rank_features(dev_docs, fitting)
    fit_hits = labels(fitting, ranks)
    fusion_model = fit_gate(fusion, fit_hits[:, 2, 0])
    bm25_model = fit_gate(bm25, fit_hits[:, 1, 0])

    docs, queries, excluded = load_holdout(holdout_path, development)
    ranks, fusion, bm25 = rank_features(docs, queries)
    hits = labels(queries, ranks)
    answerable = np.array([q.answerable for q in queries])
    articles = np.array([q.article for q in queries])
    eligible = (ranks[:, [1, 2], 0] >= 0).all(axis=1)
    ties = np.random.default_rng(SEED).random(len(queries))
    policies = {
        "bm25_margin": (bm25[:, 3], hits[:, 1, 0]),
        "bm25_logistic": (bm25_model.predict_proba(bm25)[:, 1], hits[:, 1, 0]),
        "fusion_margin": (fusion[:, -2], hits[:, 2, 0]),
        "fusion_logistic": (fusion_model.predict_proba(fusion)[:, 1], hits[:, 2, 0]),
    }
    orders = {
        name: queue_order(score, eligible, ties)
        for name, (score, _) in policies.items()
    }
    review = {}
    for rate in BUDGETS:
        budget = min(len(queries) * rate // 100, int(eligible.sum()))
        review[rate] = {}
        for name, (_, correct) in policies.items():
            issued = np.zeros(len(queries), dtype=bool)
            issued[orders[name][:budget]] = True
            review[rate][name] = decisions(correct, issued, answerable)
    primary = review[PRIMARY_BUDGET]
    return {
        "data": {
            "holdout_sha256": HOLDOUT_CHECKSUM,
            "fit_sha256": CHECKSUM,
            "holdout_source": HOLDOUT_SOURCE,
            "fit_source": SOURCE,
        },
        "seed": SEED,
        "fit_questions": len(fitting),
        "holdout_questions": len(queries),
        "exact_dev_duplicates_excluded": excluded,
        "eligible": int(eligible.sum()),
        "paragraphs": len(docs),
        "answerable_questions": int(answerable.sum()),
        "articles": {title: int((articles == title).sum()) for title in sorted(set(articles))},
        "top1_on_answerable": {
            "bm25": float(hits[answerable, 1, 0].mean()),
            "fusion": float(hits[answerable, 2, 0].mean()),
        },
        "review": review,
        "primary_logistic_minus_margin": {
            "budget_percent": PRIMARY_BUDGET,
            "delta": primary["bm25_logistic"]["precision"] - primary["bm25_margin"]["precision"],
            **bootstrap_delta(
                orders["bm25_logistic"], orders["bm25_margin"],
                hits[:, 1, 0], eligible, articles,
            ),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("dev-v2.0.json"))
    parser.add_argument("--holdout", type=Path, default=Path("train-v2.0.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.dumps(run(args.dev, args.holdout), indent=2, sort_keys=True, allow_nan=False)
    args.output.write_text(summary + "\n", encoding="utf-8")
