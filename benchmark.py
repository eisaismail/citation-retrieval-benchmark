"""Measure retrieval and selective citation on article-disjoint questions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from retrieval import Index, fit_gate, labels, read_data, split, threshold

METHODS = ("tfidf", "bm25", "fusion")


def retrieval_metrics(hit):
    return {
        "top1": hit[:, 0].mean(),
        "top5": hit.any(axis=1).mean(),
        "mrr5": (hit / np.arange(1, hit.shape[1] + 1)).sum(axis=1).mean(),
    }


def decisions(correct, accepted, answerable):
    n = int(accepted.sum())
    good = int((accepted & correct).sum())
    return {
        "issued": n,
        "matched": good,
        "wrong_source": int((accepted & ~correct & answerable).sum()),
        "negative_issued": int((accepted & ~answerable).sum()),
        "coverage": n / len(accepted),
        "precision": good / n if n else None,
    }


def paired_interval(a, b, groups, seed=42):
    """Resample whole articles to preserve dependence between related questions."""
    diff = a.astype(float) - b.astype(float)
    _, ids = np.unique(groups, return_inverse=True)
    total = np.bincount(ids, weights=diff)
    count = np.bincount(ids)
    idx = np.random.default_rng(seed).integers(len(count), size=(5000, len(count)))
    draws = total[idx].sum(axis=1) / count[idx].sum(axis=1)
    return {"delta": diff.mean(), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def remove_overlap(queries, partitions):
    # Keep evaluation rows intact. Discard earlier copies from fit or tuning.
    priority = {"fit": 0, "tune": 1, "test": 2}
    latest = {}
    for q in queries:
        key = q.question.strip().casefold()
        latest[key] = max(latest.get(key, -1), priority[partitions[q.article]])
    return [
        q
        for q in queries
        if priority[partitions[q.article]] == latest[q.question.strip().casefold()]
    ]


def run(path, out, question=None):
    docs, keys, queries = read_data(path)
    index = Index(docs)
    partitions = split(queries)
    raw_count = len(queries)
    queries = remove_overlap(queries, partitions)
    subset = np.array([partitions[q.article] for q in queries])
    fit, tune, test = [subset == s for s in ("fit", "tune", "test")]
    batches = [
        index.search([q.question for q in queries[i : i + 256]])
        for i in range(0, len(queries), 256)
    ]
    ranks, x = [np.concatenate(parts) for parts in zip(*batches, strict=True)]
    hits = labels(queries, ranks)
    y = hits[:, 2, 0]
    gate = fit_gate(x[fit], y[fit])
    probability = gate.predict_proba(x)[:, 1]
    cutoff = threshold(probability[tune])
    if question is not None:
        ranking, features = index.search([question])
        best = ranking[0, 2, 0]
        score = gate.predict_proba(features)[0, 1]
        print(f"Estimated match score {score:.3f}, cutoff {cutoff:.3f}")
        if best < 0 or score < cutoff:
            print("Abstain: review the question manually.")
        else:
            print(keys[best], docs[best], sep="\n")
        return

    answerable = np.array([q.answerable for q in queries])
    pos = test & answerable
    group = np.array([q.article for q in queries])
    summary = {
        "paragraphs": len(docs),
        "questions": raw_count,
        "excluded": raw_count - len(queries),
        "articles": partitions,
        "counts": {s: int((subset == s).sum()) for s in ("fit", "tune", "test")},
        "test_answerable": int(pos.sum()),
        "test_negative": int((test & ~answerable).sum()),
    }
    summary["retrieval"] = {
        name: retrieval_metrics(hits[pos, i]) for i, name in enumerate(METHODS)
    }
    summary["fusion_minus_bm25_top1"] = paired_interval(
        hits[pos, 2, 0], hits[pos, 1, 0], group[pos]
    )
    summary["policies"] = {}
    summary["fixed_queue"] = {}
    for name, score in (
        ("always", np.ones(len(y))),
        ("fusion_margin", x[:, -2]),
        ("logistic", probability),
    ):
        if name != "always":
            # Use a fixed batch size for a like-for-like comparison despite score ties.
            rng = np.random.default_rng(42)
            order = np.lexsort((rng.random(test.sum()), -score[test]))
            take = np.zeros(test.sum(), dtype=bool)
            take[order[: int(test.sum()) // 4]] = True
            summary["fixed_queue"][name] = decisions(y[test], take, answerable[test])
        limit = threshold(score[tune])
        accepted = (score >= limit) & (ranks[:, 2, 0] >= 0)
        summary["policies"][name] = dict(
            threshold=limit, **decisions(y[test], accepted[test], answerable[test])
        )
    summary["by_article"] = {}
    for title in sorted(set(group[test])):
        rows = group == title
        emit = (probability[rows] >= cutoff) & (ranks[rows, 2, 0] >= 0)
        summary["by_article"][title] = decisions(y[rows], emit, answerable[rows])
    out.mkdir(parents=True, exist_ok=True)
    report = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    with (out / "audit.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "id",
                "article",
                "answerable",
                "source",
                "tfidf",
                "bm25",
                "fusion",
                "score",
                "issued",
                "match",
            ]
        )
        for i in np.flatnonzero(test):
            q = queries[i]
            first = [keys[j] if j >= 0 else "" for j in ranks[i, :, 0]]
            writer.writerow(
                [
                    q.qid,
                    q.article,
                    int(q.answerable),
                    keys[q.source],
                    *first,
                    f"{probability[i]:.9f}",
                    int(probability[i] >= cutoff and bool(first[2])),
                    int(y[i]),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dev-v2.0.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--ask", help="Show a paragraph or abstain instead of evaluating."
    )
    args = parser.parse_args()
    run(args.data, args.output, args.ask)
