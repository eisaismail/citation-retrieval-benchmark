# When should a search system withhold a citation?

A reviewer can inspect 923 of 3,693 proposed citations. Selecting the largest gaps between first and second place finds **412** annotated matches. Ranking the same candidates with a logistic model finds **511**. That gives the reviewer 99 more matches at the same workload.

The catch is in the other 412 suggestions. In 391 cases SQuAD marked the question unanswerable in its original passage. In 21 the model picked a different passage for an answerable question. I'd use this to prioritise review. I would keep automatic citation insertion off.

## What counts as a match?

The index contains all 1,204 paragraphs from the [SQuAD 2.0 development file](https://rajpurkar.github.io/SQuAD-explorer/). Each question searches the full collection without its title or source ID. A match requires an answerable question and the exact paragraph associated with its human annotations. The loader checks every supplied answer against its character offset.

This is a retrieval experiment for the search stage of a question answering system. It does not generate answers or verify entailment. An unanswerable example is negative for its original paragraph. Another paragraph might answer it. Likewise, a different source can contain valid evidence. Treat the scores as agreement with these annotations.

## Retrieval on 1,919 answerable test questions

| Ranking | First result | Within five | MRR@5 |
|---|---:|---:|---:|
| TF-IDF cosine | 77.75% | 94.06% | 0.844 |
| BM25 | **81.61%** | **94.63%** | **0.869** |
| Reciprocal rank fusion | 79.73% | 94.58% | 0.858 |

BM25 alone worked best. Fusion lost 1.88 percentage points at rank one against BM25. The 95% paired bootstrap interval runs from −2.44 to −1.23 points (5,000 draws of entire articles, seed 42). There are only ten test articles. The interval describes variation across this small set of topics.

BM25 uses k1 = 1.2 and b = 0.75 with unique query terms. TF-IDF uses sublinear term frequency. Fusion sums 1 / (10 + rank) over each method's first 20 positive results. Ties follow corpus order. MRR@5 gives reciprocal rank credit through fifth place and zero after that.

## Two different review decisions

Both review experiments keep the fused first result fixed. This isolates selection quality. The logistic model uses query length in known unique terms, term overlap, ranker agreement and the best score, margin and candidate score for each method. It never sees question IDs, answers or article names.

**Batch review.** Rank the entire test queue by margin or model score and take the first quarter, rounding down. Break score ties with seeded random numbers. This gives the 412 versus 511 comparison above.

**Incoming questions.** Set a threshold on the tuning set to target 25% coverage, retaining ties. Freeze it before processing the test questions. Unlike batch review, the number issued can drift.

| Policy | Issued | Annotated matches | Match rate among issued |
|---|---:|---:|---:|
| Always show the first result | 3,693 | 1,530 | 41.43% |
| Fusion margin | 1,220 | 540 | 44.26% |
| Logistic score | 984 | 546 | 55.49% |

The logistic threshold withholds 2,709 suggestions, including 984 correct matches. A higher match rate comes at a real cost in missed evidence. The score is a ranking signal and has no guarantee of calibration on another collection.

## Reproduce locally

Tested with Python 3.12. Run in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python benchmark.py
python -m unittest -v
python benchmark.py --output replay
python verify.py replay/metrics.json
python benchmark.py --ask "Which river forms the border between France and Germany?"
```

The first run downloads the official file from a pinned GitHub commit and verifies SHA-256. For offline use pass `--data path/to/dev-v2.0.json`. The demo rebuilds the index and selector on each invocation. It prints a zero-based paragraph key and text or abstains.

[Recorded metrics](results/metrics.json) include article assignments, thresholds and per-topic errors. A replay writes results/audit.csv locally with the question ID, three proposed keys, annotated key, score and decision. The replay test recomputes headline counts from those rows. Use `--output` to write a separate run.

## Data and scope

The 11,873 questions come from the public development partition. This is a custom split, not an official leaderboard result. SHA-256 ordering of article titles assigns 17 articles to fitting, eight to tuning and ten to testing. One repeated question was removed from fitting after checking case-insensitive, trimmed text overlap. The remaining split is 5,413 / 2,766 / 3,693 questions. Related paraphrases may remain. Documents are indexed together because the search collection is known up front. Only training questions fit the scaler and classifier.

Source: [Rajpurkar, Jia and Liang (2018)](https://aclanthology.org/P18-2124/), [SQuAD v2 dataset card and license](https://huggingface.co/datasets/rajpurkar/squad_v2), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The repository includes aggregate analysis. Raw text stays local. The benchmark uses crowdwritten questions over Wikipedia, so it cannot establish performance on company documents or support tickets.

## Follow-up evaluation

[BM25 review on unseen articles](experiments/bm25-holdout.md) compares four selectors at equal review budgets on a separate 35-article collection. At 25% coverage, the BM25 margin and logistic selector found 1,983 and 1,982 annotated matches, respectively, among 2,662 reviewed citations.

The [BM25 threshold experiment](experiments/bm25-threshold.md) checks whether
a cutoff set on development articles preserves review workload on a second
grouped SQuAD holdout.
