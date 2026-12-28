# BM25 review on unseen articles

## Protocol

The primary comparison is BM25 logistic selection against raw BM25 margin at a
25% batch review budget. Both policies nominate the same top BM25 paragraph.
The outcome is the difference in annotated match rate among the reviewed
citations. A 95% paired article bootstrap reapplies the same budget in each
resample. The original, previously observed development results motivated the
comparison. This experiment evaluates a frozen specification on other articles.
The 10% and 50% budgets and comparisons to the original fusion selector are
exploratory.

Fit the selectors on exactly the original fitting questions and compute the
same retrieval features over the original development index. The BM25 selector
uses vocabulary-known query length, overlap with the BM25 candidate, BM25 top
score and absolute first-to-second margin. It uses no fusion-specific features.
Neither model tunes on the new collection.

Draw 35 articles from the official SQuAD 2.0 training file by sorting the SHA-256
digests of their titles, after excluding all titles in the development file under
trimmed, case-insensitive comparison. Take the first 35 and index only their
paragraphs. Drop new questions with trimmed, case-insensitive text matching any
question from the development file. Ties in review scores are broken
by seeded random numbers fixed across selectors and bootstrap draws. Compute the
budget from the whole question queue, retaining only questions with a candidate
for all compared methods as eligible for selection. Report the two types of
unmatched citations separately.

An annotated match requires the paragraph assigned to an answerable question.
Other paragraphs can contain correct evidence. A SQuAD negative is unanswerable
under the label for its original paragraph. It can find an answer elsewhere.
Development and holdout indices are separate. The change in index vocabulary,
document frequency and article mix is part of the transfer being measured.
Paraphrased duplicate questions and related articles can still occur across files.

## Results

The holdout contains 10,650 questions across 35 articles and 1,671 paragraphs.
All queries returned a candidate. The original fitting set supplied 5,413
questions. Among 7,959 answerable holdout questions, BM25 returned the annotated
paragraph first for 73.20% and fusion for 71.88%.

At 25% review coverage, BM25 logistic selection found 1,982 annotated matches
and the BM25 margin found 1,983, both out of 2,662 reviewed. The difference is
−0.04 percentage points (paired article bootstrap 95% interval −1.37 to +1.32
points, 5,000 draws). This experiment did not detect a gain from the BM25
logistic score. At that budget, it selected 19 more wrong paragraphs for
answerable questions and 18 fewer SQuAD negatives than the margin.

| Review budget | Reviewed per policy | BM25 margin | BM25 logistic | Fusion margin | Fusion logistic |
|---|---:|---:|---:|---:|---:|
| 10% | 1,065 | 805 | 817 | 602 | 825 |
| 25% | 2,662 | 1,983 | 1,982 | 1,535 | 1,994 |
| 50% | 5,325 | 3,810 | 3,725 | 3,096 | 3,692 |

Cells show annotated matches. The 10% and 50% rows and the fusion columns are
exploratory. The fusion model's large gain over its own margin carries over to
this collection, while its 25% result is close to the simpler BM25 margin.
These are offline batch budgets. A fixed threshold for streaming traffic can
have different realised coverage, and a new corpus can change both recovery
and confidence. Use the citation suggestions as a review queue.

## Reproduce

From the repository root with its pinned requirements installed:

```sh
python bm25_holdout.py --output /tmp/bm25-holdout.json
diff -u results/bm25-holdout.json /tmp/bm25-holdout.json
python -m unittest -v
```

[Recorded metrics](../results/bm25-holdout.json) include the dataset digests,
article counts, review decisions and uncertainty. Both source files come from
SQuAD 2.0 under CC BY-SA 4.0. See the [original benchmark](../README.md#data-and-scope)
for attribution and label definitions.
