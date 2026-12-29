# Does a fixed BM25 threshold preserve review workload?

A batch queue can rank all requests before issuing suggestions. A streaming
queue needs a decision as each question arrives. This experiment measures the
workload of a frozen BM25 margin threshold on another SQuAD 2.0 article sample.

## Protocol

The primary outcome is the percentage-point difference between realised
coverage and the nominal 25% review budget. Freeze the raw BM25 margin cutoff
on the original development tuning articles, using the original development
index and overlap filtering. Use the same threshold for the new index, with
no target labels or scores used to set it. Include ties at the cutoff and
require a positive BM25 candidate. Estimate a 95% percentile interval with
5,000 article bootstrap draws, conditioning on the fitted cutoff and index.

Take the next 35 training articles in the previous experiment's deterministic
title ordering. Exclude all development titles and all 35 articles from the
earlier holdout. Filter exact trimmed, case-folded question overlap against
both earlier collections. Index only the new articles. Compute recovery
among BM25's available annotated top-one matches, and report how many matches
abstention misses. Compare to the top 25% batch queue on the same questions
as an exploratory reference. Its workload is fixed by construction and its
decisions use scores from the whole queue. Report nonmatching citations for
answerable questions and for passage-local SQuAD negatives separately.

This is a fixed protocol evaluated on unused articles from the same dataset.
No claim of cross-corpus transfer or formal preregistration is made.

## Results

The new sample covers 9,607 questions, 1,601 paragraphs and 35 articles.
One exact question overlap was removed. The tuning cutoff was 11.638, selected
on 2,766 questions. On the new index, it reviewed 2,092 citations (21.78%),
3.22 percentage points below the 25% target. The 95% article bootstrap interval
for the difference was −6.69 to +0.36 points. The interval includes the target.

| Policy | Reviewed | Annotated matches | Match rate among reviewed | Top-one matches missed |
|---|---:|---:|---:|---:|
| Frozen threshold | 2,092 | 1,602 | 76.58% | 3,650 |
| Top quarter of the batch | 2,401 | 1,838 | 76.55% | 3,414 |

The batch row is exploratory. In this sample it reviewed 309 more questions and
recovered 236 more annotated citations, at essentially the same observed match
rate. The same BM25 ranking supplied 5,252 annotated top-one matches for both
policies. The frozen policy's other suggestions were five different paragraphs
for answerable questions and 485 citations for questions labelled unanswerable
in their original paragraphs. An alternate passage may still support a question
in either group. The bootstrap represents variation among sampled articles with
the index held fixed. Index changes, query paraphrases and transfer to other
corpora remain sources of uncertainty.

## Reproduce

Install the pinned dependencies and run from the repository root.

```sh
python bm25_threshold.py --output /tmp/bm25-threshold.json
diff -u results/bm25-threshold.json /tmp/bm25-threshold.json
python -m unittest -v
```

[Recorded metrics](../results/bm25-threshold.json) include dataset hashes and
per-article workload. Both pinned source files are SQuAD 2.0 under CC BY-SA 4.0.
See the [benchmark data attribution](../README.md#data-and-scope).
