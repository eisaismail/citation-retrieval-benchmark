"""Rank SQuAD paragraphs and estimate whether the first result is the annotated source."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/eee5fdbf62f8613a7812b03419e6b29617b74fd1/dataset/dev-v2.0.json"
CHECKSUM = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"


@dataclass(frozen=True)
class Query:
    qid: str
    question: str
    article: str
    source: int
    answerable: bool


def read_data(path):
    path = Path(path)
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected SQuAD file. Check version and raw bytes.")
    if not path.exists():
        path.write_bytes(raw)
    return parse(json.loads(raw)["data"])


def parse(articles):
    docs, keys, queries, seen = [], [], [], set()
    for article in articles:
        title = article["title"]
        for i, block in enumerate(article["paragraphs"]):
            context = block["context"]
            keys.append(f"{title}#{i}")
            docs.append(context)
            for q in block["qas"]:
                if q["id"] in seen or bool(q["answers"]) == q["is_impossible"]:
                    raise ValueError(q["id"])
                seen.add(q["id"])
                for answer in q["answers"]:
                    offset = answer["answer_start"]
                    if (
                        offset < 0
                        or not answer["text"]
                        or not context.startswith(answer["text"], offset)
                    ):
                        raise ValueError(f"Bad answer offset for {q['id']}")
                queries.append(
                    Query(
                        q["id"], q["question"], title, len(docs) - 1, bool(q["answers"])
                    )
                )
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate paragraph key")
    return docs, keys, queries


def split(queries):
    titles = sorted(
        {q.article for q in queries}, key=lambda t: sha256(t.encode()).digest()
    )
    if len(titles) != 35:
        raise ValueError("Expected 35 source articles")
    return {
        t: "fit" if i < 17 else "tune" if i < 25 else "test"
        for i, t in enumerate(titles)
    }


def bm25(counts, k1=1.2, b=0.75):
    x = counts.astype(float).tocsr()
    lengths = x.sum(axis=1).A1
    df = np.bincount(x.indices, minlength=x.shape[1])
    idf = np.log1p((x.shape[0] - df + 0.5) / (df + 0.5))
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    x.data = (
        idf[x.indices]
        * x.data
        * (1 + k1)
        / (x.data + np.repeat(norm, np.diff(x.indptr)))
    )
    return x


def rank(scores):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    return np.where(np.take_along_axis(scores, order, axis=1) > 0, order, -1)


class Index:
    def __init__(self, docs):
        if len(docs) < 2:
            raise ValueError("Ranking margins require at least two paragraphs")
        self.vocab = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
        counts = self.vocab.fit_transform(docs)
        self.tfidf = TfidfTransformer(sublinear_tf=True)
        self.cosine = self.tfidf.fit_transform(counts).T
        self.weights = bm25(counts).T
        self.presence = counts.sign()

    def search(self, texts):
        q = self.vocab.transform(texts)
        tf = (self.tfidf.transform(q) @ self.cosine).toarray()
        bm = (q.sign() @ self.weights).toarray()
        ranks = [rank(x) for x in (tf, bm)]
        # Fuse only positive matches. Zero-score ties carry no evidence.
        fused = np.zeros_like(tf)
        for scores in (tf, bm):
            order = np.argsort(-scores, axis=1, kind="stable")[:, :20]
            rows = np.arange(len(texts))[:, None]
            fused[rows, order] += (scores[rows, order] > 0) / (
                10 + np.arange(1, order.shape[1] + 1)
            )
        ranks.append(rank(fused))
        top = ranks[-1][:, 0]
        overlap = q.sign().multiply(self.presence[top.clip(min=0)]).sum(axis=1).A1
        size = np.diff(q.indptr)
        features = [
            size,
            overlap / np.maximum(1, size),
            ranks[0][:, 0] == ranks[1][:, 0],
        ]
        for x in (tf, bm, fused):
            best = np.partition(x, -2, axis=1)[:, -2:]
            features.extend(
                [
                    best[:, 1],
                    best[:, 1] - best[:, 0],
                    x[np.arange(len(texts)), top.clip(min=0)],
                ]
            )
        return np.stack(ranks, axis=1), np.column_stack(features)


def labels(queries, ranks):
    gold = np.array([q.source if q.answerable else -2 for q in queries])
    return ranks == gold[:, None, None]


def fit_gate(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)


def threshold(scores, coverage=0.25):
    """Fixed review budget, including ties at the cutoff."""
    if not 0 < coverage <= 1 or len(scores) == 0:
        raise ValueError("Invalid budget or empty calibration set")
    return float(np.sort(scores)[-int(np.ceil(len(scores) * coverage))])
