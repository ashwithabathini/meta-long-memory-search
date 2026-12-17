"""A small ranker over context features, plus AUC.

The same model class is used for every method; what changes is which
history the model may read. Each context block contributes three features
for a request: log1p(count of query-topic events in the block), the
query-topic match rate, and cosine similarity between the block centroid
and the query embedding. Retrieval methods use Meta's augmentation pattern:
a fixed recent block (last 20 events) plus a retrieved block, so retrieval
adds long-memory features alongside recency features instead of replacing
them. Logistic regression is fit by plain gradient descent (numpy only) on
training users and evaluated on held-out users.
"""

from __future__ import annotations

import numpy as np


def block_features(context: np.ndarray, query_topic: int,
                   emb: np.ndarray) -> np.ndarray:
    if len(context) == 0:
        return np.zeros(3)
    matches = int(np.sum(context == query_topic))
    match_rate = matches / len(context)
    centroid = emb[context].mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    sim = float(centroid @ emb[query_topic])
    return np.array([np.log1p(matches), match_rate, sim])


def context_features(blocks: list[np.ndarray], query_topic: int,
                     emb: np.ndarray) -> np.ndarray:
    """Concatenated block features (one block for LastN/full, two for
    retrieval-augmented)."""
    return np.concatenate([block_features(b, query_topic, emb)
                           for b in blocks])


def fit_logistic(X: np.ndarray, y: np.ndarray, lr: float = 0.5,
                 epochs: int = 300, l2: float = 1e-3):
    """Returns (weights, bias, mean, std) with feature standardization."""
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
    Xs = (X - mean) / std
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-(Xs @ w + b)))
        err = p - y
        w -= lr * (Xs.T @ err / len(y) + l2 * w)
        b -= lr * err.mean()
    return w, b, mean, std


def predict_scores(model, X: np.ndarray) -> np.ndarray:
    w, b, mean, std = model
    return ((X - mean) / std) @ w + b


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney), ties handled by average ranks."""
    y = np.asarray(y)
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    all_scores = np.concatenate([pos, neg])
    order = np.argsort(all_scores, kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    sorted_scores = all_scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    rank_pos = ranks[:len(pos)].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))
