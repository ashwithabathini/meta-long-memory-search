"""Synthetic long user-history generation.

ALL DATA IN THIS PROJECT IS SYNTHETIC. No real user data is used anywhere.
The generator plants the exact structure Meta's post describes: stable
long-term interests, a seasonal interest that appears in bursts separated by
long gaps, and a drifting recent interest. A short recent window (LastN)
therefore misses the seasonal interest most of the time, while the full
history contains it. That planted structure is what the retrieval methods
are tested against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_TOPICS = 16
EMB_DIM = 24


def topic_embeddings(rng: np.random.Generator, n_topics: int = N_TOPICS,
                     dim: int = EMB_DIM) -> np.ndarray:
    """Random unit-norm topic embeddings (synthetic stand-in for learned ones)."""
    emb = rng.normal(size=(n_topics, dim))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb


@dataclass
class User:
    long_term: np.ndarray      # topic ids of stable interests
    long_term_w: np.ndarray    # weights over long_term
    seasonal: int              # topic id of the burst/seasonal interest
    history: np.ndarray        # topic id per event, oldest first
    drift_at_end: int          # drifting-interest topic at the end of history


def generate_user(rng: np.random.Generator, history_len: int,
                  n_topics: int = N_TOPICS) -> User:
    topics = rng.permutation(n_topics)
    long_term = topics[:3]
    long_term_w = np.array([0.5, 0.3, 0.2])
    seasonal = int(topics[3])
    # per-user seasonal cycle: random phase and period, so whether a burst
    # happens to sit near the end of the history varies across users instead
    # of being an artifact of the history length
    period = int(rng.integers(150, 211))
    burst = 30
    phase = int(rng.integers(period))

    history = np.empty(history_len, dtype=int)
    drift = int(rng.integers(n_topics))
    for t in range(history_len):
        if t > 0 and t % 60 == 0:
            drift = int(rng.integers(n_topics))
        seasonal_active = ((t + phase) % period) < burst
        r = rng.random()
        if r < 0.10:  # noise
            history[t] = int(rng.integers(n_topics))
        elif seasonal_active and r < 0.35:
            history[t] = seasonal
        elif r < 0.65:
            history[t] = drift
        else:
            history[t] = int(rng.choice(long_term, p=long_term_w))
    return User(long_term=long_term, long_term_w=long_term_w,
                seasonal=seasonal, history=history, drift_at_end=drift)


def click_probability(user: User, query_topic: int, emb: np.ndarray) -> float:
    """True (latent) click probability for an ad of `query_topic`.

    The seasonal interest keeps its high affinity even when it has not
    appeared recently -- that is the long-memory signal LastN cannot see.
    """
    logit = -2.2
    if query_topic == user.seasonal:
        logit += 4.4
    if query_topic in user.long_term:
        w = user.long_term_w[list(user.long_term).index(query_topic)]
        logit += 2.0 + 2.0 * w
    if query_topic == user.drift_at_end:
        logit += 3.0
    interest_embs = emb[np.append(user.long_term, user.seasonal)]
    logit += 1.2 * float(np.max(interest_embs @ emb[query_topic]))
    return 1.0 / (1.0 + np.exp(-logit))


@dataclass
class Request:
    user_idx: int
    query_topic: int
    kind: str  # "seasonal" | "long_term" | "recent" | "other"
    label: int


def generate_requests(rng: np.random.Generator, users: list[User],
                      emb: np.ndarray, per_user: int = 12,
                      seasonal_share: float = 0.25) -> list[Request]:
    """Held-out ad requests issued at the end of each user's history."""
    reqs: list[Request] = []
    for i, user in enumerate(users):
        others = [t for t in range(emb.shape[0])
                  if t not in user.long_term and t != user.seasonal
                  and t != user.drift_at_end]
        for _ in range(per_user):
            r = rng.random()
            if r < seasonal_share:
                q, kind = user.seasonal, "seasonal"
            elif r < seasonal_share + 0.30:
                q = int(rng.choice(user.long_term, p=user.long_term_w))
                kind = "long_term"
            elif r < seasonal_share + 0.55:
                q, kind = user.drift_at_end, "recent"
            else:
                q, kind = int(rng.choice(others)), "other"
            p = click_probability(user, q, emb)
            reqs.append(Request(i, q, kind, int(rng.random() < p)))
    return reqs


def generate_dataset(seed: int, n_users: int, history_len: int,
                     per_user: int = 12, seasonal_share: float = 0.25):
    """Returns (embeddings, users, requests). Fully synthetic, seeded."""
    rng = np.random.default_rng(seed)
    emb = topic_embeddings(rng)
    users = [generate_user(rng, history_len) for _ in range(n_users)]
    reqs = generate_requests(rng, users, emb, per_user, seasonal_share)
    return emb, users, reqs
