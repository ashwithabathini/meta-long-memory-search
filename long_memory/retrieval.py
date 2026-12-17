"""Context builders: LastN, full history, top-k retrieval, MMR retrieval.

Mirrors the mechanism in Meta's post at toy scale:
- LastN keeps only the last N events (the baseline Meta describes).
- Retrieval chunks history into fixed-size units (Meta uses weekly units),
  embeds each chunk, scores chunks against the request (query), and selects
  a small set. Pure top-k selects by relevance only; MMR (Maximal Marginal
  Relevance) penalizes candidates similar to ones already selected, which is
  the relevance/diversity balance Meta describes.
"""

from __future__ import annotations

import numpy as np

CHUNK_SIZE = 10  # events per retrievable unit (weekly-unit analogue)


def lastn_context(history: np.ndarray, n: int) -> np.ndarray:
    return history[-n:] if n < len(history) else history


def full_context(history: np.ndarray) -> np.ndarray:
    return history


def chunk_history(history: np.ndarray, emb: np.ndarray,
                  chunk_size: int = CHUNK_SIZE):
    """Split history into consecutive chunks; return (chunk_embs, chunks)."""
    chunks = [history[i:i + chunk_size]
              for i in range(0, len(history), chunk_size)]
    chunk_embs = np.stack([emb[c].mean(axis=0) for c in chunks])
    chunk_embs /= np.linalg.norm(chunk_embs, axis=1, keepdims=True)
    return chunk_embs, chunks


def topk_select(chunk_embs: np.ndarray, query_emb: np.ndarray,
                k: int) -> list[int]:
    rel = chunk_embs @ query_emb
    return list(np.argsort(-rel)[:k])


def mmr_select(chunk_embs: np.ndarray, query_emb: np.ndarray, k: int,
               lam: float = 0.7) -> list[int]:
    """MMR: score = lam * relevance - (1 - lam) * max similarity to selected.

    lam=1.0 reduces exactly to top-k relevance selection. Vectorized: the
    redundancy term (max similarity to the selected set) is maintained as
    an array and updated with one matrix-vector product per pick.
    """
    rel = chunk_embs @ query_emb
    redundancy = np.zeros(len(chunk_embs))
    selected: list[int] = []
    available = np.ones(len(chunk_embs), dtype=bool)
    for _ in range(min(k, len(chunk_embs))):
        scores = lam * rel - (1.0 - lam) * redundancy
        scores[~available] = -np.inf
        best = int(np.argmax(scores))
        selected.append(best)
        available[best] = False
        redundancy = np.maximum(redundancy, chunk_embs @ chunk_embs[best])
    return selected


def retrieval_context_from_chunks(chunk_embs: np.ndarray, chunks: list,
                                  emb: np.ndarray, query_topic: int,
                                  k_chunks: int, lam: float = 1.0):
    """Selection step given precomputed chunk embeddings (the index)."""
    if lam >= 1.0:
        sel = topk_select(chunk_embs, emb[query_topic], k_chunks)
    else:
        sel = mmr_select(chunk_embs, emb[query_topic], k_chunks, lam)
    context = np.concatenate([chunks[i] for i in sorted(sel)])
    return context, len(chunks)


def retrieval_context(history: np.ndarray, emb: np.ndarray, query_topic: int,
                      k_chunks: int, lam: float = 1.0,
                      chunk_size: int = CHUNK_SIZE):
    """Returns (context_events, n_chunks_scanned).

    n_chunks_scanned is the retrieval index cost (one dot product per chunk),
    reported separately from the events the ranker actually reads.
    """
    chunk_embs, chunks = chunk_history(history, emb, chunk_size)
    return retrieval_context_from_chunks(chunk_embs, chunks, emb,
                                         query_topic, k_chunks, lam)
