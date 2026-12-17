import numpy as np

from long_memory.data import topic_embeddings
from long_memory.retrieval import (chunk_history, lastn_context,
                                   mmr_select, retrieval_context,
                                   topk_select)


def _emb():
    return topic_embeddings(np.random.default_rng(3))


def test_lastn_returns_most_recent():
    history = np.arange(100)
    assert list(lastn_context(history, 5)) == [95, 96, 97, 98, 99]
    assert len(lastn_context(history, 500)) == 100


def test_chunking_covers_history():
    emb = _emb()
    history = np.random.default_rng(0).integers(0, 16, size=95)
    chunk_embs, chunks = chunk_history(history, emb, chunk_size=10)
    assert len(chunks) == 10
    assert sum(len(c) for c in chunks) == 95
    assert np.allclose(np.linalg.norm(chunk_embs, axis=1), 1.0)


def test_mmr_lambda_one_equals_topk():
    emb = _emb()
    history = np.random.default_rng(1).integers(0, 16, size=200)
    chunk_embs, _ = chunk_history(history, emb)
    assert set(mmr_select(chunk_embs, emb[4], 5, lam=1.0)) == \
        set(topk_select(chunk_embs, emb[4], 5))


def test_mmr_more_diverse_than_topk():
    # hand-built chunk embeddings: five near-copies of a highly relevant
    # chunk, plus moderately relevant chunks pointing in other directions
    rng = np.random.default_rng(11)
    dim = 24
    query = np.zeros(dim); query[0] = 1.0
    near = np.zeros(dim); near[0] = 0.95; near[1] = np.sqrt(1 - 0.95 ** 2)
    chunk_embs = [near + rng.normal(scale=0.01, size=dim) for _ in range(5)]
    for axis in range(2, 6):
        v = np.zeros(dim); v[0] = 0.6; v[axis] = 0.8
        chunk_embs.append(v)
    chunk_embs = np.stack(chunk_embs)
    chunk_embs /= np.linalg.norm(chunk_embs, axis=1, keepdims=True)
    topk = topk_select(chunk_embs, query, 5)
    mmr = mmr_select(chunk_embs, query, 5, lam=0.5)

    def mean_pairwise(sel):
        sims = [float(chunk_embs[i] @ chunk_embs[j])
                for a, i in enumerate(sel) for j in sel[a + 1:]]
        return float(np.mean(sims))

    assert mean_pairwise(mmr) < mean_pairwise(topk)


def test_retrieval_finds_old_interest_lastn_misses():
    emb = _emb()
    # seasonal topic 9 appears only in the first 30 events
    history = np.concatenate([np.full(30, 9),
                              np.random.default_rng(2).integers(0, 8, 470)])
    lastn = lastn_context(history, 50)
    assert 9 not in lastn
    context, scanned = retrieval_context(history, emb, 9, k_chunks=3)
    assert 9 in context
    assert scanned == 50  # 500 events / chunk size 10
    assert len(context) == 30


def test_retrieval_context_size_matches_budget():
    emb = _emb()
    history = np.random.default_rng(4).integers(0, 16, size=1000)
    context, _ = retrieval_context(history, emb, 2, k_chunks=10, lam=0.7)
    assert len(context) == 100
