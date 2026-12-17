"""Parameter sweep: LastN vs full history vs retrieval (top-k and MMR).

All data is synthetic (see data.py). For each history length and context
budget we train the same logistic ranker on training users and evaluate on
held-out users. Retrieval follows Meta's augmentation pattern: a fixed
recent block (last 20 events) plus a retrieved block, with the total events
read matched to the LastN budget. A pure-retrieval ablation (no recent
block) is included at one budget to show what augmentation adds.

Reported per configuration:
- overall AUC
- AUC on seasonal-vs-other requests (recognizing a returning interest
  against irrelevant topics -- the long-memory task)
- AUC on recent-interest requests (retrieval should not hurt recency)
- events the ranker reads per request (compute proxy) and chunks scanned
  by retrieval (index cost, reported separately)
- seasonal recall: share of seasonal requests whose read context contains
  at least one seasonal event
"""

from __future__ import annotations

import numpy as np

from .data import generate_dataset
from .model import auc, context_features, fit_logistic, predict_scores
from .retrieval import (chunk_history, full_context, lastn_context,
                        retrieval_context_from_chunks)

HISTORY_LENGTHS = [200, 500, 1000, 2000]
BUDGETS = [20, 50, 100, 200]          # total ranker events read per request
MMR_LAMBDAS = [0.5, 0.7, 0.9]
CHUNK_SIZE = 10
RECENT_BLOCK = 20


def _build_xy(emb, users, reqs, method_fn):
    X, y, kinds, events_read, chunks_scanned, recall_hits = [], [], [], [], [], []
    for r in reqs:
        user = users[r.user_idx]
        blocks, scanned = method_fn(user, r)
        X.append(context_features(blocks, r.query_topic, emb))
        y.append(r.label)
        kinds.append(r.kind)
        read = sum(len(b) for b in blocks)
        events_read.append(read)
        chunks_scanned.append(scanned)
        if r.kind == "seasonal":
            seen = np.concatenate(blocks) if blocks else np.array([])
            recall_hits.append(float(np.any(seen == r.query_topic)))
    return (np.array(X), np.array(y), np.array(kinds),
            float(np.mean(events_read)), float(np.mean(chunks_scanned)),
            float(np.mean(recall_hits)) if recall_hits else float("nan"))


def evaluate_method(emb, train_users, train_reqs, test_users, test_reqs,
                    method_fn):
    Xtr, ytr, *_ = _build_xy(emb, train_users, train_reqs, method_fn)
    Xte, yte, kinds, ev, scanned, recall = _build_xy(
        emb, test_users, test_reqs, method_fn)
    model = fit_logistic(Xtr, ytr)
    scores = predict_scores(model, Xte)
    seas_vs_other = np.isin(kinds, ["seasonal", "other"])
    return {
        "auc": auc(scores, yte),
        "auc_seasonal_vs_other": auc(scores[seas_vs_other],
                                     yte[seas_vs_other]),
        "auc_recent": auc(scores[kinds == "recent"], yte[kinds == "recent"]),
        "events_read": ev,
        "chunks_scanned": scanned,
        "seasonal_recall": recall,
    }


def run_sweep(seeds=(20261217, 7, 42), n_train=300, n_test=300,
              history_lengths=HISTORY_LENGTHS, budgets=BUDGETS,
              mmr_lambdas=MMR_LAMBDAS, seasonal_share=0.25):
    rows = []
    for seed in seeds:
        for H in history_lengths:
            # one dataset split into train/test users so both share the
            # same embedding space
            emb, users, reqs = generate_dataset(
                seed, n_train + n_test, H, seasonal_share=seasonal_share)
            tr_users, te_users = users[:n_train], users[n_train:]
            tr_reqs = [r for r in reqs if r.user_idx < n_train]
            te_reqs = [type(r)(r.user_idx - n_train, r.query_topic, r.kind,
                               r.label)
                       for r in reqs if r.user_idx >= n_train]

            # index each user's history once (Meta's async preparation
            # step); selections cached per (user, query topic, k, lambda)
            index = {id(u): chunk_history(u.history, emb, CHUNK_SIZE)
                     for u in tr_users + te_users}
            sel_cache: dict = {}

            def retrieved(u, r, k, lam):
                key = (id(u), r.query_topic, k, lam)
                if key not in sel_cache:
                    chunk_embs, chunks = index[id(u)]
                    sel_cache[key] = retrieval_context_from_chunks(
                        chunk_embs, chunks, emb, r.query_topic, k, lam)
                return sel_cache[key]

            def add(method, budget, fn):
                res = evaluate_method(emb, tr_users, tr_reqs,
                                      te_users, te_reqs, fn)
                rows.append({"seed": seed, "history_len": H,
                             "method": method, "budget": budget, **res})

            add("full", H, lambda u, r: ([full_context(u.history)], 0))
            for B in budgets:
                add("lastn", B,
                    lambda u, r, B=B: ([lastn_context(u.history, B)], 0))
            for B in budgets:
                if B <= RECENT_BLOCK:
                    continue
                k = max(1, (B - RECENT_BLOCK) // CHUNK_SIZE)

                def augmented(u, r, k=k, lam=1.0):
                    ctx, scanned = retrieved(u, r, k, lam)
                    return [lastn_context(u.history, RECENT_BLOCK), ctx], scanned

                add("retrieval_topk", B,
                    lambda u, r, k=k: augmented(u, r, k, 1.0))
                for lam in mmr_lambdas:
                    add(f"retrieval_mmr{lam}", B,
                        lambda u, r, k=k, lam=lam: augmented(u, r, k, lam))
            # ablation: pure retrieval, no recent block, at budget 100
            add("retrieval_pure_topk", 100,
                lambda u, r: ([retrieved(u, r, 10, 1.0)[0]],
                              retrieved(u, r, 10, 1.0)[1]))
    return rows


def summarize(rows):
    """Mean +/- sd across seeds per (history_len, method, budget)."""
    keys = sorted({(r["history_len"], r["method"], r["budget"]) for r in rows})
    out = []
    for H, method, budget in keys:
        sel = [r for r in rows if (r["history_len"], r["method"],
                                   r["budget"]) == (H, method, budget)]
        entry = {"history_len": H, "method": method, "budget": budget,
                 "n_seeds": len(sel)}
        for metric in ("auc", "auc_seasonal_vs_other", "auc_recent",
                       "events_read", "chunks_scanned", "seasonal_recall"):
            vals = np.array([r[metric] for r in sel], dtype=float)
            entry[metric] = float(np.nanmean(vals))
            entry[metric + "_sd"] = float(np.nanstd(vals))
        out.append(entry)
    return out
