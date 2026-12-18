# Long Memory Search, tiny rebuild

A small, honest rebuild of the mechanism in Meta's engineering post
**"Meta Long Memory Search Modeling: How Meta Is Scaling Extended History
Context for Ads Recommendation Modeling"** (Engineering at Meta, Dec 4, 2026,
by Xiaoyu Chen, Ruichen Wang, Xiao Yang, Pan Chen, Matt Iannone, and Min Yun):
https://engineering.fb.com/2026/12/04/ml-applications/meta-long-memory-search/

**Everything in this repo is synthetic.** No real user data, no Meta system,
no production measurement. The numbers below come from the simulation in
this repo and describe only that simulation.

Built by Ashwitha Bathini. Collaborator: Shajahan Mohammed — engineering
review and validation (code and architecture review, tests and
reproducibility checks).

## The problem in the original post

Ads ranking models can only use as much user history as they can afford to
read. The default, **LastN**, keeps only the last N events or days. It is
simple and filters noise, but it discards older signals (seasonal shopping,
long consideration cycles) and applies the same cutoff to everyone. Scaling
history naively runs into three problems Meta names: most of a full history
is irrelevant and dilutes the useful parts; storing/serving/processing cost
grows linearly to quadratically with history length; and models trained on
recent windows forget older patterns (catastrophic forgetting).

Meta's answer is to treat history scaling as a **retrieval problem**, mapped
onto the four parts of a RAG pipeline:

- **Query** — each ad request encodes recency, cohort, ad category, topics.
- **Index** — a person's history is chunked into retrievable units (weekly
  units, one data source per unit).
- **Retrieval** — a model scores units against the query and selects a
  compact set of relevant, non-redundant signals, using **Maximal Marginal
  Relevance (MMR)** to balance relevance against diversity, because recent
  behavior repeats itself and pure top-k matches crowd out older signals.
- **Augmentation** — retrieved units feed the ranker as embeddings, or are
  replayed as older training examples to counter forgetting.

Infrastructure levers (weekly chunking, quantized representations,
nearest-neighbor search over a vector index, asynchronous index preparation)
keep retrieval inside the ranking latency budget.

Meta reports, from production since 2025: a **1% click-through-rate lift**
on Facebook Feed and Reels, a **1.2% conversion-rate lift**, and **5–10x
better compute efficiency / modeling ROI than linear history scaling**.
Those are Meta's production A/B results. This rebuild does not reproduce
them and does not claim to; it tests whether the *mechanism* behaves the
way the post describes, at toy scale, on synthetic data.

## What this tiny version does

Synthetic users each have three stable long-term interests, one **seasonal
interest** that appears in bursts separated by gaps of 100+ events, and a
drifting recent interest. The seasonal interest keeps a high true click
probability even when it has not appeared recently — exactly the signal a
short recent window cannot see. Held-out ad requests ask the model to
predict clicks from whatever slice of history a method is allowed to read.

Methods compared, all feeding the same logistic-ranker class. Each context
block contributes three features per request: log1p(count of query-topic
events in the block), query-topic match rate, and cosine similarity
between the block centroid and the query embedding. Retrieval follows
Meta's augmentation pattern: a fixed recent block (last 20 events) plus a
retrieved block, with total events read matched to the LastN budget.

- **LastN** — read only the last N events.
- **Full history** — read everything (the linear-scaling ceiling).
- **Retrieval top-k** — chunk history into 10-event units, embed each chunk,
  take the k chunks most similar to the request, plus the recent block.
- **Retrieval MMR** — same, but each next chunk is scored
  `lambda * relevance - (1 - lambda) * similarity to already-selected`,
  for lambda in {0.5, 0.7, 0.9} (lambda = 1 is top-k).
- **Pure retrieval (ablation)** — retrieved block only, no recent block,
  at budget 100, to show what augmentation adds.

Sweep: history lengths {200, 500, 1000, 2000} events; context budgets
{20, 50, 100, 200} events read per request, matched across LastN and
retrieval; 3 seeds, 300 train / 300 test users, 12 requests per user.
Metrics: overall AUC; AUC on seasonal-vs-other requests (recognizing a
returning interest against irrelevant topics); AUC on recent-interest
requests; events read per request (ranker compute proxy); chunks scanned
by retrieval (index cost, reported separately); and seasonal recall — the
share of seasonal requests whose read context contains at least one
seasonal event.

## Results (from `python run_experiment.py`, synthetic data)

Mean ± sd across 3 seeds. Full sweep in `results/sweep.csv`; chart in
`results/auc_vs_events_read.svg` (the run also writes a PNG version).

| History | Method (budget) | AUC | Seasonal-vs-other AUC | Seasonal recall | Events read |
|---|---|---|---|---|---|
| 200 | Full | 0.7083 ± 0.0021 | 0.7809 | 1.000 | 200 |
| 200 | LastN (50) | 0.6930 ± 0.0020 | 0.6578 | 0.624 | 50 |
| 200 | Retrieval MMR 0.7 (50) | 0.7399 ± 0.0113 | 0.8472 | 0.999 | 50 |
| 500 | Full | 0.7272 ± 0.0050 | 0.7168 | 1.000 | 500 |
| 500 | LastN (50) | 0.6955 ± 0.0038 | 0.6644 | 0.617 | 50 |
| 500 | Retrieval MMR 0.7 (50) | 0.7361 ± 0.0090 | 0.8060 | 1.000 | 50 |
| 1000 | Full | 0.7438 ± 0.0089 | 0.7856 | 1.000 | 1000 |
| 1000 | LastN (50) | 0.7021 ± 0.0152 | 0.6963 | 0.650 | 50 |
| 1000 | Retrieval top-k (200) | 0.7416 ± 0.0074 | 0.7686 | 1.000 | 200 |
| 2000 | Full | 0.7587 ± 0.0035 | 0.8543 | 1.000 | 2000 |
| 2000 | LastN (50) | 0.6970 ± 0.0046 | 0.6775 | 0.637 | 50 |
| 2000 | Retrieval top-k (200) | 0.7416 ± 0.0022 | 0.7796 | 1.000 | 200 |

What the sweep shows (all statements are about this simulation):

- **Retrieval beats LastN at every matched budget and history length.**
  LastN-50 sees a seasonal event in only 62–65% of seasonal requests;
  retrieval sees one in ~100% at the same 50-event budget, because it
  searches the whole history instead of only the recent window.
- **Against full history, the trade-off flips with history length.** At
  200–500 events, retrieval at budget 50 *exceeds* full-history AUC
  (0.7399 vs 0.7083 at H=200): reading everything dilutes the match-rate
  and centroid features, which is the dilution problem Meta describes.
  At 1000–2000 events, full history leads, but retrieval at budget 200
  stays within 0.002–0.017 AUC of it while reading 5–10x fewer events
  (0.7416 vs 0.7587 at H=2000, 200 vs 2000 events). Retrieval also scans
  one embedding per chunk (200 dot products at H=2000); that index cost
  is reported in the sweep, not hidden.
- **MMR vs top-k depends on the regime.** Overall AUC is nearly identical.
  On seasonal-vs-other AUC at long histories and small budgets, MMR with
  lambda=0.5 is clearly ahead (H=2000, budget 50: 0.7244 ± 0.0054 vs
  top-k 0.6747 ± 0.0072), because diverse selection stops near-duplicate
  recent chunks from crowding out the old seasonal burst. At H=200 top-k
  is slightly ahead on the same metric (0.8593 vs 0.8330). There is no
  single best lambda across the sweep.
- **Augmentation matters more than the selection rule.** Pure retrieval
  (no recent block) at budget 100 scores 0.6340–0.7185 AUC across history
  lengths, well below the augmented version at the same budget
  (0.7149–0.7384). Keeping recency features and adding retrieved ones —
  Meta's design — beats replacing recency with retrieval.
- **Recency is mostly preserved, with a small-budget cost.** At budget
  200, retrieval's recent-request AUC matches LastN-200 (0.6027 vs 0.6165
  at H=2000). At budget 50 the recent block is only 20 of the 50 events,
  so recent AUC trails LastN-50 at shorter histories (0.4778 vs 0.5673
  at H=200) while overall AUC still leads.

## Honest limits

- The data is synthetic and the seasonal structure is planted, so the
  direction of the effect is partly built in. What the run actually
  measures is the *size* of the LastN-vs-retrieval gap, how it grows with
  history length, what MMR adds over top-k, and the compute/quality
  trade-off curve. Those magnitudes are properties of this simulation, not
  of Meta's system.
- Meta's reported 1% CTR / 1.2% CVR lifts and 5–10x efficiency are
  production results on real traffic. Nothing here validates or refutes
  them; AUC on synthetic requests is not CTR.
- "Events read" is a proxy for ranker compute. Retrieval also scans one
  embedding per chunk; that index cost is reported separately
  (`chunks_scanned`) rather than hidden. Real systems use ANN indexes, so
  scan cost grows sub-linearly; this toy scans every chunk.
- The ranker is a 3-feature logistic regression, not a sequence model or
  GEM. Topic embeddings are random vectors, not learned. Chunk embeddings
  are mean-pooled topic vectors, not trained representations.
- The training-data replay application (countering catastrophic forgetting)
  is described in the post but not rebuilt here; this rebuild covers the
  inference-time retrieval mechanism only.
- MMR's benefit depends on redundancy in the history. In this simulation
  recent behavior repeats (drift topic + long-term topics dominate), which
  is the condition Meta cites for MMR; with less redundant histories the
  top-k/MMR gap would shrink.

## Run it

```
pip install -r requirements.txt
python -m pytest tests/ -q
python run_experiment.py
```

Runs in a few minutes on CPU. No downloads beyond the listed packages.
