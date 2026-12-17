"""Run the sweep and write results/summary.json, results/sweep.csv, chart.

Usage: python run_experiment.py
All data is synthetic; every number printed comes from this run.
"""

import csv
import json
from pathlib import Path

from long_memory.experiment import run_sweep, summarize

RESULTS = Path(__file__).parent / "results"


def main():
    rows = run_sweep()
    summary = summarize(rows)
    RESULTS.mkdir(exist_ok=True)

    (RESULTS / "summary.json").write_text(json.dumps(
        {"note": "Synthetic data only. Numbers from this run.",
         "summary": summary}, indent=2))

    fields = ["history_len", "method", "budget", "n_seeds", "auc", "auc_sd",
              "auc_seasonal_vs_other", "auc_seasonal_vs_other_sd",
              "auc_recent", "events_read", "chunks_scanned",
              "seasonal_recall"]
    with open(RESULTS / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s in summary:
            w.writerow({k: (round(s[k], 4) if isinstance(s[k], float)
                            else s[k]) for k in fields})

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, metric, title in [
                (axes[0], "auc", "Overall AUC vs events read"),
                (axes[1], "auc_seasonal_vs_other",
                 "Seasonal-vs-other AUC vs events read")]:
            for H in sorted({s["history_len"] for s in summary}):
                for method, style in [("lastn", "--"),
                                      ("retrieval_mmr0.7", "-")]:
                    pts = sorted(
                        [s for s in summary if s["history_len"] == H
                         and s["method"] == method],
                        key=lambda s: s["events_read"])
                    ax.plot([p["events_read"] for p in pts],
                            [p[metric] for p in pts], style, marker="o",
                            label=f"H={H} {method}")
                full = [s for s in summary if s["history_len"] == H
                        and s["method"] == "full"][0]
                ax.plot([full["events_read"]], [full[metric]], "s",
                        label=f"H={H} full")
            ax.set_xscale("log")
            ax.set_xlabel("events read per request (ranker compute proxy)")
            ax.set_title(title)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("AUC (synthetic held-out requests)")
        axes[1].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(RESULTS / "auc_vs_events_read.png", dpi=150)
        fig.savefig(RESULTS / "auc_vs_events_read.svg")
        print("chart: results/auc_vs_events_read.png (+ .svg)")
    except ImportError:
        print("matplotlib not installed; chart skipped")

    print(f"{'H':>5} {'method':<22} {'budget':>6} {'AUC':>7} "
          f"{'AUC-svo':>8} {'AUC-rec':>8} {'events':>7} {'recall':>7}")
    for s in summary:
        print(f"{s['history_len']:>5} {s['method']:<22} {s['budget']:>6} "
              f"{s['auc']:>7.4f} {s['auc_seasonal_vs_other']:>8.4f} "
              f"{s['auc_recent']:>8.4f} {s['events_read']:>7.1f} "
              f"{s['seasonal_recall']:>7.3f}")


if __name__ == "__main__":
    main()
