"""Assignment figures from measured records; no external benchmark framework."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .analysis import aggregate, pareto

LABELS = {"exact": "Exact", "hnsw": "HNSW", "ivf_flat": "IVF-Flat", "ivf_pq": "IVF-PQ"}
COLORS = {"exact": "#374151", "hnsw": "#2563eb", "ivf_flat": "#d97706", "ivf_pq": "#059669"}


def figures(rows, summary, directory):
    directory.mkdir(parents=True, exist_ok=True)
    mode = summary["profile"]["mode"].upper()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    for name in ("sift", "glove"):
        fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
        subset = [r for r in rows if r["dataset"] == name and r["split"] == "final" and not r["batch"]]
        for kind in LABELS:
            points = aggregate([r for r in subset if r["kind"] == kind])
            frontier = sorted(pareto(points), key=lambda r: r["recall"])
            ax.scatter([r["recall"] for r in points], [r["qps"] for r in points], s=12, alpha=0.25, color=COLORS[kind])
            ax.plot([r["recall"] for r in frontier], [r["qps"] for r in frontier], "o-",
                    label=LABELS[kind], color=COLORS[kind], markersize=4)
        ax.set(xlabel="Tie-aware recall@10", ylabel="Queries / second (log scale)",
               title=f"{name.upper()} — {mode}: held-out measured trade-offs", yscale="log", xlim=(0, 1.02))
        ax.legend(ncol=4, fontsize=8)
        ax.grid(alpha=0.2)
        fig.savefig(directory / f"{name}_tradeoff.png", dpi=180)
        plt.close(fig)
    difficulty = summary["difficulty"]
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained")
    for kind, recalls in difficulty["recalls"].items():
        ax.plot(range(1, 5), [np.nan if x is None else x for x in recalls], "o-", label=LABELS[kind], color=COLORS[kind])
    ax.set(xticks=range(1, 5), xlabel="Relative-contrast bin (1 = hardest)", ylabel="Recall@10", ylim=(0, 1.02),
           title=f"GloVe query difficulty — {mode}")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.savefig(directory / "query_difficulty.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    for kind in ("hnsw", "ivf_flat"):
        points = []
        for ratio in (1, 4, 16, 64):
            selected = [r for r in rows if r["experiment"] == "imbalance" and r["dataset"] == f"clusters-{ratio}"
                        and r["split"] == "final" and r["kind"] == kind]
            points.append(aggregate(selected)[0])
        for ax, metric in zip(axes, ("recall", "qps")):
            ax.plot(range(4), [r[metric] for r in points], "o-", label=LABELS[kind], color=COLORS[kind])
            ax.set(xticks=range(4), xticklabels=[1, 4, 16, 64], xlabel="Dominant-cluster weight ratio")
            ax.grid(alpha=0.2)
    axes[0].set(ylabel="Recall@10", ylim=(0, 1.02))
    axes[1].set(ylabel="Queries / second", yscale="log")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Cluster imbalance, control-selected fixed search effort — {mode}")
    fig.savefig(directory / "cluster_imbalance.png", dpi=180)
    plt.close(fig)
