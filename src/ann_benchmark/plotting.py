"""Assignment figures from measured records; no external benchmark framework."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .analysis import aggregate, pareto
import json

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
        ax.legend(ncol=4, fontsize=8, loc="lower left")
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
    groups, _ = imbalance_groups(rows, summary)
    for kind in ("hnsw", "ivf_flat"):
        points = []
        for ratio in (1, 4, 16, 64):
            selected = [r for r in rows if r["experiment"] == "imbalance" and r["dataset"] == f"clusters-{ratio}"
                        and r["split"] == "final" and r["kind"] == kind]
            points.append(aggregate(selected)[0])
        for ax, metric in zip(axes, ("recall", "qps")):
            if metric == "qps":
                ranges = [[r["qps"] for r in rows if r["experiment"] == "imbalance"
                           and r["dataset"] == f"clusters-{ratio}" and r["split"] == "final"
                           and r["kind"] == kind] for ratio in (1, 4, 16, 64)]
                medians = np.asarray([r[metric] for r in points])
                ax.errorbar(range(4), medians,
                            yerr=[medians - np.min(ranges, axis=1), np.max(ranges, axis=1) - medians],
                            fmt="o-", capsize=3, label=LABELS[kind], color=COLORS[kind])
            else:
                ax.plot(range(4), [r[metric] for r in points], "o-", label=LABELS[kind] + " overall", color=COLORS[kind])
                ax.plot(range(4), [groups[kind][r]["dominant"] for r in (1, 4, 16, 64)],
                        "s--", label=LABELS[kind] + " dominant", color=COLORS[kind], markersize=4)
            ax.set(xticks=range(4), xticklabels=[1, 4, 16, 64], xlabel="Dominant-cluster weight ratio")
            ax.grid(alpha=0.2)
    recalls = [v["dominant"] for by_ratio in groups.values() for v in by_ratio.values()]
    recalls += [r["recall"] for r in rows if r["experiment"] == "imbalance" and r["split"] == "final"]
    lower = max(0, min(recalls) - 0.04)
    axes[0].set(ylabel="Recall@10 (zoomed)", ylim=(lower, min(1.005, max(recalls) + 0.005)))
    axes[1].set(ylabel="Queries / second", yscale="log")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Cluster imbalance, control-selected fixed search effort — {mode}")
    fig.savefig(directory / "cluster_imbalance.png", dpi=180)
    plt.close(fig)


def imbalance_groups(rows, summary):
    count = summary["profile"]["synthetic_queries"]
    labels = np.arange(count) % 32
    np.random.default_rng(summary["profile"]["seed"] + 3).shuffle(labels)
    groups = {"dominant": labels == 0, "other": labels != 0}
    result = {}
    for kind in ("hnsw", "ivf_flat"):
        result[kind] = {}
        for ratio in (1, 4, 16, 64):
            records = [r for r in rows if r["dataset"] == f"clusters-{ratio}"
                       and r["kind"] == kind and r["split"] == "final"]
            scores = [np.asarray(json.loads(r["scores_json"])) for r in records]
            if not scores or any(s.shape != (count,) for s in scores):
                raise ValueError("Incomplete synthetic per-query scores")
            if any(not np.array_equal(scores[0], s) for s in scores[1:]):
                raise ValueError("Synthetic search repetitions disagree on query recall")
            result[kind][ratio] = {name: float(scores[0][mask].mean()) for name, mask in groups.items()}
    return result, {name: int(mask.sum()) for name, mask in groups.items()}
