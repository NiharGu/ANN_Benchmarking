"""Publication figures from held-out measurements; styles survive overlap/grayscale."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
from .analysis import aggregate, pareto

LABELS = {"exact": "Exact", "hnsw": "HNSW", "ivf_flat": "IVF-Flat", "ivf_pq": "IVF-PQ"}
COLORS = {"exact": "#30343b", "hnsw": "#1665ad", "ivf_flat": "#d47500", "ivf_pq": "#138568"}
STYLES = {"hnsw": dict(marker="o", linestyle="-"),
          "ivf_flat": dict(marker="s", linestyle="--"),
          "ivf_pq": dict(marker="^", linestyle="-.")}


def series(ax, x, y, kind, **kwargs):
    return ax.plot(x, y, color=COLORS[kind], **STYLES[kind], linewidth=2.2 if kind == "hnsw" else 1.5,
                   markersize={"hnsw": 6.5, "ivf_flat": 4.5, "ivf_pq": 5.5}[kind],
                   markerfacecolor="none", markeredgewidth=1.2, **kwargs)


def decorate(ax):
    ax.grid(axis="both", color="#d8dee5", linewidth=.6, alpha=.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)


def figures(rows, summary, directory):
    directory.mkdir(parents=True, exist_ok=True)
    mode = summary["profile"]["mode"].upper()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                        "axes.spines.top": False, "axes.spines.right": False,
                        "axes.labelsize": 9, "legend.fontsize": 8,
                        "savefig.facecolor": "white"})
    for name in ("sift", "glove"):
        fig, ax = plt.subplots(figsize=(7.4, 3.35), layout="constrained")
        subset = [r for r in rows if r["dataset"] == name and r["split"] == "final" and not r["batch"]]
        for kind in ("hnsw", "ivf_flat", "ivf_pq"):
            points = aggregate([r for r in subset if r["kind"] == kind])
            frontier = sorted(pareto(points), key=lambda r: r["recall"])
            ax.scatter([r["recall"] for r in points], [r["qps"] for r in points],
                       s=10, alpha=.18, color=COLORS[kind], zorder=1)
            series(ax, [r["recall"] for r in frontier], [r["qps"] for r in frontier], kind,
                   label=LABELS[kind], zorder=3)
        exact = aggregate([r for r in subset if r["kind"] == "exact"])[0]
        ax.axhline(exact["qps"], color=COLORS["exact"], linestyle=":", linewidth=1.4,
                   label="Exact reference", zorder=4)
        ax.scatter([1], [exact["qps"]], marker="*", s=90, color=COLORS["exact"], zorder=6)
        ax.annotate(f"{exact['qps']:.1f} QPS", (1, exact["qps"]), xytext=(-7, 6),
                    textcoords="offset points", ha="right", fontsize=8)
        ax.axvline(.95, color="#9aa4b0", linestyle=(0, (2, 3)), linewidth=.8, zorder=0)
        ax.set(xlabel="Tie-aware recall@10  →", ylabel="Queries per second (log scale)  →",
               title=f"{name.upper()} | {mode}", yscale="log", xlim=(0, 1.035))
        ax.margins(y=.12)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=4, frameon=False)
        decorate(ax)
        fig.savefig(directory / f"{name}_tradeoff.png", dpi=220)
        plt.close(fig)

    difficulty = summary["difficulty"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.75), layout="constrained",
                             gridspec_kw={"width_ratios": [1.05, 1]})
    for kind, recalls in difficulty["recalls"].items():
        values = [np.nan if x is None else x for x in recalls]
        series(axes[0], range(1, 5), values, kind, label=LABELS[kind], zorder=3)
        if kind != "ivf_pq":
            series(axes[1], range(1, 5), values, kind, label=LABELS[kind], zorder=3)
    valid = [v for k, vs in difficulty["recalls"].items() if k != "ivf_pq" for v in vs if v is not None]
    axes[0].set(title="(a) All three indexes", ylabel="Recall@10", ylim=(0, 1.025))
    axes[1].set(title="(b) HNSW / IVF-Flat detail", ylim=(max(0, min(valid) - .02), 1.005),
                ylabel="Recall@10 (expanded scale)")
    for ax in axes:
        ax.set(xticks=range(1, 5), xlabel="Contrast bin: 1 hardest → 4 easiest")
        decorate(ax)
    axes[0].legend(loc="lower right", frameon=False)
    axes[1].legend(loc="lower right", frameon=False)
    fig.savefig(directory / "query_difficulty.png", dpi=220)
    plt.close(fig)

    groups, _ = imbalance_groups(rows, summary)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.95), layout="constrained")
    overall = []
    for kind in ("hnsw", "ivf_flat"):
        points = []
        ranges = []
        for ratio in (1, 4, 16, 64):
            selected = [r for r in rows if r["experiment"] == "imbalance" and r["dataset"] == f"clusters-{ratio}"
                        and r["split"] == "final" and r["kind"] == kind]
            points.append(aggregate(selected)[0])
            ranges.append([r["qps"] for r in selected])
        overall += [p["recall"] for p in points]
        series(axes[0], range(4), [p["recall"] for p in points], kind, label=LABELS[kind])
        series(axes[1], range(4), [groups[kind][r]["dominant"] for r in (1, 4, 16, 64)],
               kind, label=LABELS[kind])
        medians = np.asarray([p["qps"] for p in points])
        axes[2].errorbar(range(4), medians,
                         yerr=[medians - np.min(ranges, axis=1), np.max(ranges, axis=1) - medians],
                         color=COLORS[kind], **STYLES[kind], linewidth=1.7, markersize=5,
                         markerfacecolor="white", capsize=3, label=LABELS[kind])
    axes[0].set(title="(a) Overall recall", ylabel="Recall@10 (expanded scale)",
                ylim=(max(0, min(overall) - .006), min(1.005, max(overall) + .004)))
    axes[1].set(title="(b) Dominant cluster", ylabel="Recall@10", ylim=(0, 1.045))
    axes[2].set(title="(c) Search throughput", ylabel="Queries per second")
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
    axes[2].yaxis.set_major_locator(MaxNLocator(4))
    for ax in axes:
        ax.set(xticks=range(4), xticklabels=[1, 4, 16, 64], xlabel="Occupancy ratio")
        decorate(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    # A reserved lower margin keeps the shared legend outside every data region.
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, -.02), ncol=2, frameon=False)
    fig.get_layout_engine().set(h_pad=.08, w_pad=.05, hspace=.02, wspace=.07, rect=(0, .09, 1, .91))
    fig.savefig(directory / "cluster_imbalance.png", dpi=220)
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
