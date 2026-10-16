"""Selections are made exclusively from tuning results."""
from collections import defaultdict
import numpy as np


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["kind"], row["config"], row["effort"])].append(row)
    return [dict(rs[0], qps=float(np.median([r["qps"] for r in rs]))) for rs in groups.values()]


def pareto(rows):
    return [r for r in rows if not any(
        s["recall"] >= r["recall"] and s["qps"] >= r["qps"] and
        (s["recall"] > r["recall"] or s["qps"] > r["qps"]) for s in rows)]


def select(rows):
    """Return frozen curve and target settings, plus best-recall fallback."""
    points = aggregate(rows)
    targets = {}
    for target in (0.90, 0.95):
        eligible = [r for r in points if r["recall"] >= target]
        targets[str(target)] = max(eligible, key=lambda r: r["qps"]) if eligible else None
    fallback = max(points, key=lambda r: (r["recall"], r["qps"]))
    curve = pareto(points)
    selected = {r["key"]: r for r in curve + [fallback] + [r for r in targets.values() if r]}
    return {"curve": list(selected.values()), "targets": targets, "fallback": fallback}
