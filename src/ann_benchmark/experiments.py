"""Seeded generators and query difficulty, independent of benchmark plumbing."""
import numpy as np


def relative_contrast(base, queries, truth, seed=2026, sample_size=4096):
    ids = np.random.default_rng(seed).choice(len(base), min(sample_size, len(base)), replace=False)
    sample = base[ids].astype("float64")
    values = []
    for q, nearest in zip(queries, truth.distances[:, 0]):
        if nearest <= 0:
            raise ValueError("Relative contrast undefined for zero nearest distance")
        mean = np.sqrt(np.sum((sample - q.astype("float64")) ** 2, axis=1)).mean()
        values.append(mean / np.sqrt(nearest) - 1)
    return np.asarray(values)


def difficulty_bins(tune, final):
    if not np.isfinite(tune).all() or not np.isfinite(final).all():
        raise ValueError("Non-finite contrast")
    boundaries = np.quantile(tune, [0.25, 0.5, 0.75])
    return boundaries, np.searchsorted(boundaries, final, side="right")


def generate_clusters(n=100000, queries=1000, ratio=1, seed=2026):
    if n < 32 or queries < 1 or ratio < 1:
        raise ValueError("Invalid cluster parameters")
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 1, (32, 32)).astype("float32")
    weights = np.ones(32)
    weights[0] = ratio
    expected = n * weights / weights.sum()
    counts = np.floor(expected).astype(int)
    remainder = n - counts.sum()
    counts[np.argsort(-(expected - counts), kind="stable")[:remainder]] += 1
    # Separate per-cluster streams keep geometry coupled across conditions.
    blocks = [np.random.default_rng(seed + 100 + c).normal(0, 0.5, (count, 32)).astype("float32") + centers[c]
              for c, count in enumerate(counts)]
    base = np.ascontiguousarray(np.concatenate(blocks))
    # Same seeded permutation algorithm for all conditions; avoid cluster-ordered insertion.
    base = np.ascontiguousarray(base[np.random.default_rng(seed + 1).permutation(n)])
    def query_set(offset):
        q_rng = np.random.default_rng(seed + offset)
        labels = np.arange(queries) % 32
        q_rng.shuffle(labels)
        return np.ascontiguousarray(centers[labels] + q_rng.normal(0, 0.5, (queries, 32)).astype("float32"))
    return base, query_set(2), query_set(3), counts
