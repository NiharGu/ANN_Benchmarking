"""Tie-aware recall: missing strict neighbours cannot be replaced by extra ties."""
import numpy as np
from .ground_truth import squared_distances

ATOL = 1e-8
RTOL = 1e-6


def recall_per_query(base, queries, retrieved, truth, k=10):
    if retrieved.ndim != 2 or len(retrieved) != len(queries) or truth.ids.shape != (len(queries), k):
        raise ValueError("Recall input shapes disagree")
    scores = []
    for query, found, ref, ds in zip(queries, retrieved, truth.ids, truth.distances):
        found = np.unique(found[:k])
        found = found[(found >= 0) & (found < len(base))]
        threshold = ds[k - 1]
        tolerance = ATOL + RTOL * abs(threshold)
        strict = ref[ds < threshold - tolerance]
        strict_hits = np.intersect1d(strict, found).size
        distances = squared_distances(base, query, found)
        tie_hits = np.count_nonzero(np.abs(distances - threshold) <= tolerance)
        scores.append((strict_hits + min(tie_hits, k - len(strict))) / k)
    return np.asarray(scores)
