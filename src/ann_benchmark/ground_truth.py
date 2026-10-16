"""FAISS exact references with float64 recomputation of candidate distances."""
from dataclasses import dataclass
import faiss
import numpy as np


@dataclass
class Truth:
    ids: np.ndarray
    distances: np.ndarray  # squared L2, recomputed consistently in float64


def squared_distances(base, query, ids):
    delta = base[ids].astype("float64") - query.astype("float64")
    return np.einsum("ij,ij->i", delta, delta)


def exact_truth(index, base, queries, k=10):
    if len(base) < k or k <= 0:
        raise ValueError("Invalid ground-truth k")
    all_ids, all_ds = [], []
    for start in range(0, len(queries), 128):
        block = queries[start:start + 128]
        _, ids = index.search(block, min(len(base), max(32, k)))
        for query, found in zip(block, ids):
            ds = squared_distances(base, query, found)
            order = np.argsort(ds, kind="stable")[:k]
            all_ids.append(found[order])
            all_ds.append(ds[order])
    return Truth(np.asarray(all_ids), np.asarray(all_ds))
