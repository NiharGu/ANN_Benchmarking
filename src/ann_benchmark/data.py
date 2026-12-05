"""Chunked HDF5 loading; query splits are positional and never randomized."""
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np


FILES = {"sift": "sift-128-euclidean.hdf5", "glove": "glove-100-angular.hdf5"}


@dataclass
class Dataset:
    name: str
    base: np.ndarray
    tune: np.ndarray
    final: np.ndarray
    stored: np.ndarray
    metadata: dict


def normalize(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Non-finite or zero-length angular vector")
    x /= norms
    return x


def load_dataset(path: Path, name: str, limit=None, queries=5000):
    if name not in FILES:
        raise ValueError(f"Unknown dataset: {name}")
    with h5py.File(path, "r") as f:
        for key in ("train", "test", "neighbors", "distances"):
            if key not in f:
                raise ValueError(f"Missing HDF5 array: {key}")
        n, d = f["train"].shape
        nq = len(f["test"])
        expected_d = 128 if name == "sift" else 100
        if d != expected_d or f["test"].shape[1] != d or nq != 10000:
            raise ValueError("Unexpected assignment dataset shape")
        if not 1 <= queries <= 5000:
            raise ValueError("queries must be between 1 and 5000")
        take = n if limit is None else min(n, limit)
        if take < 10:
            raise ValueError("Need at least ten database vectors")
        base = np.empty((take, d), dtype="float32")
        for start in range(0, take, 16384):
            block = np.asarray(f["train"][start:min(start + 16384, take)], dtype="float32")
            if not np.isfinite(block).all():
                raise ValueError("Non-finite database values")
            if name == "glove":
                normalize(block)
            base[start:start + len(block)] = block
        tune = np.ascontiguousarray(f["test"][:queries], dtype="float32")
        final = np.ascontiguousarray(f["test"][5000:5000 + queries], dtype="float32")
        if not np.isfinite(tune).all() or not np.isfinite(final).all():
            raise ValueError("Non-finite query values")
        if name == "glove":
            normalize(tune)
            normalize(final)
        if f["neighbors"].shape != f["distances"].shape or len(f["neighbors"]) != nq:
            raise ValueError("Ground truth shapes disagree")
        for start in range(0, nq, 1024):
            ids, ds = f["neighbors"][start:start + 1024], f["distances"][start:start + 1024]
            if np.any(ids < 0) or np.any(ids >= n) or not np.isfinite(ds).all() or np.any(ds < 0):
                raise ValueError("Invalid stored neighbours/distances")
        stored = np.concatenate((f["neighbors"][:queries, :10],
                                 f["neighbors"][5000:5000 + queries, :10]))
        meta = {"shapes": {k: list(f[k].shape) for k in f}, "indexed": take,
                "dimension": d, "normalized": name == "glove",
                "stored_truth_applicable": take == n,
                "tune_query_start": 0, "final_query_start": 5000}
    return Dataset(name, base, tune, final, stored, meta)
