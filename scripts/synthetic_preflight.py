"""Validate full synthetic controls without running concurrent search timings."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from ann_benchmark.experiments import generate_clusters


def checksum(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def preflight(n=100000, queries=1000, seed=2026):
    control, tune, final, control_counts = generate_clusters(n, queries, 1, seed)
    if np.array_equal(tune, final):
        raise ValueError("Synthetic tuning and final queries must be independent")
    repeat = generate_clusters(n, queries, 1, seed)
    if any(not np.array_equal(a, b) for a, b in zip((control, tune, final, control_counts), repeat)):
        raise ValueError("Generator is not reproducible")
    inverse = np.argsort(np.random.default_rng(seed + 1).permutation(n))
    control_blocks = np.split(control[inverse], np.cumsum(control_counts)[:-1])
    records = {}
    previous_dominant = 0
    for ratio in (1, 4, 16, 64):
        base, candidate_tune, candidate_final, counts = generate_clusters(n, queries, ratio, seed)
        if base.shape != (n, 32) or base.dtype != np.float32 or not np.isfinite(base).all():
            raise ValueError("Invalid synthetic database")
        if counts.sum() != n or counts[0] <= previous_dominant:
            raise ValueError("Cluster occupancy did not change as registered")
        if not np.array_equal(candidate_tune, tune) or not np.array_equal(candidate_final, final):
            raise ValueError("Queries changed between imbalance conditions")
        blocks = np.split(base[inverse], np.cumsum(counts)[:-1])
        for reference, block in zip(control_blocks, blocks):
            length = min(len(reference), len(block))
            if not np.array_equal(reference[:length], block[:length]):
                raise ValueError("Cluster geometry changed between imbalance conditions")
        records[str(ratio)] = {"counts": counts.tolist(), "database_sha256": checksum(base)}
        previous_dominant = int(counts[0])
    return {"seed": seed, "vector_count": n, "dimension": 32, "queries_per_split": queries,
            "tune_sha256": checksum(tune), "final_sha256": checksum(final),
            "generator_sha256": hashlib.sha256((ROOT / "src" / "ann_benchmark" / "experiments.py").read_bytes()).hexdigest(),
            "checks": {"reproducible": True, "fixed_queries": True, "coupled_geometry": True,
                       "fixed_size": True, "increasing_imbalance": True}, "conditions": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "records" / "synthetic_preflight.json")
    args = parser.parse_args()
    result = preflight()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Validated four 100K-vector conditions; fixed queries and geometry. Record: {args.output}")


if __name__ == "__main__":
    main()
