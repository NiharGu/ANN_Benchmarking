"""Validated raw timing records; JSON checkpoints are written atomically."""
import csv
import json
import math
from pathlib import Path


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def validate(rows):
    if not rows:
        raise ValueError("No benchmark rows")
    seen = set()
    for row in rows:
        for key in ("qps", "elapsed_s", "recall", "build_s", "index_bytes", "bytes_per_vector"):
            if not math.isfinite(float(row[key])):
                raise ValueError(f"Non-finite {key}")
        if not 0 <= row["recall"] <= 1 or row["elapsed_s"] <= 0 or row["qps"] <= 0:
            raise ValueError("Invalid measured result")
        if abs(row["qps"] * row["elapsed_s"] - row["query_count"]) > 1e-6:
            raise ValueError("QPS disagrees with timing")
        identity = (row["experiment"], row["dataset"], row["split"], row["key"], row["batch"], row["repetition"])
        if identity in seen:
            raise ValueError(f"Duplicate measurement: {identity}")
        seen.add(identity)


def write_csv(path, rows):
    validate(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
