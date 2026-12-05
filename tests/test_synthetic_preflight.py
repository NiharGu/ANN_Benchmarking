import importlib.util
from pathlib import Path
import pytest


def module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "synthetic_preflight.py"
    spec = importlib.util.spec_from_file_location("synthetic_preflight", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_registered_controls_hold():
    record = module().preflight(n=3200, queries=64)
    assert all(record["checks"].values())
    assert record["tune_sha256"] != record["final_sha256"]
    assert set(record["conditions"]) == {"1", "4", "16", "64"}
    assert all(sum(c["counts"]) == 3200 for c in record["conditions"].values())


def test_detects_query_distribution_confounded_with_imbalance(monkeypatch):
    preflight = module()
    original = preflight.generate_clusters
    def confounded(n, queries, ratio, seed):
        base, tune, final, counts = original(n, queries, ratio, seed)
        if ratio != 1:
            tune = tune + 1
        return base, tune, final, counts
    monkeypatch.setattr(preflight, "generate_clusters", confounded)
    with pytest.raises(ValueError, match="Queries changed"):
        preflight.preflight(n=3200, queries=64)
