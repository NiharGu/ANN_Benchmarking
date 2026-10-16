from pathlib import Path
import json
import pytest
from ann_benchmark.provenance import fingerprint
from ann_benchmark.results import atomic_json, validate


def test_fingerprint_rejects_changed_input_or_compute(tmp_path):
    (tmp_path / "src").mkdir()
    source = tmp_path / "src" / "compute.py"
    source.write_text("version = 1")
    data = tmp_path / "input.hdf5"
    data.write_bytes(b"first")
    env = {"versions": {"numpy": "test"}, "hypothesis_commit": "registered", "cpu": "test", "platform": "test"}
    first = fingerprint(tmp_path, {"mode": "test"}, [data], env)
    data.write_bytes(b"other")
    assert fingerprint(tmp_path, {"mode": "test"}, [data], env) != first
    data.write_bytes(b"first")
    source.write_text("version = 2")
    assert fingerprint(tmp_path, {"mode": "test"}, [data], env) != first


def test_atomic_checkpoint_and_invalid_results(tmp_path):
    path = tmp_path / "checkpoint.json"
    atomic_json(path, {"complete": True})
    assert json.loads(path.read_text())["complete"]
    assert not path.with_suffix(".tmp").exists()
    with pytest.raises(ValueError, match="No benchmark"):
        validate([])
