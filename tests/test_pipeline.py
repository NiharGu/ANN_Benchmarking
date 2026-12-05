"""Small end-to-end check using generated HDF5 inputs, never course datasets."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
from pypdf import PdfReader


def test_tiny_pipeline_resume_and_render(tmp_path):
    root = Path(__file__).resolve().parents[1]
    project = tmp_path / "code"
    project.mkdir()
    import shutil
    shutil.copytree(root / "src", project / "src")
    shutil.copytree(root / "docs", project / "docs", ignore=shutil.ignore_patterns("records"))
    (project / "hypothesis.md").write_text("Registered test hypotheses before test execution.\n")
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    subprocess.run(["git", "-C", str(project), "add", "."], check=True)
    subprocess.run(["git", "-C", str(project), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "Register hypotheses"], check=True)
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(42)
    for filename, dim in (("sift-128-euclidean.hdf5", 128), ("glove-100-angular.hdf5", 100)):
        with h5py.File(data / filename, "w") as f:
            f.create_dataset("train", data=rng.normal(size=(1024, dim)).astype("float32"))
            f.create_dataset("test", data=rng.normal(size=(10000, dim)).astype("float32"))
            f.create_dataset("neighbors", data=np.tile(np.arange(10), (10000, 1)))
            f.create_dataset("distances", data=np.ones((10000, 10)))
    profile = json.loads((root / "configs" / "tiny.json").read_text())
    # A subset makes the artificial stored rankings explicitly inapplicable.
    profile["limit"] = 512
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(profile))
    output = tmp_path / "output"
    env = dict(os.environ, PYTHONPATH=str(project / "src"), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLCONFIGDIR=str(tmp_path / "mpl"))
    command = [sys.executable, "-m", "ann_benchmark", "--config", str(config), "--data-dir", str(data),
               "--output-dir", str(output)]
    subprocess.run(command, check=True, env=env, capture_output=True, timeout=120)
    csv_path = output / "results" / "results.csv"
    original = csv_path.read_bytes()
    second = subprocess.run(command, check=True, env=env, capture_output=True, text=True, timeout=120)
    assert "Resume sift-tune" in second.stdout and "Resume synthetic-64" in second.stdout
    assert csv_path.read_bytes() == original
    subprocess.run(command + ["--render-only"], check=True, env=env, capture_output=True, timeout=120)
    report = PdfReader(output / "report.pdf")
    assert len(report.pages) == 5
    text = "\n".join(page.extract_text() for page in report.pages)
    assert all(f"Q{i}" in text for i in range(1, 6))
    assert "Part 4:" in report.pages[3].extract_text()
    assert "Part 4:" not in report.pages[4].extract_text()
    page_text = [page.extract_text() for page in report.pages]
    assert all(label in page_text[i] for i, label in enumerate(("Q1 ·", "Q2 ·", "Q3 ·", "Q3 ·", "Q4 ·")))
    assert "Q5 ·" in page_text[4]
    assert "■" not in text  # Detect unsupported glyphs in numerical labels.
    assert [len(page.images) for page in report.pages] == [2, 0, 1, 1, 0]
    assert len(list((output / "results" / "figures").glob("*.png"))) == 4
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert {row["mode"] for row in rows} == {"tiny"}
    assert any(row["bins_json"] for row in rows if row["dataset"] == "glove")
    assert {row["hypothesis_commit"] for row in rows} == {
        subprocess.check_output(["git", "-C", str(project), "rev-parse", "HEAD"], text=True).strip()}
