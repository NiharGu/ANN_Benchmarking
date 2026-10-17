import importlib.util
from pathlib import Path
import shutil
import subprocess
import pytest
import csv
import hashlib
import json
import zipfile


def test_packager_rejects_quick_results(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("packager", root / "scripts" / "package_submission.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    project = tmp_path / "code"
    project.mkdir()
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    (project / "README.md").write_text("test")
    subprocess.run(["git", "-C", str(project), "add", "."], check=True)
    subprocess.run(["git", "-C", str(project), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "commit", "-qm", "Initial"], check=True)
    from reportlab.pdfgen.canvas import Canvas
    output = tmp_path / "out"
    (output / "results").mkdir(parents=True)
    canvas = Canvas(str(output / "report.pdf"))
    canvas.drawString(10, 10, "Quick validation")
    canvas.save()
    (output / "results" / "results.csv").write_text("mode\nquick\n")
    with pytest.raises(ValueError, match="Only full-mode"):
        module.checked_sources(project, output, tmp_path / "ai_log")


@pytest.fixture
def audited_fixture(tmp_path):
    """Artificial measurements for audit tests only; never written to project outputs."""
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("packager_fixture", root / "scripts" / "package_submission.py")
    packager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packager)
    project = tmp_path / "code"
    project.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(project), *args], text=True).strip()
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (project / "hypothesis.md").write_text("Test-only registered hypothesis")
    git("add", ".")
    git("commit", "-qm", "Register fixture hypothesis")
    source_commit = git("rev-parse", "HEAD")
    output = tmp_path / "outputs"
    figures = output / "results" / "figures"
    figures.mkdir(parents=True)
    from reportlab.pdfgen.canvas import Canvas
    fingerprint = "f" * 64
    canvas = Canvas(str(output / "report.pdf"))
    canvas.drawString(20, 20, "TEST FIXTURE fingerprint " + fingerprint[:16])
    canvas.save()
    for name in ("sift_tradeoff", "glove_tradeoff", "query_difficulty", "cluster_imbalance"):
        (figures / f"{name}.png").write_bytes(b"test fixture figure")
    conditions = []
    for name, n in (("sift", 1000000), ("glove", 1183514)):
        for kind, batch in (("exact", False), ("exact", True), ("hnsw", False), ("ivf_flat", False), ("ivf_pq", False)):
            conditions.append(("standard", name, n, 5000, kind, batch))
    for ratio in (1, 4, 16, 64):
        for kind in ("hnsw", "ivf_flat"):
            conditions.append(("imbalance", f"clusters-{ratio}", 100000, 1000, kind, False))
    rows = []
    for experiment, name, n, nq, kind, batch in conditions:
        for repetition in range(5):
            rows.append(dict(experiment=experiment, dataset=name, split="final", kind=kind, key=kind,
                             batch=batch, repetition=repetition, mode="full", fingerprint=fingerprint,
                             source_commit=source_commit, hypothesis_commit=source_commit,
                             vector_count=n, query_count=nq, qps=float(nq), elapsed_s=1.0,
                             recall=1.0, build_s=1.0, index_bytes=n * 4, bytes_per_vector=4.0,
                             scores_json=json.dumps([1.0] * nq)))
    with (output / "results" / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    records = project / "docs" / "records"
    records.mkdir(parents=True)
    summary = {"profile": {"mode": "full"}, "fingerprint": fingerprint,
               "datasets": {name: {"stored_agreement": 1.0} for name in ("sift", "glove")}}
    (records / "full.json").write_text(json.dumps(summary))
    hashes = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in output.rglob("*") if p.is_file()}
    (records / "full_artifacts.json").write_text(json.dumps(hashes))
    git("add", ".")
    git("commit", "-qm", "Record artificial audit fixture")
    ai = tmp_path / "ai_log"
    ai.mkdir()
    (ai / "conversation.json").write_text('[{"role":"user","text":"test fixture"}]')
    (ai / "transcript_manifest.json").write_text(json.dumps({"complete": True, "files": ["conversation.json"]}))
    (ai / "ai_statement.md").write_text("\n".join(f"`code/{p}` AI-generated test fixture" for p in git("ls-files").splitlines()))
    return packager, project, output, ai


def test_audited_sources_include_git_and_exclude_outputs(audited_fixture):
    module, project, output, ai = audited_fixture
    names = {name for _, name in module.checked_sources(project, output, ai)}
    assert "code/.git/HEAD" in names and "report.pdf" in names
    assert "results/results.csv" in names
    assert not any("artifacts" in name.split("/") or ".venv" in name.split("/") for name in names)


def test_reject_changed_artifact_after_audit(audited_fixture):
    module, project, output, ai = audited_fixture
    (output / "results" / "figures" / "query_difficulty.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Artifact changed"):
        module.checked_sources(project, output, ai)


def test_reject_incomplete_transcript(audited_fixture):
    module, project, output, ai = audited_fixture
    (ai / "transcript_manifest.json").write_text('{"complete":false,"files":["conversation.json"]}')
    with pytest.raises(ValueError, match="Complete AI conversation"):
        module.checked_sources(project, output, ai)


def test_reject_missing_timing_repetition(audited_fixture):
    module, project, output, ai = audited_fixture
    path = output / "results" / "results.csv"
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[1:])
    with pytest.raises(ValueError, match="five timing repetitions"):
        module.checked_sources(project, output, ai)


def test_failed_archive_refresh_preserves_previous_submission(audited_fixture, tmp_path):
    module, _, _, _ = audited_fixture
    destination = tmp_path / "submission.zip"
    with zipfile.ZipFile(destination, "w") as archive:
        archive.writestr("original.txt", "previous submission")
    original = destination.read_bytes()
    with pytest.raises(FileNotFoundError):
        module.write_archive([(tmp_path / "missing.txt", "code/missing.txt")], destination, replace=True)
    assert destination.read_bytes() == original
    assert not list(tmp_path.glob(".submission-*.tmp"))


def test_archive_refresh_requires_explicit_replace(audited_fixture, tmp_path):
    module, _, _, _ = audited_fixture
    destination = tmp_path / "submission.zip"
    destination.write_bytes(b"old")
    source = tmp_path / "source.txt"
    source.write_text("new")
    with pytest.raises(FileExistsError):
        module.write_archive([(source, "code/source.txt")], destination)
    assert destination.read_bytes() == b"old"
    module.write_archive([(source, "code/source.txt")], destination, replace=True)
    with zipfile.ZipFile(destination) as archive:
        assert archive.read("code/source.txt") == b"new"
