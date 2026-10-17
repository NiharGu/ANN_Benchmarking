"""Audit a completed full run and commit measured summaries after hypotheses."""
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import shutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ann_benchmark.results import validate
from pypdf import PdfReader


def main():
    output = ROOT / "artifacts" / "full"
    summary = json.loads((ROOT / "docs" / "records" / "full.json").read_text())
    with (output / "results" / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for k in ("qps", "recall", "elapsed_s", "build_s", "index_bytes", "bytes_per_vector", "query_count"):
            row[k] = float(row[k])
    validate(rows)
    assert {r["mode"] for r in rows} == {"full"}
    assert {r["fingerprint"] for r in rows} == {summary["fingerprint"]}
    for name, n in (("sift", 1000000), ("glove", 1183514)):
        standard = [r for r in rows if r["dataset"] == name]
        assert {int(r["vector_count"]) for r in standard} == {n}
        assert {int(r["query_count"]) for r in standard} == {5000}
        assert summary["datasets"][name]["stored_agreement"] == 1
    preflight_path = ROOT / "docs" / "records" / "synthetic_preflight.json"
    if preflight_path.exists():
        prepared = json.loads(preflight_path.read_text())
        assert prepared["seed"] == summary["profile"]["seed"]
        assert prepared["vector_count"] == summary["profile"]["synthetic_n"]
        for ratio in ("1", "4", "16", "64"):
            assert prepared["conditions"][ratio]["counts"] == summary["imbalance"][ratio]["counts"]
    assert len(PdfReader(output / "report.pdf").pages) == 5
    assert len(list((output / "results" / "figures").glob("*.png"))) == 4
    sha = hashlib.sha256((output / "results" / "results.csv").read_bytes()).hexdigest()
    timestamp = datetime.now(timezone.utc).isoformat()
    artifacts = {"report.pdf": hashlib.sha256((output / "report.pdf").read_bytes()).hexdigest(),
                 "results/results.csv": sha}
    for figure in (output / "results" / "figures").glob("*.png"):
        artifacts[figure.relative_to(output).as_posix()] = hashlib.sha256(figure.read_bytes()).hexdigest()
    (ROOT / "docs" / "records" / "full_artifacts.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    record = ROOT / "docs" / "records" / "full_completion.md"
    record.write_text(f"# Full-data measurement audit\n\nCompleted {timestamp}.\n\n"
                      f"- Raw repetition rows: {len(rows)}\n- Results CSV SHA-256: `{sha}`\n"
                      f"- Fingerprint: `{summary['fingerprint']}`\n"
                      f"- Hypothesis registration: `{summary['environment']['hypothesis_commit']}`\n"
                      "- Full database/query cardinalities, stored neighbour agreement, finite metrics, "
                      "five-page PDF and four figures passed.\n"
                      "- Report interpretations and final packaging still require student review.\n")
    status = ROOT / "docs" / "status.md"
    status.write_text(status.read_text() + f"\nFull-data run audited successfully at {timestamp}. "
                      "See records/full_completion.md and artifacts/full/report.pdf. "
                      "Packaging and extracted reproduction are recorded separately in ../submission_verification.json; "
                      "match its archive_sha256 to the current ZIP. "
                      "Registered roll number: 2024115002.\n")
    subprocess.run(["git", "-C", str(ROOT), "add", "docs/records/full.json", "docs/records/full_completion.md",
                    "docs/records/full_artifacts.json", "docs/status.md"], check=True)
    subprocess.run(["git", "-C", str(ROOT), "commit", "-m", "Record audited full-data results after registered hypotheses"], check=True)
    plan = ROOT.parent / "Plan.md"
    text = plan.read_text()
    for ticket in ("T03", "T07", "T08", "T09", "T11"):
        text = text.replace(f"- [ ] **{ticket}", f"- [x] **{ticket}")
    plan.write_text(text)
    shutil.copy2(output / "report.pdf", ROOT.parent / "report.pdf")
    shutil.copytree(output / "results", ROOT.parent / "results", dirs_exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "provenance.py")], check=True)
    print("Full-data audit passed; measured summaries committed. Packaging is a separate verified step.")


if __name__ == "__main__":
    main()
