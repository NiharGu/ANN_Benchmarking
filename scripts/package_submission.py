"""Validate and allowlist a full-data submission. Never packages quick results."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ann_benchmark.results import validate
from pypdf import PdfReader


def checked_sources(root, output, ai_log):
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"], text=True).strip():
        raise ValueError("Commit project changes and measured experiment summaries before packaging")
    report = output / "report.pdf"
    if not 1 <= len(PdfReader(report).pages) <= 5:
        raise ValueError("Report must contain at most five pages")
    with (output / "results" / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["mode"] != "full":
            raise ValueError("Only full-mode results can be submitted")
        for k in ("recall", "qps", "elapsed_s", "build_s", "index_bytes", "bytes_per_vector", "query_count"):
            row[k] = float(row[k])
        for commit in (row["hypothesis_commit"], row["source_commit"]):
            if not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise ValueError("Invalid Git provenance in results")
        if subprocess.run(["git", "-C", str(root), "merge-base", "--is-ancestor",
                           row["hypothesis_commit"], row["source_commit"]], capture_output=True).returncode:
            raise ValueError("Hypothesis commit must precede measured source revision")
    validate(rows)
    expected = {"sift": 1000000, "glove": 1183514}
    for name, n in expected.items():
        selected = [r for r in rows if r["dataset"] == name and r["split"] == "final"]
        if not selected or any(int(r["vector_count"]) != n or r["query_count"] != 5000 for r in selected):
            raise ValueError("Full-data cardinalities are incomplete")
    manifest = json.loads((ai_log / "transcript_manifest.json").read_text())
    if manifest.get("complete") is not True or not manifest.get("files"):
        raise ValueError("Complete AI conversation exports are required")
    for relative in manifest["files"]:
        path = (ai_log / relative).resolve()
        if not path.is_relative_to(ai_log.resolve()) or not path.is_file() or not path.stat().st_size:
            raise ValueError("Invalid transcript export path")
    statement = ai_log / "ai_statement.md"
    tracked = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True).splitlines()
    if any(f"code/{p}`" not in statement.read_text() for p in tracked):
        raise ValueError("AI source inventory is incomplete; run scripts/provenance.py")
    figures = [output / "results" / "figures" / f"{name}.png" for name in
               ("sift_tradeoff", "glove_tradeoff", "query_difficulty", "cluster_imbalance")]
    for path in figures:
        if not path.is_file():
            raise ValueError(f"Missing figure: {path.name}")
    paths = [(report, "report.pdf"), (output / "results" / "results.csv", "results/results.csv")]
    paths.extend((p, f"results/figures/{p.name}") for p in figures)
    paths.extend((root / p, f"code/{p}") for p in tracked)
    paths.extend((p, "code/" + p.relative_to(root).as_posix()) for p in (root / ".git").rglob("*") if p.is_file())
    paths.extend((p, "ai_log/" + p.relative_to(ai_log).as_posix()) for p in ai_log.rglob("*") if p.is_file())
    if any(p.suffix in (".hdf5", ".index", ".zip") or p.is_symlink() for p, _ in paths):
        raise ValueError("Forbidden dataset, index, archive or symlink in submission")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollnumber", required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "full")
    parser.add_argument("--ai-log", type=Path, default=ROOT.parent / "ai_log")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.rollnumber):
        parser.error("Roll number must contain only letters, digits, underscores or hyphens")
    try:
        paths = checked_sources(ROOT, args.output_dir, args.ai_log)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    destination = ROOT.parent / f"{args.rollnumber}_A3.zip"
    if destination.exists():
        parser.error(f"Archive already exists: {destination}")
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, relative in paths:
            archive.write(path, relative)
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive failed integrity check")
    print(destination)


if __name__ == "__main__":
    main()
