"""Extract a submission safely and reproduce its quick report within 15 minutes."""
import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import stat
import subprocess
import sys
import tempfile
from time import perf_counter
import zipfile
from pypdf import PdfReader


def verify(archive_path, data_dir, python=sys.executable, timeout=900):
    with tempfile.TemporaryDirectory(prefix="ann-submission-") as directory:
        extracted = Path(directory)
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            if {PurePosixPath(n).parts[0] for n in names} != {"report.pdf", "code", "results", "ai_log"}:
                raise ValueError("Archive must contain only the four required top-level deliverables")
            if len(names) != len(set(names)):
                raise ValueError("Duplicate archive entries")
            for entry in archive.infolist():
                path = PurePosixPath(entry.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in entry.filename:
                    raise ValueError("Unsafe archive path")
                if stat.S_ISLNK(entry.external_attr >> 16):
                    raise ValueError("Archive symlinks are not permitted")
                if any(part in (".venv", ".cache", "__pycache__", "artifacts") for part in path.parts):
                    raise ValueError("Generated environment/cache files in archive")
                if path.suffix in (".hdf5", ".index", ".zip"):
                    raise ValueError("Dataset/index/archive included in submission")
            for required in ("code/.git/HEAD", "code/README.md", "code/requirements.txt", "code/hypothesis.md",
                             "code/run_all.sh", "results/results.csv", "ai_log/ai_statement.md"):
                if required not in names:
                    raise ValueError(f"Missing deliverable: {required}")
            archive.extractall(extracted)
        code = extracted / "code"
        subprocess.run(["git", "-C", str(code), "fsck", "--strict"], check=True, capture_output=True)
        if not 1 <= len(PdfReader(extracted / "report.pdf").pages) <= 5:
            raise ValueError("Submitted report exceeds the page limit")
        env = dict(os.environ, BENCHMARK_PYTHON=str(python))
        # Test cwd independence, external data resolution and a cache-free clone.
        command = ["bash", str(code / "run_all.sh"), "--quick", "--data-dir", str(Path(data_dir).resolve())]
        started = perf_counter()
        result = subprocess.run(command, cwd=extracted, env=env, capture_output=True, text=True, timeout=timeout)
        elapsed = perf_counter() - started
        if result.returncode:
            raise RuntimeError("Extracted quick reproduction failed:\n" + result.stdout[-2000:] + result.stderr[-2000:])
        output = code / "artifacts" / "quick"
        with (output / "results" / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if not rows or {r["mode"] for r in rows} != {"quick"}:
            raise ValueError("Extracted command did not produce quick measurements")
        if len(list((output / "results" / "figures").glob("*.png"))) != 4:
            raise ValueError("Extracted reproduction did not produce all figures")
        if not 1 <= len(PdfReader(output / "report.pdf").pages) <= 5:
            raise ValueError("Extracted quick report exceeds the page limit")
        return {"archive": Path(archive_path).name,
                "archive_sha256": hashlib.sha256(Path(archive_path).read_bytes()).hexdigest(),
                "verified_at": datetime.now(timezone.utc).isoformat(),
                "quick_seconds": elapsed, "rows": len(rows), "figures": 4, "git_fsck": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    result = verify(args.archive, args.data_dir)
    text = json.dumps(result, indent=2) + "\n"
    if args.record:
        args.record.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
