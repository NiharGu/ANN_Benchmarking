"""Input/source fingerprints and optional Git metadata for reproducible runs."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess


def git(root, *args):
    try:
        return subprocess.check_output(["git", "-C", str(root), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def environment(root):
    hypothesis = git(root, "log", "-1", "--format=%H", "--", "hypothesis.md")
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    memory = Path("/proc/meminfo").read_text() if Path("/proc/meminfo").exists() else "unknown"
    return {"hypothesis_commit": hypothesis or "unavailable", "source_commit": git(root, "rev-parse", "HEAD") or "unavailable",
            "source_dirty": bool(git(root, "status", "--porcelain")),
            "python": platform.python_version(), "platform": platform.platform(),
            "cpu": cpu, "logical_cpus": os.cpu_count(), "memory": memory,
            "versions": {p: importlib.metadata.version(p) for p in
                         ("numpy", "faiss-cpu", "h5py", "matplotlib", "reportlab")},
            "threads": {k: os.environ.get(k) for k in
                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}


def fingerprint(root, config, paths, env):
    digest = hashlib.sha256(json.dumps({"config": config, "versions": env["versions"],
                                       "hypothesis": env["hypothesis_commit"],
                                       "machine": [env["cpu"], env["platform"]]}, sort_keys=True).encode())
    # Full file hashes avoid accepting changed HDF5 contents with unchanged shape.
    for path in sorted(paths):
        digest.update(path.name.encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
    for path in sorted((root / "src").rglob("*.py")):
        if path.name in ("reporting.py", "plotting.py"):
            continue  # Presentation-only edits do not invalidate measured searches.
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def check_memory(required_bytes):
    if Path("/proc/meminfo").exists():
        values = {line.split(":")[0]: int(line.split()[1]) * 1024
                  for line in Path("/proc/meminfo").read_text().splitlines()}
        if values["MemAvailable"] < required_bytes:
            raise RuntimeError(f"Need roughly {required_bytes / 2**30:.1f} GiB free for this build; "
                               f"available {values['MemAvailable'] / 2**30:.1f} GiB. "
                               "Close other applications and resume; completed stages are retained.")
