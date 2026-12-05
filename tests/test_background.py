import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest


@pytest.mark.parametrize("exit_code,expected", [(0, "complete"), (7, "failed")])
def test_supervisor_records_success_and_failure(tmp_path, exit_code, expected):
    root = Path(__file__).resolve().parents[1]
    project = tmp_path / "code"
    (project / "scripts").mkdir(parents=True)
    shutil.copy2(root / "scripts" / "background_run.py", project / "scripts" / "background_run.py")
    (project / "run_verified_full.sh").write_text(f"#!/bin/bash\nexit {exit_code}\n")
    result = subprocess.run([sys.executable, str(project / "scripts" / "background_run.py")], capture_output=True)
    state = json.loads((project / ".cache" / "full_job.json").read_text())
    assert result.returncode == exit_code and state["status"] == expected
    assert state["exit_code"] == exit_code and state["finished_at"]


def test_supervisor_rejects_duplicate_without_overwriting_state(tmp_path):
    root = Path(__file__).resolve().parents[1]
    project = tmp_path / "code"
    (project / "scripts").mkdir(parents=True)
    (project / ".cache").mkdir()
    shutil.copy2(root / "scripts" / "background_run.py", project / "scripts" / "background_run.py")
    state = project / ".cache" / "full_job.json"
    state.write_text('{"status":"running"}')
    with (project / ".cache" / "full-job.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run([sys.executable, str(project / "scripts" / "background_run.py")], capture_output=True, text=True)
        assert result.returncode != 0 and "already holds" in result.stderr
        assert state.read_text() == '{"status":"running"}'
