"""Supervise a full run independently of the interactive execution session.

On Linux, launch with nohup from a normal host terminal. A process lock prevents
two supervisors, and a heartbeat records failures and completion explicitly.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".cache" / "full_job.json"


def write_state(state):
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--session", type=Path, help="After full completion, export this AI session and package/verify the submission")
    args = parser.parse_args()
    if args.status:
        print(STATE.read_text() if STATE.exists() else "No supervised full run has been started.")
        return
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with (STATE.parent / "full-job.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another full-run supervisor already holds the process lock")
        state = {"status": "starting", "supervisor_pid": os.getpid(), "host": socket.gethostname(),
                 "started_at": datetime.now(timezone.utc).isoformat(), "log": str(ROOT / "full.log")}
        write_state(state)
        with (ROOT / "full.log").open("a", buffering=1) as log:
            log.write(f"Full run resumed at {state['started_at']}\n")
            child = subprocess.Popen(["bash", str(ROOT / "run_verified_full.sh")], cwd=ROOT,
                                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            state.update(status="running", benchmark_pid=child.pid)
            write_state(state)
            while True:
                try:
                    code = child.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    write_state(state)
            if code == 0 and args.session:
                state.update(status="packaging")
                write_state(state)
                commands = [
                    [sys.executable, str(ROOT / "scripts" / "export_ai_log.py"), "--session", str(args.session), "--complete"],
                    [sys.executable, str(ROOT / "scripts" / "provenance.py")],
                    [sys.executable, str(ROOT / "scripts" / "package_submission.py")],
                ]
                registration = json.loads((ROOT / "configs" / "submission.json").read_text())
                archive = ROOT.parent / f"{registration['rollnumber']}_A3.zip"
                commands.append([sys.executable, str(ROOT / "scripts" / "verify_archive.py"), str(archive),
                                 "--data-dir", str(ROOT.parent), "--record", str(ROOT.parent / "submission_verification.json")])
                # A heartbeat continues while the extracted quick reproduction runs.
                for command in commands:
                    task = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    while True:
                        try:
                            code = task.wait(timeout=10)
                            break
                        except subprocess.TimeoutExpired:
                            write_state(state)
                    if code:
                        break
                if code == 0:
                    plan = ROOT.parent / "Plan.md"
                    plan.write_text(plan.read_text().replace("- [ ] **T12", "- [x] **T12"))
                    state["archive"] = str(archive)
                    state["verification"] = str(ROOT.parent / "submission_verification.json")
            state.update(status="complete" if code == 0 else "failed", exit_code=code,
                         finished_at=datetime.now(timezone.utc).isoformat())
            write_state(state)
            if code:
                raise SystemExit(code)


if __name__ == "__main__":
    main()
