#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if bash "$PROJECT_DIR/run_all.sh" "$@"; then
    "$PROJECT_DIR/.venv/bin/python" "$PROJECT_DIR/scripts/finalize_full.py"
else
    echo "Full run stopped. Review full.log, then repeat this command to resume." >&2
    exit 1
fi
