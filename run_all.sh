#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$PROJECT_DIR/.cache/matplotlib"
mkdir -p "$MPLCONFIGDIR"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -x "$PROJECT_DIR/.venv/bin/python" ]]; then
    BENCHMARK_PYTHON="$PROJECT_DIR/.venv/bin/python"
else
    BENCHMARK_PYTHON="${BENCHMARK_PYTHON:-python3}"
fi
exec "$BENCHMARK_PYTHON" -m ann_benchmark "$@"
