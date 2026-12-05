"""CLI imports numerical libraries only after enforcing thread settings."""
import argparse
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"


def main():
    parser = argparse.ArgumentParser(description="Assignment 3 reproducible ANN benchmark")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--force", action="store_true", help="Ignore matching stage caches")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, help="Custom profile for testing; outputs remain isolated")
    parser.add_argument("--render-only", action="store_true", help="Regenerate figures/PDF from recorded results")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = args.config or root / "configs" / ("quick.json" if args.quick else "full.json")
    profile = json.loads(config.read_text())
    data = (args.data_dir or root.parent).resolve()
    output = (args.output_dir or root / "artifacts" / profile["mode"]).resolve()
    if args.render_only:
        import csv
        from .plotting import figures
        from .reporting import report
        summary = json.loads((root / "docs" / "records" / f"{profile['mode']}.json").read_text())
        if summary["profile"] != profile:
            parser.error("Recorded profile differs; run benchmark before rendering")
        with (output / "results" / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            for key in ("recall", "qps", "elapsed_s", "build_s", "bytes_per_vector"):
                row[key] = float(row[key])
            for key in ("effort", "repetition", "query_count", "index_bytes", "vector_count", "dimension", "threads", "seed"):
                row[key] = int(row[key])
            row["batch"] = row["batch"] == "True"
        if {r["fingerprint"] for r in rows} != {summary["fingerprint"]}:
            parser.error("Recorded summary and results have different fingerprints")
        figures(rows, summary, output / "results" / "figures")
        report(rows, summary, output / "report.pdf", root)
        return
    from .pipeline import Runner
    Runner(root, data, output, profile, args.force).run()


if __name__ == "__main__":
    main()
