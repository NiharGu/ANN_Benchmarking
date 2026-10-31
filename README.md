# Assignment 3: ANN benchmarking

This repository implements exact FAISS L2 search, HNSW, IVF-Flat and IVF-PQ on
SIFT-128 and normalized GloVe-100. Part 3 studies query difficulty; Part 4 uses
a seeded cluster-imbalance generator. `../Plan.md` is the workspace ticket list.
See [docs/status.md](docs/status.md) for measured verification and pending work.

## Setup

Use Python 3.12 on Linux. From this directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

If Debian reports that `ensurepip` is unavailable, install the distribution's
`python3.12-venv` package, or use the existing system pip to populate an unseeded
environment without modifying system Python:

```bash
python3 -m venv --without-pip .venv
python3 -m pip --python .venv/bin/python install -r requirements.txt
```

FAISS is CPU-only. Direct dependencies are pinned in `requirements.txt`; the
validated environment's transitive versions are recorded in `requirements.lock`.
No ann-benchmarks runner is used. FAISS API references:
[index types](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes),
[threading and training FAQ](https://github.com/facebookresearch/faiss/wiki/FAQ),
[training seeds](https://faiss.ai/cpp_api/struct/structfaiss_1_1ClusteringParameters.html).

## Input data and commands

Keep these original ann-benchmarks files in the directory above `code/`:

```text
sift-128-euclidean.hdf5
glove-100-angular.hdf5
```

They must contain `train`, `test`, `neighbors` and `distances`. The loader checks
dimensions, 10,000 query rows, finite arrays and valid stored neighbour IDs.
GloVe database and query vectors are normalized; zero norms are rejected.

```bash
bash run_all.sh --quick             # 100K subset; intended <15 min on this laptop
bash run_all.sh                     # Full datasets; may take several days
bash run_verified_full.sh > full.log 2>&1  # Full run plus audit/summary commit
bash run_all.sh --quick --force     # Recompute every stage, ignoring caches
bash run_all.sh --data-dir /path/to/data
bash run_all.sh --quick --render-only  # Figures/PDF only, from existing records
.venv/bin/python -m pytest -q
```

Commands work from any working directory. `--data-dir` overrides the input
location. `--output-dir` overrides output location. Defaults are
`artifacts/quick/` and `artifacts/full/`, each containing `report.pdf` and
`results/{results.csv,figures/}`. Custom smoke profiles use `--config`; an included
`configs/tiny.json` exercises the entire pipeline with deliberately undersized
training sets and is unsuitable for conclusions.

Full and quick outputs are isolated. Quick mode produces the same report
components, clearly labelled QUICK, with fresh exact references on the subset.
Do not submit a quick report as full measurements. Resume by repeating the same
command; use `--force` for an independently rerun benchmark. Cache matching uses
full input-file SHA-256 hashes, compute-source contents, configuration, library
versions, CPU/platform and hypothesis commit. Presentation-only edits permit
rendering without remeasurement. JSON stages and reference arrays are atomic.

Completed stages remain after interruption. Stop with Ctrl-C and resume later.
The memory preflight refuses large builds if available RAM is insufficient;
close other applications and repeat the command. Indexes are released between
conditions. Cached indexes are not required: selected final configurations are
rebuilt with the same seed. Changes to inputs or compute code create a new cache.

`run_verified_full.sh` runs the default full profile, audits output cardinalities,
stored-neighbour agreement and report structure, then commits measured summaries
after the hypothesis registration. It updates completed full-data tickets in
`../Plan.md`. Follow progress with `tail -f full.log`; rerun the wrapper after an
interruption to resume. Keep compute source unchanged during a measurement run.

For a run that survives closing a terminal, launch the supervisor on the host:

```bash
setsid nohup .venv/bin/python scripts/background_run.py > job.log 2>&1 < /dev/null &
.venv/bin/python scripts/background_run.py --status
```

The supervisor holds an exclusive process lock and updates a heartbeat every ten
seconds in `.cache/full_job.json`. It records completion or the failing exit
code. A sandboxed terminal may terminate its descendants when the session ends;
use a normal host terminal for detached execution. `full.log` is append-only
across supervised resumes. The supervisor never invents completion from an old
log entry.

An optional `--session /path/to/rollout.jsonl` on the supervisor exports that
session after the full run finishes, refreshes the AI inventory, builds the
registered archive and performs its cache-free extracted quick reproduction.
Use this only when that session contains all AI work used for the project. The
archive and `../submission_verification.json` are recorded in the supervisor
state only after every step succeeds. Completed full artifacts are SHA-256
audited; packaging rejects any that changed after that audit.

## Measurement protocol

- Original query positions 0-4999 tune settings; 5000-9999 report final results.
  Quick mode takes positions 0-99 and 5000-5099, never an adjacent replacement
  split. Synthetic tuning/final queries use independent seeds and fixed values
  across all imbalance conditions.
- Euclidean geometry throughout; internal squared L2 is equivalent for ranking.
  Exact candidates come from `IndexFlatL2`, then candidate distances are
  recomputed in float64. Stored neighbour rankings are checked against exact
  references only for the full original database.
- Recall@10 requires all strictly closer neighbours. Alternative tenth-distance
  ties receive credit only up to available tie slots. Distances use `atol=1e-8`,
  `rtol=1e-6`; duplicate IDs and missing/out-of-range IDs get no extra credit.
- One FAISS/OpenMP/BLAS thread, warmed-up searches, `perf_counter`, median of five
  repetitions (three quick). Single-query timing includes Python loop, calls and
  output assignment. The exact batch baseline searches the whole final split in
  one call; it is kept separate from the single-query comparisons.
- Build time includes training plus insertion. Training samples and FAISS
  clustering/HNSW seeds are fixed at 2026. Serialized bytes measure index storage,
  not peak runtime memory or the externally retained database array.
- All ANN tuning finishes before final ANN searches. Freeze the tuning Pareto
  points, fastest settings reaching 0.90/0.95, and a highest-recall fallback.
  Target tables evaluate those same settings on final queries; failures remain
  visible. No interpolation or held-out retuning is used.

Configurations are in `configs/full.json` and `configs/quick.json`. PQ uses
8-bit codes, 16 sub-vectors for SIFT and 20 for GloVe. Full training samples have
up to 200K vectors. Build/search grids follow the approved plan.

Part 3 estimates mean Euclidean distance using a seeded sample of 4,096 vectors,
divides by the exact nearest distance and subtracts one. Tuning quartiles define
four final bins. Zero nearest distance stops the experiment because contrast is
undefined. Each index uses its tuning-selected 0.95 setting, or disclosed
highest-recall fallback.

Part 4 generates 32 Gaussian clusters in 32 dimensions, fixed center standard
deviation 1, spread 0.5, balanced fixed queries and one dominant cluster with
weight ratios 1/4/16/64. There are 100K vectors and 1,000 queries per split
(quick: 20K and 100). Counts use deterministic largest-remainder allocation.
Independent per-cluster random streams couple geometry across conditions.
HNSW M=16 and IVF-Flat nlist=256 are rebuilt per condition; search effort is
selected on control tuning queries and frozen. Each condition gets new truth.

## Architecture and recorded evidence

`src/ann_benchmark/` separates HDF5 data handling, ground truth, metrics, timing,
FAISS adapters, experimental definitions, tuning selection, results validation,
plotting, reporting and orchestration. Index adapters expose build/search,
search-effort adjustment, serialized size and cleanup. Metrics do not depend on
an ANN implementation. Report prose lives in `docs/report_content.json`.

`results.csv` contains each timed repetition with dataset/experiment/split,
build/search configuration, recall, elapsed seconds, QPS, build time, bytes,
dimensions, vector/query counts, seed, mode, thread count, source/hypothesis
commits and run fingerprint. Per-query recall and difficulty-bin assignments
are JSON columns, permitting bin figures to be traced to raw rows. Repetition
rows repeat a condition's recall; do not treat them as independent recall
observations. Build time is one observation per built index, repeated in timing
rows for association. Reported QPS is the median across repetition rows.

`docs/records/<mode>.json` records hardware, versions, selections, difficulty
bins, occupancies and provenance after each completed run. Intermediate arrays
and stages are ignored under `.cache/`. `--render-only` checks that the profile,
summary and CSV fingerprints match, then regenerates figures and the PDF.

The report answers all five assignment questions, including scale estimates.
Recommendations at 150K/10M explicitly extrapolate exact scan time and storage;
ANN speed/recall at unmeasured scales is not claimed. Review the authored
mechanistic interpretations and descriptive hypothesis comparisons before
submission. Limits include single build observations, untested thermals and
concurrency, and the particular synthetic geometry.

## Hypotheses, AI disclosure and submission

Both hypotheses were committed before the first experiment. Preserve `.git`.
Every run references that registration commit; commit completed experiment
summaries after runs. AI-generated code and explanations require your review.
Run `scripts/provenance.py` to refresh the per-file AI inventory, and export all
planning and implementation prompts/responses into `../ai_log/`.

`scripts/export_ai_log.py --session /path/to/rollout.jsonl` can export the visible
user prompts and assistant responses from this workspace's local Codex session.
It excludes internal reasoning and system/developer instructions. Run it again
after the final response, using `--complete` only once every AI session used for
the assignment is included. An in-progress export remains explicitly incomplete.

Once the raw exports are complete, create `../ai_log/transcript_manifest.json`:

```json
{"complete": true, "files": ["planning_export.json", "implementation_export.json"]}
```

List actual complete exports, not session summaries. Supply your roll number,
finish full measurements, review the five-page report, commit summaries and
ensure Git is clean. Then:

```bash
.venv/bin/python scripts/provenance.py
.venv/bin/python scripts/package_submission.py --rollnumber 2024115002
```

The packager rejects quick results, incomplete full-data cardinalities, dirty
Git state, missing figures/transcripts and reports exceeding five pages. It
includes only tracked project files, actual `.git`, the report, results CSV,
four figures and AI logs. It excludes environments, datasets, indexes and caches.
It refuses to overwrite an existing archive unless `--replace` is supplied.
Replacement is atomic: a failed build preserves the previous archive. Extract the archive to a temporary
directory, install requirements, and run its quick command with `--data-dir`
pointing to the external originals. Submit `<rollnumber>_A3.zip` on Moodle by
25 October 2026, 23:59 IST.

To perform that extraction/reproduction check automatically:

```bash
.venv/bin/python scripts/verify_archive.py ../2024115002_A3.zip --data-dir .. --record ../submission_verification.json
```

The registered default roll number is `2024115002`; omitting `--rollnumber` uses
`configs/submission.json`. An explicit argument overrides that default.

## Assignment re-audit

`docs/assignment_checklist.md` maps the original PDF's requirements to evidence.
Run the independent raw-result audit after a full run, with datasets available:

```bash
.venv/bin/python scripts/audit_assignment.py --data-dir ..
```

It verifies full data/source hashes, database and query sizes, every tuning grid,
five repetitions per condition, tuning-only frozen selections, target settings,
per-query recall aggregates, difficulty bins, synthetic controls, report layout
and Git integrity. Its machine-readable record is in
`docs/records/assignment_audit.json`. No performance timings are rerun.

The report explicitly marks unreachable IVF-PQ targets. Aggregate cluster-imbalance
results do not support the registered prediction. Exploratory analysis during the
quality review reconstructs final query labels from the unchanged generator
(seed + 3) and shows a hidden dominant-cluster failure: at ratio 64, HNSW recall
is 0.8250 and IVF-Flat 0.4625, versus 0.9906/0.9656 on control. These use the
same recorded per-query scores and frozen effort; no tuning was repeated.
The dominant subgroup has only 32 queries, so its evidence is descriptive,
not a significance claim. This analysis is in plotting.py (presentation-only,
excluded from computation fingerprints), and is tested against generated queries.

## Report layout and graph visibility

The five pages cover protocol/exact baseline; main trade-offs; operating costs
and deployment; GloVe difficulty and limitations; and synthetic imbalance.
Numbered captions and Q1–Q5 labels connect evidence to the assignment questions.
All figures preserve measured coordinates and use consistent colors plus
independent dash/marker encodings. The exact baseline has a dotted reference
line and star; near-overlapping difficulty curves have a labelled detail panel.
Synthetic overall and subgroup recall occupy separate panels in one main figure.

Tests include an exhaustive NumPy oracle for exact distances/tie-aware recall,
identical-curve visibility regression, and report question/page/image/glyph
checks. These additions do not change measurement source fingerprints.
