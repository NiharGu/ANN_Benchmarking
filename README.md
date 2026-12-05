# ANN Benchmarking

A CPU benchmark of exact and approximate nearest-neighbour search using FAISS,
created for CS4.406: Information Retrieval & Extraction, Assignment 3.
It compares HNSW, IVF-Flat, and IVF-PQ on SIFT-128 and GloVe-100, then studies
query difficulty and controlled cluster imbalance.

This checkout keeps source code, tests, configurations, registered hypotheses,
and historical measurement summaries. Datasets, generated reports, raw result
exports, and run caches are omitted. Download the data separately to regenerate
outputs.

## Search methods

| Method | How it searches | Trade-off |
| --- | --- | --- |
| Exact (`IndexFlatL2`) | Compare against every full vector | Reference answers; expensive full scans |
| HNSW (`IndexHNSWFlat`) | Navigate a hierarchical graph of neighbouring vectors | Fast high-recall search; graph memory and construction costs |
| IVF-Flat (`IndexIVFFlat`) | Search selected cluster lists using full vectors | Less scanning; neighbours in unsearched lists may be missed |
| IVF-PQ (`IndexIVFPQ`) | Search selected lists using compressed residual codes | Smaller storage; additional distance approximation error |

HNSW's `M` controls connectivity, `efConstruction` controls build exploration,
and `efSearch` controls query exploration. IVF's `nlist` is the number of learned
coarse centres; `nprobe` is the number of lists searched per query.

PQ encodes the difference between a vector and its assigned coarse centre.
It splits that residual into `m` subvectors, each encoded using its position's
shared codebook. With 8-bit codes, each subvector takes one byte. This project
uses 16 subvectors for SIFT and 20 for GloVe. Vector IDs, centres, codebooks, and
bookkeeping add storage beyond these codes. Increasing `nprobe` cannot remove
PQ quantization error. Exact re-ranking is not implemented.

## Data and measurement protocol

| Dataset | Database vectors | Dimensions | Preparation |
| --- | ---: | ---: | --- |
| SIFT | 1,000,000 | 128 | Euclidean distance |
| GloVe-100 | 1,183,514 | 100 | Normalize database and queries, then use Euclidean distance |

- Original query positions 0–4999 tune parameters; 5000–9999 provide final evaluation.
- All ANN tuning finishes before final ANN searches. Freeze the fastest settings
  meeting recall 0.90/0.95, Pareto trade-off points, and a highest-recall fallback.
- Exact FAISS results provide reference neighbours. Candidate distances are
  recomputed in float64. Full-database stored-neighbour agreement was 1.0 on both datasets.
- Custom recall@10 credits strict neighbours and alternative ties at the tenth
  distance. Boundary credit is capped by available tie slots, so extra ties
  cannot replace missing strict neighbours. Duplicate and invalid IDs receive
  no extra credit. Tolerances: `atol=1e-8`, `rtol=1e-6`.
- CPU-only, one FAISS/OpenMP/BLAS thread, sequential conditions, warmed-up queries.
  Full mode uses five timing repetitions and median QPS; quick mode uses three.
- ANN timing searches one query at a time. Exact search also has a separate
  whole-split batch baseline. Loading, reference generation, and recall evaluation
  are excluded; Python search calls, loop, and output assignment are included.
- Build time includes training and insertion, measured once per build. Serialized
  index bytes do not measure process RAM, retained input arrays, or peak build memory.
- Seed 2026; IVF training samples contain up to 200,000 database vectors.

| Parameter | Full sweep |
| --- | --- |
| HNSW `M` | 8, 16, 32 |
| HNSW `efConstruction` | 200 |
| HNSW `efSearch` | 16, 32, 64, 128, 256, 512, 1024 |
| IVF `nlist` | 256, 1024, 4096 |
| IVF `nprobe` | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, plus exhaustive probing; capped and deduplicated |

## Experiments

### Query difficulty on GloVe

Relative contrast is the mean Euclidean distance to a seeded sample of 4,096
vectors divided by exact nearest-neighbour distance, minus one. Lower contrast
means the nearest neighbour stands out less clearly from ordinary vectors.

Tuning quartiles define four final-query difficulty bins. Each index keeps one
configuration across all bins: its tuning-selected 0.95 setting or highest-recall
fallback. The registered hypothesis predicts lower recall for lower contrast.

### Controlled cluster imbalance

Generate 100,000 vectors in 32 dimensions from 32 Gaussian clusters. Centre
standard deviation is 1; within-cluster standard deviation is 0.5. Increase one
cluster's occupancy weight through 1 (control), 4, 16, and 64 while holding total
count, centres, spread, and approximately balanced queries fixed. Independent
seeded streams couple geometry across conditions. Tuning and final query sets
are separate, with 1,000 queries each.

Rebuild HNSW (`M=16`, `efConstruction=200`) and IVF-Flat (`nlist=256`) for each
condition and recompute exact truth. Select search effort on the control and
freeze it: the historical run selected `efSearch=64` and `nprobe=8`.
The hypothesis predicts greater aggregate recall/speed degradation for IVF-Flat.

Both hypotheses were committed before experiments; see [hypothesis.md](hypothesis.md).

## Historical findings

These results come from the recorded full run, which produced 1,435 raw timing
rows. They are not freshly measured by cloning this repository. Historical
summaries and provenance remain in [docs/records/](docs/records/).

### High-recall search

Settings were selected on tuning queries; recall and QPS below use final queries.

| Dataset | Index | Settings | Recall@10 | Median QPS | Build (s) | Size (MiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| SIFT | HNSW | `M=16`, `efSearch=64` | 0.9709 | 7,919.2 | 354.15 | 625.87 |
| SIFT | IVF-Flat | `nlist=4096`, `nprobe=64` | 0.9743 | 1,768.0 | 99.36 | 497.94 |
| GloVe | HNSW | `M=32`, `efSearch=512` | 0.9664 | 690.7 | 694.15 | 758.65 |
| GloVe | IVF-Flat | `nlist=4096`, `nprobe=512` | 0.9675 | 284.6 | 86.07 | 462.10 |

HNSW was fastest at recall ≥0.95 on both datasets among tested selections, but
cost more build time and storage. GloVe required greater exploration/probing.

No tested IVF-PQ configuration reached recall 0.90 or 0.95. Highest-tuning-recall
PQ configurations achieved final recall 0.5891 on SIFT and 0.5389 on GloVe,
using approximately 26.3 and 29.5 bytes/vector. That saved about 95.0% and 92.8%
storage relative to the selected IVF-Flat indexes, at substantially lower recall.
These are not equal-accuracy storage comparisons.

Exact search achieved 40.1 QPS on SIFT and 42.9 on GloVe for individual queries.
Batching achieved 109.2 and 121.4 QPS, sharing overhead and enabling efficient
matrix operations. Batch throughput is kept separate from ANN comparisons.

### Query difficulty

| Index | Hardest-bin recall | Easiest-bin recall |
| --- | ---: | ---: |
| HNSW | 0.8977 | 0.9976 |
| IVF-Flat | 0.9078 | 0.9956 |
| IVF-PQ | 0.3636 | 0.7011 |

All three supported the predicted direction: difficult queries had lower recall.
High overall recall can hide poorer accuracy on particular queries.

### Imbalance and hidden failures

The aggregate results did **not** support the registered hypothesis. Between
control and ratio 64, HNSW overall recall changed from 0.9912 to 0.9872, while
IVF-Flat changed from 0.9777 to 0.9828. Throughput increased for both.

Exploratory subgroup analysis found dominant-cluster recall fell from 0.9906 to
0.8250 for HNSW and from 0.9656 to 0.4625 for IVF-Flat. Only 32 of 1,000 final
queries concerned this cluster, so its deterioration was diluted in the average.
This post hoc finding does not confirm the aggregate prediction or establish
the proposed minority-cluster mechanism. The subgroup is small, and no
statistical-significance claim is made.

### Hardware, scale estimates, and limits

Recorded machine: Intel Core i5-1240P, 16 logical CPUs, about 15.34 GiB usable RAM,
Linux, Python 3.12.3, NumPy 1.26.4, and faiss-cpu 1.15.0. Execution used one thread.

Linear exact-search estimates suggest 150K vectors fit a 100 ms/query budget:
approximately 3.7 ms for SIFT and 3.0 ms for GloVe. At 10M, estimates rise to
249.4 and 197.1 ms. HNSW is a candidate at that scale, with projected index
storage around 6.56–6.72 GB. These are extrapolations, not measured 10M latency,
recall, or runtime-memory guarantees; retuning and measurement remain necessary.

Limits include single build observations, one synthetic seed, a small dominant
subgroup, untested concurrency, cold caches, thermals, and other machines.
Graph paths and coarse partition behaviour were not directly instrumented.

## Run locally

Use Python 3.12 on Linux. From the repository root containing `run_all.sh`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Download the original ann-benchmarks HDF5 datasets separately and put them in
one directory:

```text
/path/to/data/sift-128-euclidean.hdf5
/path/to/data/glove-100-angular.hdf5
```

The loader expects `train`, `test`, `neighbors`, and `distances`, including all
10,000 original queries. Quick mode also reads the original files.

```bash
# 100K database vectors; 100 tuning and 100 final queries per dataset.
bash run_all.sh --quick --data-dir /path/to/data

# Full datasets and parameter sweeps; can take several days.
bash run_all.sh --data-dir /path/to/data

# Ignore matching stage caches for a fresh quick measurement.
bash run_all.sh --quick --force --data-dir /path/to/data

# Unit and integration tests use small fixtures.
.venv/bin/python -m pytest -q
```

Quick mode preserves query positions 0–99 and 5000–5099 and recomputes exact
truth for the subset. A historical extracted-archive quick reproduction took
about five minutes on the recorded laptop; runtime varies by environment.

Outputs default to `artifacts/quick/` or `artifacts/full/`:

```text
report.pdf
results/results.csv
results/figures/sift_tradeoff.png
results/figures/glove_tradeoff.png
results/figures/query_difficulty.png
results/figures/cluster_imbalance.png
```

Use `--output-dir /path/to/output` to override the destination. CSV rows contain
individual timing repetitions, configurations, costs, recall, per-query scores,
and provenance. The figures show recall/QPS frontiers, difficulty-bin recall,
and overall versus subgroup accuracy and throughput under imbalance.

Interrupted runs resume matching stages in `.cache/`; fingerprints include
input hashes, computation sources, configuration, environment, and hypothesis
commit. `--render-only` regenerates plots and PDF once the matching raw CSV and
summary exist. Historical summary JSON alone cannot regenerate every output.

## Code map

| Location | Responsibility |
| --- | --- |
| `src/ann_benchmark/data.py` | HDF5 validation, normalization, query splits |
| `src/ann_benchmark/indexes.py` | FAISS construction, search settings, serialized size |
| `src/ann_benchmark/ground_truth.py` | Exact references and float64 distances |
| `src/ann_benchmark/metrics.py` | Tie-aware recall |
| `src/ann_benchmark/timing.py` | Warm-up and repeated timing |
| `src/ann_benchmark/analysis.py` | Median aggregation, Pareto frontiers, tuning selections |
| `src/ann_benchmark/experiments.py` | Contrast, bins, seeded synthetic generator |
| `src/ann_benchmark/pipeline.py` | Sequential orchestration and resumable stages |
| `src/ann_benchmark/plotting.py` | Trade-off, difficulty, imbalance figures |
| `src/ann_benchmark/reporting.py` | PDF generation |
| `configs/` | Full, quick, tiny smoke-test profiles |
| `tests/` | Correctness, pipeline, provenance, plotting, packaging checks |
| `docs/records/` | Historical summaries and audits |
| `scripts/` | Original assignment auditing, supervision, AI export, packaging |

Assignment packaging utilities remain for reference. They require regenerated
full artifacts and complete AI transcripts, which this source-focused checkout
does not include. Historical audits describe the original run, not a fresh
validation of the cleaned workspace.
