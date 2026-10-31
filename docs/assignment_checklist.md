# Requirement-by-requirement assignment re-audit

Source: the original three-page **Assignment 3: Benchmarking Approximate Nearest
Neighbour Search** PDF. Roll number: **2024115002**. This review checks the
assignment itself rather than treating completion of the implementation plan as
proof of correctness.

## Measured implementation

| PDF requirement | Evidence and outcome |
| --- | --- |
| SIFT 1M, 128D; GloVe 1.18M, 100D | Full CSV has 1,000,000 and 1,183,514 vectors respectively; input SHA-256 and compute fingerprints match. |
| Normalize GloVe and use Euclidean distance | Both database and queries normalized by the loader; all FAISS adapters use L2. Float64 squared L2 is used consistently for tie decisions. |
| First 5,000 queries tune; final 5,000 report | Original positional splits 0–4999 / 5000–9999 retained. Final parameters reconstructed solely from tuning rows. |
| Exact FAISS baseline and custom recall@10 | IndexFlatL2 reference; independently recomputed candidate distances; strict neighbours and alternative boundary ties credited correctly. Unit tests include missing strict neighbours, duplicate IDs and sentinels. |
| Compare exact results with stored neighbours | Tie-aware agreement is 1.0 on both full query sets. |
| Time exact one at a time and in one batch | Both modes have five measurements; report distinguishes median QPS and explains batching/data reuse. |
| HNSW, IVF-Flat, IVF-PQ on both datasets | Three build settings per index, complete search-parameter sweeps. HNSW/IVF-Flat exceed 0.95; tested PQ settings do not. |
| One query at a time, one thread, repeat/median | Five repetitions per full condition; FAISS and BLAS/OpenMP metadata record one thread; custom timing code. |
| Two best-trade-off plots plus exact reference | Two report figures use final results from settings frozen on tuning data; exact single-query reference included. |
| QPS at 0.90 and 0.95 | Measured target settings are shown with achieved final recall. PQ targets are marked unmet, without invented/interpolated numbers. |
| Build time, index size and bytes/vector at 0.95 | Tables report training plus insertion and serialized size. Unreachable PQ target rows are blank; highest-recall PQ build cost and storage savings are separately qualified. |
| Explain inability to reach high recall | Report explains PQ approximation error persists even when coarse-list probing is exhaustive. |
| Standard-data experiment from the permitted list | GloVe query difficulty: seeded 4,096-vector mean-distance sample; tuning quartiles; four final bins; all three indexes. Bin means verified independently from CSV scores. |
| Separate generated-data experiment on at least two indexes | Seeded Gaussian cluster imbalance with HNSW and IVF-Flat; distinct from query difficulty. |
| Three settings plus unchanged control | Ratios 4/16/64 and equal-occupancy control 1. Size, dimensions, centroids, spread and query sets held fixed. |
| At most 500K generated vectors; reproducible generator | 100K vectors per condition. Full-size preflight independently checks repeatability, fixed queries, coupled geometry and occupancy. |
| Hypotheses committed before experiments | Both registered at 8880c9f; this commit precedes measured source c64d2b5 and the result-history commits. |
| Part 4 one main figure and at most one page | One three-panel figure and discussion on report page 5. |
| Report at most five pages; all five questions | Five-page PDF. Winners, costs, experiments, deployment estimates and two tested/untested limitations are covered. |
| One machine, specs and versions; own metrics/timing/plots | Hardware and libraries recorded; no ann-benchmarks runner or external benchmark results used. |

## Submission and reproduction

| PDF deliverable | Evidence and outcome |
| --- | --- |
| Correct ZIP name and only required roots | `2024115002_A3.zip`; only report.pdf, code/, results/ and ai_log/. |
| code/ includes actual .git, README, requirements and generator | Allowlist includes tracked project sources and full Git object history; Git integrity checked after extraction. |
| bash run_all.sh regenerates report components | Full pipeline completed from the supplied input files. Output locations, installation and external data override documented. |
| bash run_all.sh --quick under 15 minutes | Cache-free extracted-archive reproduction is timed and recorded in the workspace submission_verification.json. This record includes the verified ZIP SHA-256 after this re-audit. |
| results.csv and all figures | 1,435 raw repetition rows, with per-query recall and bin records; four figures. |
| All AI prompts/responses and per-source attribution | Visible conversation, generated tool inputs/code and question replies exported; source inventory includes every tracked project file. Snapshot timestamp and completeness are declared. |
| No datasets, indexes, environments or caches in ZIP | Archive path validation and explicit allowlist enforce exclusions. |

## Scientific limits retained honestly

- IVF-PQ achieves lower recall at the tested compression settings. This is a
  measured failure to reach the targets, not an absent implementation.
- The preregistered aggregate imbalance result does not support greater IVF-Flat
  degradation. Exploratory dominant-cluster analysis now reveals the hidden
  failure: HNSW 0.9906 to 0.8250; IVF-Flat 0.9656 to 0.4625. Balanced queries
  dilute this cluster to 32/1,000 queries. This supports a narrower descriptive
  interpretation, not a claim that the original aggregate hypothesis succeeded.
  Multiple seeds, larger query samples and direct mechanism instrumentation are
  not available.
- Recommendations at 150K/10M are labelled extrapolations. Serialized bytes do
  not include peak training RAM, and unmeasured ANN latency is not guaranteed.
- Report interpretations still require the student's review; this audit does
  not predict an instructor's grading judgement.

## Audit evidence

`records/assignment_audit.json` contains 84 independently evaluated checks against
the full raw CSV and metadata. The test suite has 42 passing tests after the
re-audit fixes. Final archive integrity, clean extracted quick reproduction and
the archive hash are recorded outside the ZIP in `../submission_verification.json`.
