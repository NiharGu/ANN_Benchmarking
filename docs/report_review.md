# Report and submission review

The full report and measurements are complete. The latest quality review rechecked the original PDF and raw data, and improved presentation without changing measured searches.

| Assignment question | Implemented coverage |
| --- | --- |
| Fastest at recall 0.95 on each dataset | Page 1 names measured winners among tuning-selected target settings and explicitly states whether the index changes across datasets. Unmet targets remain visible. |
| Build cost, memory and PQ trade-off | Page 2 includes target/cost tables and quantitative PQ storage reductions, with achieved recalls attached to qualify comparisons. |
| What the two experiments imply | Pages 3–4 compare registered predictions to measured outcomes and explain why query mix and cluster-specific failures can undermine headline averages. |
| 150K / 10M, 100 ms, 16 GB | Page 5 scales measured exact scan costs, treats 16 GB as 16 billion bytes, and labels unmeasured-scale ANN choices as candidates requiring retuning. |
| Two misleading benchmark effects | Page 5 discusses workload shape and machine effects, distinguishing performed controls from untested concurrency, cache and thermal effects. |

Independent checks completed:

- Recomputed every quick row's mean recall from its recorded per-query scores.
- Recomputed difficulty-bin recalls from the frozen settings and recorded bins.
- Confirmed all four figures and a five-page PDF after the report changes.
- Visually inspected the cost page: tables, PQ comparisons and notes fit.
- Packager accepts complete audited test fixtures and rejects changed artifacts,
  incomplete transcripts and missing timing repetitions.
- Full synthetic preparation validates size, seeds, independent query splits,
  fixed queries, increasing imbalance and coupled cluster geometry at all four
  registered conditions; results are in `records/synthetic_preflight.json`.

Latest quality review:

- Added full grids, repetitions, selected build/search settings, contrast formula
  and boundaries, actual occupancies, and quantitative difficulty comparisons.
- Moved legends off data and added observed timing ranges to the synthetic figure.
- Reconstructed generator labels from the final-query seed and discovered a
  dominant-cluster recall failure hidden by the balanced-query aggregate.
- Added dominant-cluster curves to the existing one-main-figure Part 4 page;
  explicitly labelled this analysis exploratory and noted its 32-query subgroup.
- Tests verify reconstructed labels reproduce actual generated final queries;
  the audit independently checks subgroup scores and weighted overall means.
- The current archive's extracted reproduction is recorded in the workspace
  submission_verification.json and bound to its SHA-256.

Scientific interpretation: the registered overall-recall prediction remains
unsupported. The new subgroup analysis is post hoc and changes neither data,
search effort nor query composition. It reveals an existing dominant-cluster
failure instead of selecting new conditions to obtain the desired result. The
report explicitly distinguishes these findings and avoids significance claims.

## Report redesign and visibility review

The report follows the Part 5 question order: (1) Q1 winners and both trade-off
figures; (2) Q2 operating-point/cost tables, PQ trade-offs and exact baseline;
(3) Q3 standard-data experiment; (4) Q3 synthetic experiment, including all of
Part 4 on one page; (5) Q4 recommendations followed by Q5 limitations and the
supporting measurement protocol. This retains every required figure and table.
Figures have numbered captions and tables state their selection/measurement
scope. Image aspect ratios are preserved; unsupported numerical glyphs are
checked by the end-to-end test.

The exact reference is now a visible dotted horizontal throughput guide with a
star at recall 1.0. ANN methods have distinct dash patterns and transparent,
differently sized circle/square/triangle markers. Legends sit outside trade-off
and synthetic data areas. GloVe difficulty uses an overview plus an explicitly
expanded detail panel. The synthetic figure separates overall recall, dominant
recall and throughput so nearby lines do not hide behind one another. No
measured coordinate is shifted to make a line visible.

The implementation and existing tests cover the assignment requirements. Added
an independent exhaustive NumPy oracle for FAISS exact distances and tie-aware
recall, including normalized vectors and more than 32 tied neighbours. A graph
regression test uses deliberately identical curves and checks retained values,
distinct encodings and a visible exact baseline. Larger query samples, multiple
seeds and instrumented failure mechanisms would strengthen generalization, but
are scientific extensions rather than missing assignment requirements.

The final raw-result audit now also extracts the PDF text and checks printed
baseline, target, cost, extrapolation, bin and subgroup numbers against recorded
measurements, plus Q1–Q5 coverage and unsupported glyphs (84 checks total).

## Final consistency check

Part 3 explicitly states that the measured direction supports the registered
hypothesis for all three indexes, without statistical significance claims. Part 4
separately states that its aggregate prediction was unsupported and that the
post hoc dominant-cluster result does not establish the originally proposed
minority-cluster mechanism. No recorded measurements were changed.
