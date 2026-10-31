# Report and submission review

The full report and measurements are complete. The latest quality review rechecked the original PDF and raw data, and improved presentation without changing measured searches.

| Assignment question | Implemented coverage |
| --- | --- |
| Fastest at recall 0.95 on each dataset | Page 2 names measured winners among tuning-selected target settings and explicitly states whether the index changes across datasets. Unmet targets remain visible. |
| Build cost, memory and PQ trade-off | Page 3 includes target/cost tables and quantitative PQ storage reductions, with achieved recalls attached to qualify comparisons. |
| What the two experiments imply | Pages 4–5 compare registered predictions to measured outcomes and explain why query mix and minority clusters can undermine headline averages. |
| 150K / 10M, 100 ms, 16 GB | Page 4 scales measured exact scan costs, treats 16 GB as 16 billion bytes, and labels unmeasured-scale ANN choices as candidates requiring retuning. |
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
