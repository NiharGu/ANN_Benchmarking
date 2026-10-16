# Report and submission review

The quick report is a validation preview. Full measurements must finish before
the report can be submitted. Presentation work proceeds without changing the
benchmark source or starting competing timing jobs.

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

Remaining dependent checks: full-data measurements and hypothesis conclusions,
the full PDF's final page count, final artifact hashes, complete AI-session export,
and quick reproduction from the extracted final archive. The supervisor runs
these in order after the active benchmark succeeds.
