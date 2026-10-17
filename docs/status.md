# Verification and delivery status

Implementation has passed quick verification. The workspace `Plan.md` distinguishes
completed tickets from tickets awaiting full-data measurement or user inputs.

- Both hypotheses are registered at commit `8880c9f` before any runs.
- Suite: 29 tests passed in 4.76 seconds, including an isolated generated-HDF5
  end-to-end run, resume/render checks, cache invalidation and packaging rejection.
  New checks cover supervisor success/failure, process-lock enforcement, and
  rejection of unsafe or forbidden archive entries.
- Tiny end-to-end generated four figures and a five-page report.
- Quick run: 282.6 seconds before rendering, 315 raw timing rows, four figures
  and a five-page PDF. The final page was visually inspected for layout.
- Resume: 0.40 seconds before rendering; measured CSV remained byte-identical.
- Full-data run: the first process stopped with the interrupted execution session;
  SIFT exact-reference arrays survived. Resumed in its own host process session
  under supervisor PID 120588, independently confirmed alive after launcher exit.
  A process lock and heartbeat at `.cache/full_job.json` track actual progress.
  Follow `code/full.log` from the workspace root. The process may run for hours
  or days; no full results are claimed until the completion audit passes.
- Roll number: `2024115002`, registered in `configs/submission.json`.
- Additional validation: both complete database arrays loaded successfully;
  64 queries per full database agreed with stored neighbours at recall 1.0.
  This is a correctness smoke check, not a replacement for final 5,000-query runs.
- Final packaging: blocked on full measurements and complete raw
  AI conversation exports. No submission archive has been represented as ready.

The local session's visible prompts and responses were exported to
`../ai_log/conversation.json`. Refresh after the final reply; the manifest is
explicitly incomplete while this implementation session remains active.

Independent work completed while full timings run:

- Full-size Part 4 generator controls validated for all four registered ratios;
  the completion audit will compare measured occupancies to this preflight.
- Quick report updated with quantitative PQ savings, explicit cross-dataset
  winner comparison, and the assignment's 16 GB decimal memory budget.
- Quick raw recalls and difficulty-bin aggregates independently recomputed.
- Seven focused preflight/packaging tests passed, including positive audited
  fixtures and rejection of missing repetitions, artifact changes and incomplete
  AI transcripts. The artificial fixtures are confined to temporary test paths.
- Plan.md now separates completed implementation/preparation from dependent
  full-measurement and final-archive subtasks.

Full-data run audited successfully at 2026-10-17T04:24:56.738447+00:00. See records/full_completion.md and artifacts/full/report.pdf. Final packaging still needs a complete AI transcript export. Registered roll number: 2024115002.
