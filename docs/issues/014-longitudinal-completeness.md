---
title: Longitudinal and completeness reports in the pipeline
labels: [analysis, reporting]
depends_on: ["011", "007"]
---

## Why
The DSMC completeness reports are currently updated by hand, and there is no
view of change across sessions.

## Tasks
- [ ] Generate `dsmc_complete_counts.csv` and `dsmc_missing_tasks.csv` from the analysis dataset (#011) inside the nightly run.
- [ ] Add `meta/beh_change.csv`: per subject and metric, the session 2 − session 1 and session 3 − session 1 change.
- [ ] Add a group plot per construct under `group/plots/` showing session means with error bars.

## Acceptance criteria
- The DSMC files match the current hand-made versions on today's data (or the differences are explained).
- The nightly Action refreshes all three outputs.
