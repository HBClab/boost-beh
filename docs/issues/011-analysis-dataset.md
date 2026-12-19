---
title: Build the subject × session analysis dataset
labels: [analysis]
depends_on: ["008", "004"]
---

## Why
This is what analysts actually load: one row per subject per session with
every task's summary scores side by side.

## Tasks
- [ ] Pivot `beh_long.csv` (#008) into `meta/beh_analysis_wide.csv`, with column names like `AF_inc_accuracy` and `AF_inc_mean_rt`.
- [ ] Include `site`, `study`, `session`, the date per task, and a QC category per task.
- [ ] Add a `n_tasks_complete` column and a per-task availability flag.
- [ ] Keep column naming rules in the data dictionary.

## Acceptance criteria
- One row per `(subject_id, session)`; no duplicates.
- Every score traces back to a row in `beh_long.csv` (test this on fixtures).
