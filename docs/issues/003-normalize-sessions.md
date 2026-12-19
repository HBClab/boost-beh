---
title: Normalize session values across all masters
labels: [data-integrity]
depends_on: ["002"]
---

## Problem
Session values are inconsistent across `meta/`:
- `cc_master.csv` has sessions `1`, `2`, `3`, but also `33` (12 rows), `nan` (139 rows) and a stray literal `session` row (a header written as data).
- `master_acc.csv` uses floats like `2.0`.
- WL has a `33` session too.

Joins across tasks on `(subject_id, session)` will silently drop or duplicate rows.

## Tasks
- [ ] Add one `normalize_session()` helper in `code/data_processing/utils.py`, used by `meta.py` and `main_handler.py`.
- [ ] Output an integer session; map `2.0` → `2`.
- [ ] Investigate `33` and `nan`: trace them back to the raw JATOS submissions and decide (with the study team) whether they are typos for `3`, missing, or real. Record the decision in the issue.
- [ ] Stop the header row leaking into `cc_master.csv`.
- [ ] Rows that cannot be resolved go to `meta/qc_session_issues.csv` instead of the masters.

## Acceptance criteria
- Every master has only valid integer sessions.
- Unit tests cover `1`, `"1"`, `1.0`, `"ses-1"`, `nan`, `33`.
