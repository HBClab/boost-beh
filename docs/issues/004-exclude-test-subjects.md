---
title: Exclude test and pilot subjects explicitly
labels: [data-integrity]
depends_on: ["003"]
---

## Problem
Subjects `0` and `1` (staff test runs) appear in the masters, e.g. the first
row of `wl_master.csv` is subject `0`. Every analyst will have to remember to
filter them.

## Tasks
- [ ] Confirm the full list of test or pilot IDs with the study team.
- [ ] Add `EXCLUDED_SUBJECTS` as a module-level constant (or a small `config/excluded_subjects.csv` with a reason column).
- [ ] Apply the exclusion in `META_RECREATE` so the masters are clean, while subject-level files stay on disk.
- [ ] Write excluded rows to `meta/excluded_rows.csv` for traceability.

## Acceptance criteria
- No excluded ID appears in any `meta/*_master.csv`.
- A test asserts that an excluded subject in the fixture tree is dropped.
