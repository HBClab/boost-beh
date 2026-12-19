---
title: Add tests for CC, PS, MEM QC and META_RECREATE
labels: [good-first-issue, tests]
depends_on: []
---

## Why
`tests/` covers WL QC and CSV conversion only (9 tests). CC, PS and MEM
threshold logic and the `META_RECREATE` aggregation have no tests, so later
refactors (#008–#010) have no safety net.

## Tasks
- [ ] Add small fixture CSVs to `tests/fixtures/` for one CC task (AF), one PS task (LC), and one MEM task (FN). Synthetic data is fine; do not copy real participant files.
- [ ] `tests/data_processing/test_cc_qc.py`: category 1 above threshold, category 2 when a condition is at or below threshold, max-RT run detection.
- [ ] `tests/data_processing/test_ps_qc.py`: same for PS, including the DSST branch.
- [ ] `tests/data_processing/test_mem_qc.py`: accuracy, mean RT and count rollups.
- [ ] `tests/data_processing/test_meta.py`: build a temp `data/` tree, run `META_RECREATE(data_root=..., meta_root=...)` for each domain, and assert columns and row counts.

## Acceptance criteria
- `pytest` passes locally and in CI.
- Each QC class has at least one pass and one flag case.
