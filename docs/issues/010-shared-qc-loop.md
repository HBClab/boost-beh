---
title: Share one QC loop across constructs
labels: [refactor]
depends_on: ["002", "009"]
---

## Problem
`qc_cc_dfs`, `qc_ps_dfs`, `qc_mem_dfs` and `qc_wl_dfs` in `main_handler.py`
repeat the same steps: extract subject, version and session; run QC; plot;
normalize the category; save. Session extraction differs slightly between
them, which is one source of #003.

## Tasks
- [ ] Define a small interface (e.g. `TaskQC.run(df) -> (df_all, category)` and `TaskQC.plot(df_all)`).
- [ ] Wrap each construct's QC class in it.
- [ ] Replace the four methods with one loop in `Handler`, using the shared session helper from #003.
- [ ] Keep the skipped-subject logging.

## Acceptance criteria
- `python code/main_handler.py all` produces the same files in `data/` and `meta/` before and after the change (diff them).
- Adding a new task only needs a new `TaskQC` entry.
