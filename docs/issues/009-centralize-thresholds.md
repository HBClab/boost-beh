---
title: Centralize QC thresholds in one config module
labels: [refactor]
depends_on: ["002"]
---

## Problem
QC cutoffs are spread out: accuracy thresholds are passed as literals from the
`qc_*_dfs` call sites in `main_handler.py`; max-RT limits live in
`QC_UTILS`; WL cutoffs (`WL_MATCH_THRESHOLD`, `WL_QC_MEAN_SIMILARITY_MIN`) sit
in `utils.py`. It is hard to answer "what are our QC rules?".

## Tasks
- [ ] Create `code/data_processing/qc_config.py` with UPPER_SNAKE_CASE constants per task.
- [ ] Replace the literals at every call site.
- [ ] Reference the config from the data dictionary (#001).

## Acceptance criteria
- `grep` finds no threshold literals in the QC modules or `main_handler.py`.
- Existing tests still pass and QC outputs are byte-identical on the fixture data.
