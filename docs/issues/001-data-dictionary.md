---
title: Write a data dictionary for every output CSV
labels: [good-first-issue, docs]
depends_on: []
---

## Why
Analysts and new contributors have no single place that explains what each
column in `meta/*.csv` means, its units, or how it was scored. Writing this is
also the fastest way to learn the pipeline end to end.

## Scope
`meta/cc_master.csv`, `mem_master.csv`, `ps_master.csv`, `wl_master.csv`,
`wl_master_wide.csv`, `master_acc.csv`, `dsmc_complete_counts.csv`,
`dsmc_missing_tasks.csv`, plus the per-subject files under
`data/<study>/<site>/<subject>/<task>/data/` and their `cat-N` filename code.

## Tasks
- [ ] Create `docs/data_dictionary.md`.
- [ ] For each file: what one row represents, the key columns, and who writes it (function + module).
- [ ] For each column: type, units (ms, %, count), allowed values, and the scoring rule with a link to the code.
- [ ] Document every `condition` code per task (e.g. AF `con`/`inc`, FN `1`/`2`).
- [ ] Document QC categories 1/2/3 per construct and the thresholds behind them.
- [ ] List open questions you could not answer from the code at the bottom.

## Acceptance criteria
- Every column of every `meta/` CSV appears in the dictionary.
- Each scoring rule links to a file and line in `code/`.
