---
title: Generate or retire orphaned meta outputs
labels: [data-integrity]
depends_on: []
---

## Problem
Several outputs are not written by any code in the repo, so they go stale
silently:
- `meta/master_acc.csv`
- `meta/dsmc_complete_counts.csv`, `meta/dsmc_missing_tasks.csv` (last updated by hand in commit `75fd04f`)
- `meta_file.csv` and `data.json` at the repo root

## Tasks
- [ ] For each file, find out who uses it (ask the team) and how it was produced.
- [ ] Either add a generator to the pipeline (e.g. a `dsmc` domain in `META_RECREATE`) or delete the file and note that in the PR.
- [ ] If kept, run it from `Handler._run_meta_if_needed` so the nightly Action refreshes it.

## Acceptance criteria
- Every file in `meta/` and the repo root is either produced by `python code/main_handler.py all` or removed.
