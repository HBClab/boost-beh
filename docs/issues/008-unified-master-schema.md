---
title: One long-format schema for all masters
labels: [refactor, schema]
depends_on: ["003", "005"]
---

## Problem
Each construct writes a different shape:
- CC: long, `accuracy, mean_rt`
- MEM: long, `count_correct, mean_rt, accuracy`
- PS: long, `count_correct` only
- WL: wide, one column per block

Downstream code needs a special case for every task.

## Proposal
One tidy table, `meta/beh_long.csv`:

`task, construct, subject_id, session, site, study, date, condition, metric, value, qc_category`

where `metric` is one of `accuracy`, `mean_rt`, `count_correct`, `recall_count`, …
The existing per-construct masters stay as views derived from it, so current
consumers do not break.

## Tasks
- [ ] Agree the column list in this issue before coding.
- [ ] Add site and study (from the `data/<study>/<site>/` path) and the submission date.
- [ ] Build `beh_long.csv` in `META_RECREATE`; derive the old masters from it.
- [ ] Add a schema test (column names, dtypes, no duplicate keys).

## Acceptance criteria
- `beh_long.csv` has a unique key of `(task, subject_id, session, condition, metric)`.
- The old master files are unchanged except for the new columns from #005.
