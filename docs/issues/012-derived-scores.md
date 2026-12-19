---
title: Add derived scores per task
labels: [analysis]
depends_on: ["008"]
---

## Why
The masters hold raw condition summaries. Analyses use standard derived scores.

## Candidate scores (confirm the list with the PI first)
- Flanker (AF/NF): incongruent − congruent RT cost; accuracy cost.
- Task switching (ATS/NTS): switch − repeat RT cost; mixing cost.
- N-back (NNB/VNB): hit rate, false-alarm rate, d′.
- PS (PC/LC/DSST): mean RT and items per minute, not only counts.
- MEM (FN/SM): hit rate, false-alarm rate, d′ where old/new conditions exist.
- WL: total learning (sum of blocks 1–5), learning slope, delayed retention (`delay / block_5`), proactive interference (`distraction` vs `block_1`).

## Tasks
- [ ] Write the formulas into the data dictionary first and get sign-off.
- [ ] Implement them in `code/data_processing/derived.py`, appended to `beh_long.csv` as new `metric` values.
- [ ] Unit-test each formula on hand-computed fixtures.

## Acceptance criteria
- Every derived metric has a documented formula and a test.
