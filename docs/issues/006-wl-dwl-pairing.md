---
title: Report unpaired WL / DWL submissions
labels: [data-integrity, wl]
depends_on: ["003"]
---

## Problem
Delayed recall (DWL) is submitted separately from WL and merged by subject and
session in `_build_wl_master`. Three rows in `wl_master.csv` are DWL-only, and
WL rows without a DWL get NA in `delay`. Nobody is told which pairs are
missing or mismatched (e.g. different list versions).

## Tasks
- [ ] Write `meta/wl_pairing_report.csv` with `subject_id, session, has_wl, has_dwl, wl_version, dwl_version, issue`.
- [ ] Flag a version mismatch (A/B/C) between WL and DWL as an issue.
- [ ] Decide with the study team whether DWL-only rows stay in the master.

## Acceptance criteria
- Every unpaired or mismatched session is listed in the report.
- Tests cover: both present, WL only, DWL only, version mismatch.
