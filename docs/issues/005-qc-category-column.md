---
title: Carry the QC category into every master
labels: [data-integrity]
depends_on: ["003"]
---

## Problem
The QC result (1 = pass, 2 = flagged, 3 = unusable) lives only in the
per-subject filename (`<subject>_ses-<n>_cat-<k>.csv`). The masters drop it,
so analysts cannot filter by QC status.

## Tasks
- [ ] In `META_RECREATE`, parse `cat-<k>` (the `FILENAME_PATTERN` regex already sits next to it) and add a `qc_category` column to every master.
- [ ] For WL, keep separate `qc_category_wl` and `qc_category_dwl`, since they are scored separately.
- [ ] Document the meaning of each category per construct in the data dictionary (#001).

## Acceptance criteria
- Every master row has a non-null `qc_category`.
- A test covers category parsing for each value.
