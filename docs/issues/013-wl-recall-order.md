---
title: WL recall-order output
labels: [analysis, wl]
depends_on: ["003"]
spec: docs/feat/001-wl-recall-order.md
---

## Why
From the study team: they want the words recalled, in the order recalled, for
each trial. That lets them study how memories were encoded and organized
(serial position, clustering) and learn from errors (intrusions, repeats).
In EXTEND this was a REDCap field.

## Tasks
- [ ] In `WL_UTILS.main` / `DWL_UTILS.main` (`code/data_processing/utils.py`), add an `output_position` per block **before** concatenation. The current `trial_index` is assigned after concatenating `[distraction, immediate, learn]`, so it is not chronological across blocks.
- [ ] Keep every response in the per-block list, including intrusions (below `WL_MATCH_THRESHOLD`), repeats and empty entries, each flagged.
- [ ] Write `meta/wl_recall_long.csv`: `subject_id, session, block, output_position, typed_word, best_match, ratio, correct, repeat, intrusion, backspace, time_diff`.
- [ ] Write `meta/wl_recall_order.csv` with the same columns as `wl_master.csv`; each trial cell is a `|`-separated list in recall order.
- [ ] Fill in the technical specification section of `docs/feat/001-wl-recall-order.md`.

## Open question for the study team
In the wide file, should each word be what the participant **typed** or the
**list word it matched**? Draft default: matched word, with intrusions written
as the typed text followed by `*` and repeats followed by `^`.

## Acceptance criteria
- Recall order in the output matches keystroke order in a fixture.
- Tests cover an intrusion, a repeat, an empty entry, and a DWL-only session.
