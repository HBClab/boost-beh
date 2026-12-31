# Data dictionary

How the scores in `meta/` are computed. Started with the score corrections; the full dictionary is issue #259.

## Which rows count

Only test trials are scored (`QC_UTILS.get_test_trials`, `code/data_processing/utils.py`).

| Master | Tasks | Test trials |
|---|---|---|
| `cc_master.csv` | AF, NF, ATS, NTS, NNB, VNB | `block == "test"` |
| `mem_master.csv` | FN, SM | `block == "test"` |
| `ps_master.csv` | PC, LC, DSST | `condition == "test"` |

- Practice, learning (FN) and instruction (DSST) rows are never scored. Neither are the extra practice trials in ATS version B, where `block` is 1 to 12.
- A session with no test trials has no row in the master. A file without the label column is left out, and the log says so by task, without the file name (the log is public).
- The QC classes use the same rows. A session with no test trials is category 3.

## cc_master.csv

One row per session and condition.

| Column | Unit | Rule |
|---|---|---|
| `condition` | | AF, NF: `con`, `inc`. NNB, VNB: `1-Back`, `2-Back`. ATS, NTS: `A` and `B` (one task per block), `C` (mixed blocks) |
| `accuracy` | % | Correct test trials out of test trials with a `correct` value of 0 or 1 |
| `mean_rt` | ms | Mean `response_time` of the test trials |

## mem_master.csv

One row per session. `condition` is `block_c`, which is 1 for every test trial.

| Column | Unit | Rule |
|---|---|---|
| `count_correct` | trials | Correct test trials (FN has 24 test trials, SM has 80) |
| `accuracy` | % | As in `cc_master.csv` |
| `mean_rt` | ms | As in `cc_master.csv` |

## ps_master.csv

| Column | Unit | Rule |
|---|---|---|
| `condition` | | `block_c`: 1 and 2 for PC and LC, 1 for DSST |
| `count_correct` | trials | Correct test trials in that block |
