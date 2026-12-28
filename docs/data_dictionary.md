# Data dictionary

How the scores in `meta/` are computed. Started with the score corrections; the full dictionary is issue #259.

## Which rows count

Only test trials are scored (`QC_UTILS.get_test_trials`, `code/data_processing/utils.py`).

| Master | Tasks | Test trials |
|---|---|---|
| `cc_master.csv` | AF, NF, ATS, NTS, NNB, VNB | `block == "test"` |
| `ts_master.csv` | ATS, NTS | `block == "test"` |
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
| `mean_rt` | ms | Mean `response_time` of the correct test trials. Empty if no trial is correct |
| `n_trials` | trials | Test trials with a `correct` value of 0 or 1. A missed response has the value 0 and counts |
| `n_correct` | trials | Test trials with `correct` = 1 |

In the n-back tasks the first trial of each 1-back block and the first two of each 2-back block have no `correct` value. They are in none of the columns.

The study documents ask for correct trials for AF, NF, ATS and NTS. For NNB, VNB, FN and SM this is a **default, not confirmed by the study team**. To change it, edit `RT_CORRECT_TRIALS_ONLY` in `code/data_processing/scoring_rules.py`.

## mem_master.csv

One row per session. `condition` is `block_c`, which is 1 for every test trial.

| Column | Unit | Rule |
|---|---|---|
| `count_correct` | trials | Correct test trials (FN has 24 test trials, SM has 80) |
| `accuracy`, `mean_rt`, `n_trials`, `n_correct` | | As in `cc_master.csv`. `n_correct` equals `count_correct` |

## ps_master.csv

| Column | Unit | Rule |
|---|---|---|
| `condition` | | `block_c`: 1 and 2 for PC and LC, 1 for DSST |
| `count_correct` | trials | Correct test trials in that block |

## ts_master.csv

One row per ATS or NTS session (`QC_UTILS.get_task_switching_scores`).

| Column | Unit | Rule |
|---|---|---|
| `switch_cost` | ms | `switch_RT - repeat_RT` |
| `mixing_cost` | ms | `repeat_RT - single_RT` |
| `repeat_RT`, `switch_RT` | ms | Mean RT of correct repeat or switch trials in the mixed blocks (`block_cond` C) |
| `single_RT` | ms | Mean RT of correct trials in the single-task blocks: the average of the means of A and B |
| `repeat_ACC`, `switch_ACC` | % | Correct answers out of all repeat or switch trials |
| `single_ACC` | % | The average of the accuracy in A and B |

- A trial is a repeat if its cue (`con_img`) is the same as on the trial just before it, and a switch if it is not. The trial before counts even if its answer was wrong.
- The first trial of each of the four mixed blocks is neither.
- A score is empty if no trial can give a value.
- `cc_master.csv` has one mean for all mixed trials (condition C), with the first trial of each block included.

## wl_master.csv and wl_master_wide.csv

One row per session, from the WL file and the DWL file. Both masters are the same.

| Column | Unit | Rule |
|---|---|---|
| `block_1` to `block_5` | words, 0 to 15 | Study-list words recalled in each learning block |
| `distraction` | words, 0 to 15 | Distractor-list words recalled |
| `immediate`, `delay` | words, 0 to 15 | Study-list words recalled after the distractor, and in the DWL task |
| `<block>_repeats` | words | List words entered again in the same block, for each of the eight columns above |

- A word is right if its similarity to a list word is above 80 (`WL_MATCH_THRESHOLD`). The lists are in `code/data_processing/word_lists.py`.
- Words from the other list, or from no list, score nothing and are not repeats.
- A word counts once per block. **Default, not confirmed by the study team**: `WL_REPEATS_ADD_POINTS` in `scoring_rules.py`. Score plus repeats gives the count with every repeat.
- A word needs Enter. Letters typed when time runs out do not count. **Default, not confirmed**: `WL_UNSUBMITTED_WORDS_COUNT` in `scoring_rules.py`.
- A block is empty, not 0, if its file is missing or the session stopped before the block.
- If a session has two files, the one that reached more blocks is used.
