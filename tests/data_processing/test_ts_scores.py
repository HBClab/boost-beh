"""Task-switching scores, worked out by hand on a small made-up session."""
import sys
from pathlib import Path

import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_processing.meta import META_RECREATE  # noqa: E402

COLUMNS = ["block", "block_cond", "block_c", "con_img", "correct", "response_time"]

SINGLE = [
    # A: correct 500, 600, 700 -> 600 ms; 3 of 4 right -> 75 %
    ["test", "A", 1, "circle", 1, 500],
    ["test", "A", 1, "circle", 1, 600],
    ["test", "A", 1, "circle", 0, 1400],
    ["test", "A", 1, "circle", 1, 700],
    # B: correct 600, 800 -> 700 ms; 2 of 2 right -> 100 %
    ["test", "B", 1, "triangle", 1, 600],
    ["test", "B", 1, "triangle", 1, 800],
]
MIXED = [
    ["test", "C", 1, "circle", 1, 1500],    # first of the block: neither
    ["test", "C", 1, "circle", 1, 800],     # repeat
    ["test", "C", 1, "triangle", 0, 1501],  # switch, wrong
    ["test", "C", 1, "triangle", 1, 900],   # repeat, right after the error
    ["test", "C", 1, "circle", 1, 1200],    # switch
    ["test", "C", 1, "circle", 1, 1000],    # repeat
    ["test", "C", 2, "circle", 1, 5000],    # first of the block: neither
    ["test", "C", 2, "triangle", 1, 1000],  # switch
    ["test", "C", 2, "triangle", 0, 1501],  # repeat, wrong
]
# single_RT   = (600 + 700) / 2 = 650          single_ACC = (75 + 100) / 2 = 87.5
# repeat_RT   = (800 + 900 + 1000) / 3 = 900   repeat_ACC = 3 of 4 = 75
# switch_RT   = (1200 + 1000) / 2 = 1100       switch_ACC = 2 of 3 = 66.7
# switch_cost = 1100 - 900 = 200               mixing_cost = 900 - 650 = 250
EXPECTED = {
    "switch_cost": 200, "mixing_cost": 250,
    "repeat_RT": 900, "switch_RT": 1100, "single_RT": 650,
    "repeat_ACC": 75, "switch_ACC": 200 / 3, "single_ACC": 87.5,
}


def _save(root, rows, task="NTS", site="obs/UI", subject=101):
    out = root / "data" / site / str(subject) / task / "data"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=COLUMNS).assign(subject_id=subject, session_number=1)
    df.to_csv(out / f"{subject}_ses-1_cat-1.csv", index=False)


def _master(root):
    META_RECREATE(data_root=root / "data", meta_root=root / "meta").recreate("ts")
    # the default reader can change the last digit of a float
    return pd.read_csv(root / "meta" / "ts_master.csv", float_precision="round_trip")


@pytest.mark.parametrize("task", ["ATS", "NTS"])
def test_scores_match_the_hand_worked_session(tmp_path, task):
    _save(tmp_path, SINGLE + MIXED, task)
    df = _master(tmp_path)
    assert list(df.columns) == ["task", "subject_id", "session"] + list(EXPECTED)
    assert df.loc[0, list(EXPECTED)].to_dict() == pytest.approx(EXPECTED)


def test_practice_does_not_change_scores_or_labels(tmp_path):
    practice = [
        ["prac", "C", 1, "triangle", 1, 9000],
        ["prac", "C", 1, "triangle", 1, 9000],
        ["7", "C", 1, "circle", 1, 9000],      # extra practice in ATS version B
    ]
    _save(tmp_path, SINGLE + practice + MIXED, "ATS")
    assert _master(tmp_path).loc[0, list(EXPECTED)].to_dict() == pytest.approx(EXPECTED)


def test_costs_equal_the_difference_of_their_inputs(tmp_path):
    for subject, shift in ((101, 0.0), (102, 33.3), (103, 71.7)):
        rows = [row[:5] + [row[5] + shift * (i % 4)] for i, row in enumerate(SINGLE + MIXED)]
        _save(tmp_path, rows, subject=subject)
    df = _master(tmp_path)
    assert len(df) == 3
    assert (df["switch_RT"] - df["repeat_RT"] == df["switch_cost"]).all()
    assert (df["repeat_RT"] - df["single_RT"] == df["mixing_cost"]).all()


def test_no_correct_switch_trial_leaves_the_cost_empty(tmp_path):
    mixed = [row[:4] + [0, row[5]] if i in (2, 4, 7) else row for i, row in enumerate(MIXED)]
    _save(tmp_path, SINGLE + mixed)
    row = _master(tmp_path).loc[0]
    assert row["switch_ACC"] == 0
    assert row[["switch_RT", "switch_cost"]].isna().all()
    assert row["mixing_cost"] == 250


def test_a_session_that_stopped_before_the_mixed_blocks_has_no_costs(tmp_path):
    _save(tmp_path, SINGLE)
    row = _master(tmp_path).loc[0]
    assert row["single_RT"] == 650
    empty = [c for c in EXPECTED if not c.startswith("single")]
    assert row[empty].isna().all()


def test_file_without_a_label_is_reported_without_its_id(tmp_path, capsys):
    _save(tmp_path, SINGLE + MIXED)
    for path in (tmp_path / "data").glob("**/*.csv"):
        pd.read_csv(path).drop(columns="block").to_csv(path, index=False)
    assert _master(tmp_path).empty
    message = capsys.readouterr().out
    assert "one NTS file is not scored: no 'block' column" in message
    assert "101" not in message and ".csv" not in message


def test_every_site_is_included(tmp_path):
    for site, subject in (("obs/UI", 101), ("int/UI", 102), ("int/NE", 103)):
        _save(tmp_path, SINGLE + MIXED, site=site, subject=subject)
    assert set(_master(tmp_path)["subject_id"]) == {101, 102, 103}


def test_nightly_run_rebuilds_every_master():
    from main_handler import Handler

    rebuilt = []

    class Recorder:
        def recreate(self, domain):
            rebuilt.append(domain)

    handler = Handler.__new__(Handler)   # skips __init__, which contacts JATOS
    handler._meta_recreator, handler._skipped_subjects = Recorder(), []
    handler._run_meta_if_needed(force=True)
    assert sorted(rebuilt) == ["cc", "mem", "ps", "ts", "wl"]
