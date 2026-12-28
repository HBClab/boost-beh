"""Score values in the masters, worked out by hand on made-up sessions.

Subject IDs are invented three-digit numbers, outside every study range.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_processing.cc_qc import CCqC  # noqa: E402
from data_processing.mem_qc import MEM_QC  # noqa: E402
from data_processing.meta import META_RECREATE  # noqa: E402
from data_processing.ps_qc import PS_QC  # noqa: E402


def _rows(n_correct, n_wrong, rt=500, **columns):
    """``n_correct`` right answers, then ``n_wrong`` wrong ones."""
    return [
        {**columns, "correct": correct, "response_time": rt}
        for correct in [1] * n_correct + [0] * n_wrong
    ]


def _session(*parts, subject=101, session=1):
    df = pd.DataFrame([row for part in parts for row in part])
    df["subject_id"], df["session_number"] = subject, session
    return df


def _save(df, root, task, subject=101, session=1, site="obs/UI"):
    out = root / "data" / site / str(subject) / task / "data"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{subject}_ses-{session}_cat-1.csv", index=False)


def _master(root, domain):
    META_RECREATE(data_root=root / "data", meta_root=root / "meta").recreate(domain)
    return pd.read_csv(root / "meta" / f"{domain}_master.csv")


# ------------------------------------------------- test trials only (#282)
def _af_test():
    # con: 3 of 4 right = 75 %; inc: 1 of 4 right = 25 %
    return (
        _rows(3, 1, block="test", condition="con")
        + _rows(1, 3, block="test", condition="inc")
    )


def _fn_test():
    # 3 of 4 right = 75 %
    return _rows(3, 1, block="test", block_c=1)


def test_cc_practice_does_not_change_scores(tmp_path):
    practice = (
        _rows(0, 6, rt=9000, block="prac", condition="con")
        + _rows(6, 0, rt=9000, block="prac", condition="inc")
    )
    _save(_session(practice, _af_test()), tmp_path / "with", "AF")
    _save(_session(_af_test()), tmp_path / "without", "AF")
    df = _master(tmp_path / "with", "cc")
    assert df.set_index("condition")["accuracy"].to_dict() == {"con": 75.0, "inc": 25.0}
    pd.testing.assert_frame_equal(df, _master(tmp_path / "without", "cc"))


def test_ats_version_b_extra_practice_does_not_change_scores(tmp_path):
    """Version B files hold extra practice for the mixed block, labeled with
    ``block`` 1 to 12 instead of ``prac``."""
    test = (
        _rows(4, 0, block="test", block_cond="A")
        + _rows(2, 2, block="test", block_cond="B")
        + _rows(1, 3, block="test", block_cond="C")
    )
    extra = [
        row for block in range(1, 13)
        for row in _rows(1, 0, rt=9000, block=str(block), block_cond="C", row_sel="prac")
    ]
    _save(_session(extra, test), tmp_path, "ATS")
    df = _master(tmp_path, "cc").set_index("condition")
    assert df["accuracy"].to_dict() == {"A": 100.0, "B": 50.0, "C": 25.0}
    assert df["mean_rt"].to_dict() == {"A": 500.0, "B": 500.0, "C": 500.0}


def test_fn_learning_and_repeated_practice_do_not_change_scores(tmp_path):
    other = (
        _rows(8, 0, rt=9000, block="learn", block_c=1)
        + _rows(5, 0, rt=9000, block="prac", block_c=1)
        + _rows(0, 5, rt=9000, block="prac", block_c=2)
        + _rows(2, 2, rt=9000, block="prac_test", block_c=3)
    )
    _save(_session(other, _fn_test()), tmp_path, "FN")
    df = _master(tmp_path, "mem")
    assert len(df) == 1
    assert df.loc[0, "condition"] == 1
    assert df.loc[0, "count_correct"] == 3
    assert df.loc[0, "accuracy"] == 75.0
    assert df.loc[0, "mean_rt"] == 500.0


def test_sm_has_one_row_per_session(tmp_path):
    for session, n_correct in ((1, 4), (2, 1)):
        practice = (
            _rows(0, 8, block="prac", block_c=1)
            + _rows(8, 0, block="prac", block_c=2)
        )
        test = _rows(n_correct, 5 - n_correct, block="test", block_c=1)
        _save(_session(practice, test, session=session), tmp_path, "SM", session=session)
    df = _master(tmp_path, "mem").set_index("session")
    assert list(df.index) == [1, 2]
    assert df["count_correct"].to_dict() == {1: 4, 2: 1}
    assert df["accuracy"].to_dict() == {1: 80.0, 2: 20.0}


@pytest.mark.parametrize("task", ["LC", "PC"])
def test_ps_practice_does_not_change_counts(tmp_path, task):
    df = _session(
        _rows(6, 0, condition="prac", block_c=1),
        _rows(7, 2, condition="test", block_c=1),
        _rows(5, 1, condition="test", block_c=2),
    )
    _save(df, tmp_path, task)
    df = _master(tmp_path, "ps")
    assert df.set_index("condition")["count_correct"].to_dict() == {1: 7, 2: 5}


def test_dsst_has_only_the_test_block(tmp_path):
    df = _session(
        _rows(0, 1, condition=None, block_c=0),   # the row saved before practice
        _rows(9, 0, condition="prac", block_c=1),
        _rows(9, 0, condition="prac", block_c=2),
        _rows(12, 3, condition="test", block_c=1),
    )
    _save(df, tmp_path, "DSST")
    df = _master(tmp_path, "ps")
    assert df[["condition", "count_correct"]].values.tolist() == [[1, 12]]


def test_session_without_test_rows_is_left_out(tmp_path):
    _save(_session(_rows(4, 0, block="prac", condition="con")), tmp_path, "AF")
    _save(_session(_af_test(), subject=102), tmp_path, "AF", subject=102)
    assert set(_master(tmp_path, "cc")["subject_id"]) == {102}


@pytest.mark.parametrize("domain, task, label", [
    ("cc", "AF", "block"), ("mem", "FN", "block"), ("ps", "LC", "condition"),
])
def test_file_without_a_label_is_reported_without_its_id(tmp_path, capsys, domain, task, label):
    """Nothing says which rows are practice, so the file cannot be scored. The
    nightly log is public, so the message must not name the file or the person."""
    df = _session(_rows(3, 1, condition="con", block="test", block_c=1))
    _save(df.drop(columns=label), tmp_path, task)
    assert _master(tmp_path, domain).empty
    message = capsys.readouterr().out
    assert task in message and f"no '{label}' column" in message
    assert "101" not in message and ".csv" not in message


def _qc(domain, df):
    if domain == "cc":
        qc = CCqC("AF", 1800, "response_time", "correct", 1, 0, "condition")
        return qc.cc_qc(df, threshold=60)
    if domain == "mem":
        return MEM_QC("response_time", "correct", 1, 0, "block_c", 4000).fn_sm_qc(df, threshold=60)
    return PS_QC("response_time", "correct", 1, 0, "block_c", 30000).ps_qc(df, threshold=60)


@pytest.mark.parametrize("domain, label, condition, practice", [
    ("cc", "block", "condition", "prac"),
    ("mem", "block", "block_c", "learn"),
    ("ps", "condition", "block_c", "prac"),
])
class TestQcUsesTestTrials:
    def test_practice_does_not_change_the_result(self, domain, label, condition, practice):
        df = _session(
            _rows(0, 20, **{label: practice, condition: 1}),
            _rows(9, 1, **{label: "test", condition: 1}),
        )
        category, accuracy = _qc(domain, df)
        assert category == 1
        assert accuracy == {1: 90.0}

    def test_no_test_rows_is_category_3(self, domain, label, condition, practice):
        df = _session(_rows(9, 1, **{label: practice, condition: 1}))
        assert _qc(domain, df) == (3, {})


# ------------------------------- reaction time of correct test trials (#283)
def _trial(correct, rt, **columns):
    return {"block": "test", **columns, "correct": correct, "response_time": rt}


def test_flanker_rt_leaves_out_errors_and_missed_responses(tmp_path):
    df = _session([
        _trial(1, 9000, block="prac", condition="con"),
        _trial(1, 400, condition="con"),
        _trial(1, 600, condition="con"),
        _trial(0, 3000, condition="con"),    # wrong key
        _trial(0, 1800, condition="con"),    # no key: scored 0, RT is the time limit
        _trial(1, 700, condition="inc"),
    ])
    _save(df, tmp_path, "AF")
    df = _master(tmp_path, "cc").set_index("condition")
    # con: (400 + 600) / 2 = 500 ms, 2 of 4 right
    columns = ["mean_rt", "n_trials", "n_correct", "accuracy"]
    assert df.loc["con", columns].tolist() == [500, 4, 2, 50]
    assert df.loc["inc", columns].tolist() == [700, 1, 1, 100]


@pytest.mark.parametrize("task", ["NNB", "VNB"])
def test_nback_leaves_out_block_start_rows(tmp_path, task):
    """The first trial of a 1-back block and the first two of a 2-back block
    have nothing to compare with, so ``correct`` is empty."""
    df = _session([
        _trial(None, 40000, condition="1-Back", block_c=1),
        _trial(1, 700, condition="1-Back", block_c=1),
        _trial(1, 900, condition="1-Back", block_c=1),
        _trial(0, 2001, condition="1-Back", block_c=1),
        _trial(None, 30000, condition="2-Back", block_c=1),
        _trial(None, 20000, condition="2-Back", block_c=1),
        _trial(1, 1000, condition="2-Back", block_c=1),
        _trial(0, 1500, condition="2-Back", block_c=1),
    ])
    _save(df, tmp_path, task)
    df = _master(tmp_path, "cc").set_index("condition")
    assert df.loc["1-Back", ["mean_rt", "n_trials", "n_correct"]].tolist() == [800, 3, 2]
    assert df.loc["2-Back", ["mean_rt", "n_trials", "n_correct"]].tolist() == [1000, 2, 1]
    assert df.loc["2-Back", "accuracy"] == 50


@pytest.mark.parametrize("task", ["FN", "SM"])
def test_mem_rt_uses_correct_test_trials(tmp_path, task):
    df = _session([
        _trial(1, 9000, block="prac", block_c=1),
        _trial(1, 1200, block_c=1),
        _trial(1, 1400, block_c=1),
        _trial(1, 1600, block_c=1),
        _trial(0, 4001, block_c=1),
    ])
    _save(df, tmp_path, task)
    row = _master(tmp_path, "mem").loc[0]
    # (1200 + 1400 + 1600) / 3 = 1400 ms, 3 of 4 right
    assert row[["mean_rt", "n_trials", "n_correct", "count_correct", "accuracy"]].tolist() == [
        1400, 4, 3, 3, 75,
    ]


def test_rt_is_empty_when_no_trial_is_correct(tmp_path):
    _save(_session([_trial(0, 500, condition="con"), _trial(0, 600, condition="con")]),
          tmp_path, "NF")
    row = _master(tmp_path, "cc").loc[0]
    assert pd.isna(row["mean_rt"])
    assert row[["n_trials", "n_correct", "accuracy"]].tolist() == [2, 0, 0]


def test_tasks_outside_the_correct_only_list_use_all_scored_trials(tmp_path, monkeypatch):
    """The list is the one place to change if the study team wants all trials."""
    monkeypatch.setattr("data_processing.scoring_rules.RT_CORRECT_TRIALS_ONLY", frozenset({"AF"}))
    df = _session([
        _trial(None, 40000, condition="1-Back"),
        _trial(1, 700, condition="1-Back"),
        _trial(0, 1100, condition="1-Back"),
    ])
    _save(df, tmp_path, "NNB")
    row = _master(tmp_path, "cc").loc[0]
    assert row[["mean_rt", "n_trials", "n_correct"]].tolist() == [900, 2, 1]
