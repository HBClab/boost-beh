"""Tests for META_RECREATE aggregates across every domain."""
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_processing.meta import META_RECREATE  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

LIST_A1 = ["book", "flower", "train", "rug", "meadow"]
LIST_A2 = ["bowl", "dawn", "judge", "grant", "insect"]


def _write(df, root, subject, session, task):
    out = root / "obs" / "UI" / str(subject) / task / "data"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{subject}_ses-{session}_cat-1.csv", index=False)


def _recreate(tmp_path, domain):
    META_RECREATE(data_root=tmp_path / "data", meta_root=tmp_path / "meta").recreate(domain)
    return tmp_path / "meta"


def _type_words(words, condition, block_c, subject=401, session=1):
    rows, t = [], 0.0
    for word in words:
        buf = ""
        for ch in word:
            buf += ch
            t += 0.2
            rows.append([condition, block_c, ch, buf, t])
        t += 0.2
        rows.append([condition, block_c, "enter", buf + "enter", t])
    df = pd.DataFrame(
        rows, columns=["condition", "block_c", "response", "multichar_response", "block_dur"]
    )
    df["subject_id"], df["session_number"], df["task_vers"] = subject, session, "A"
    return df


def _wl_session(words, subject=401, session=1):
    header = pd.DataFrame([{"response": "space", "multichar_response": ""}])
    parts = [header]
    for trial in range(1, 6):
        parts.append(_type_words(LIST_A1, "learn", trial, subject, session))
    parts.append(_type_words(LIST_A2, "distr", 6, subject, session))
    parts.append(_type_words(words, "immed", 7, subject, session))
    df = pd.concat(parts, ignore_index=True)
    df["subject_id"], df["session_number"], df["task_vers"] = subject, session, "A"
    return df


def _dwl_session(words, subject=401, session=1):
    rows = [
        {"condition": "delay", "response": "enter", "multichar_response": w + "enter"}
        for w in words
    ]
    df = pd.DataFrame(rows)
    df["subject_id"], df["session_number"], df["task_vers"] = subject, session, "A"
    return df


def _ts_df():
    conds = ["A", "A", "B", "B", "C", "C", "A", "A", "B", "B"]
    rows = []
    for i, cond in enumerate(conds):
        rows.append(
            {
                "subject_id": 301,
                "session_number": 1,
                "block": "test",
                "block_cond": cond,
                "block_c": 1,
                "con_img": cond,
                "correct": 1,
                "response_time": 500 + i * 10,
            }
        )
    return pd.DataFrame(rows)


def test_meta_cc_master(tmp_path):
    _write(pd.read_csv(FIXTURES / "cc_af.csv"), tmp_path / "data", 201, 1, "AF")
    df = pd.read_csv(_recreate(tmp_path, "cc") / "cc_master.csv")
    assert list(df.columns) == [
        "task", "subject_id", "session", "condition", "accuracy", "mean_rt",
        "n_trials", "n_correct",
    ]
    assert len(df) == 2
    assert set(df["condition"]) == {"AF", "NF"}


def test_meta_mem_master(tmp_path):
    _write(pd.read_csv(FIXTURES / "mem_fn.csv"), tmp_path / "data", 231, 1, "FN")
    df = pd.read_csv(_recreate(tmp_path, "mem") / "mem_master.csv")
    assert list(df.columns) == [
        "task", "subject_id", "session", "condition",
        "count_correct", "mean_rt", "accuracy", "n_trials", "n_correct",
    ]
    assert len(df) == 2
    assert set(df["condition"]) == {0, 1}


def test_meta_ps_master(tmp_path):
    _write(pd.read_csv(FIXTURES / "ps_lc.csv"), tmp_path / "data", 211, 1, "LC")
    df = pd.read_csv(_recreate(tmp_path, "ps") / "ps_master.csv")
    assert list(df.columns) == [
        "task", "subject_id", "session", "condition", "count_correct",
    ]
    assert len(df) == 2
    assert set(df["condition"]) == {0, 1}


def test_meta_ts_master(tmp_path):
    _write(_ts_df(), tmp_path / "data", 301, 1, "ATS")
    df = pd.read_csv(_recreate(tmp_path, "ts") / "ts_master.csv")
    assert list(df.columns) == [
        "task", "subject_id", "session", "switch_cost", "mixing_cost",
        "repeat_RT", "switch_RT", "single_RT", "repeat_ACC", "switch_ACC", "single_ACC",
    ]
    assert len(df) == 1
    assert df.loc[0, "task"] == "ATS"


def test_meta_wl_master(tmp_path):
    _write(_wl_session(LIST_A1), tmp_path / "data", 401, 1, "WL")
    _write(_dwl_session(LIST_A1), tmp_path / "data", 401, 1, "DWL")
    df = pd.read_csv(_recreate(tmp_path, "wl") / "wl_master.csv")
    assert list(df.columns) == [
        "task", "subject_id", "session", "block_1", "block_2", "block_3",
        "block_4", "block_5", "distraction", "immediate", "delay",
        "block_1_repeats", "block_2_repeats", "block_3_repeats",
        "block_4_repeats", "block_5_repeats", "distraction_repeats",
        "immediate_repeats", "delay_repeats",
    ]
    assert len(df) == 1
    assert df.loc[0, "immediate"] == len(LIST_A1)
    assert df.loc[0, "delay"] == len(LIST_A1)
