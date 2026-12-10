import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from data_processing.validation import (
    extract_raw_ids,
    safe_path_component,
    validate_subject_session,
)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("BOOST_MAX_SESSION", raising=False)


@pytest.mark.parametrize(
    "raw, study, folder",
    [
        (7000, "OBS", ("obs", "UI")),
        (7699, "OBS", ("obs", "UI")),
        (7700, "OO", ("obs", "UI")),
        (7999, "OO", ("obs", "UI")),
        (8000, "INT_UI", ("int", "UI")),
        (8999, "INT_UI", ("int", "UI")),
        (9000, "INT_NE", ("int", "NE")),
        (9998, "INT_NE", ("int", "NE")),
        (" 8001 ", "INT_UI", ("int", "UI")),
        ("8001.0", "INT_UI", ("int", "UI")),
        (8001.0, "INT_UI", ("int", "UI")),
        (np.int64(8001), "INT_UI", ("int", "UI")),
    ],
)
def test_valid_subjects(raw, study, folder):
    res = validate_subject_session(raw, 1)
    assert res.ok and res.reason is None
    assert res.subject == str(int(float(str(raw).strip())))
    assert res.study == study
    assert res.site_folder == folder
    assert res.session == 1


@pytest.mark.parametrize(
    "raw, reason",
    [
        (6999, "out_of_band_id"),
        (10000, "out_of_band_id"),
        ("0", "out_of_band_id"),
        ("00", "out_of_band_id"),
        ("83664", "out_of_band_id"),
        (9999, "test_id"),
        ("9999.0", "test_id"),
        ("abc", "non_numeric_id"),
        ("8001.5", "non_numeric_id"),
        ("-8001", "non_numeric_id"),
        ("", "empty_id"),
        ("  ", "empty_id"),
        ("nan", "empty_id"),
        (None, "empty_id"),
        (float("nan"), "empty_id"),
    ],
)
def test_invalid_subjects(raw, reason):
    res = validate_subject_session(raw, 1)
    assert not res.ok
    assert res.reason == reason
    assert res.subject is None and res.site_folder is None


@pytest.mark.parametrize(
    "raw, expected",
    [(1, 1), (2.0, 2), ("3", 3), ("2.0", 2), (12, 12), (np.int64(2), 2), (np.float64(3.0), 3)],
)
def test_valid_sessions(raw, expected):
    res = validate_subject_session(8001, raw)
    assert res.ok and res.session == expected


@pytest.mark.parametrize(
    "raw, reason",
    [
        (13, "invalid_session"),
        (0, "invalid_session"),
        (-1, "invalid_session"),
        (1.5, "invalid_session"),
        ("1 2", "invalid_session"),
        ("abc", "invalid_session"),
        (True, "invalid_session"),
        (float("nan"), "blank_session"),
        (None, "blank_session"),
        ("", "blank_session"),
        ("nan", "blank_session"),
    ],
)
def test_invalid_sessions(raw, reason):
    res = validate_subject_session(8001, raw)
    assert not res.ok
    assert res.reason == reason
    assert res.session is None
    assert res.subject == "8001"  # subject still reported


def test_subject_reason_takes_precedence():
    assert validate_subject_session("", None).reason == "empty_id"


def test_max_session_env_and_param(monkeypatch):
    assert not validate_subject_session(8001, 13).ok
    monkeypatch.setenv("BOOST_MAX_SESSION", "20")
    assert validate_subject_session(8001, 13).ok
    assert not validate_subject_session(8001, 21).ok
    assert not validate_subject_session(8001, 5, max_session=3).ok
    monkeypatch.setenv("BOOST_MAX_SESSION", "junk")
    assert not validate_subject_session(8001, 13).ok


def test_inconsistent_sessions():
    res = validate_subject_session(8001, (1, 2))
    assert res.reason == "inconsistent_session"
    assert validate_subject_session(8001, (1, 1.0)).ok


def test_extract_raw_ids_basic():
    df = pd.DataFrame({"subject_id": [None, "", 8001, 8001], "session_number": [np.nan, 2, 2, 2]})
    assert extract_raw_ids(df) == (8001, 2)


def test_extract_raw_ids_session_fallback_and_missing():
    df = pd.DataFrame({"subject_id": [8001], "session": [3]})
    assert extract_raw_ids(df) == (8001, 3)
    assert extract_raw_ids(pd.DataFrame({"x": [1]})) == (None, None)
    df = pd.DataFrame({"subject_id": [8001], "session_number": [np.nan]})
    assert extract_raw_ids(df) == (8001, None)


def test_extract_raw_ids_inconsistent():
    df = pd.DataFrame({"subject_id": [8001] * 3, "session_number": [1, 2, 1]})
    subj, sess = extract_raw_ids(df)
    assert validate_subject_session(subj, sess).reason == "inconsistent_session"


def test_safe_path_component():
    assert safe_path_component(None) == "EMPTY"
    assert safe_path_component("") == "EMPTY"
    assert safe_path_component(float("nan")) == "EMPTY"
    assert safe_path_component("1 2/../x") == "1_2_.._x"
    assert safe_path_component("..") == "__"
    assert safe_path_component("a" * 100) == "a" * 40
    assert safe_path_component("8001") == "8001"
