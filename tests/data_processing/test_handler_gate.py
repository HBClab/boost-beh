import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from data_processing.utils import CONVERT_TO_CSV  # noqa: E402
from main_handler import Handler  # noqa: E402


def _df(subject, session, rid=None):
    df = pd.DataFrame({"subject_id": [subject] * 2, "session_number": [session] * 2, "x": [1, 2]})
    if rid is not None:
        df.attrs["jatos_study_result_id"] = rid
    return df


def _handler(monkeypatch):
    h = Handler.__new__(Handler)
    h._meta_rebuild_pending = False
    h._skipped_subjects = []
    seen = {}

    def fake_choose(csv_dfs, task):
        seen["dfs"] = list(csv_dfs)
        return "ok"

    monkeypatch.setattr(h, "choose_construct", fake_choose)
    monkeypatch.setattr(h, "_run_meta_if_needed", lambda force=False: None)
    monkeypatch.setattr(
        CONVERT_TO_CSV, "convert_to_csv", lambda self, txt_dfs: list(txt_dfs)
    )
    return h, seen


def test_gate_quarantines_rejects_and_passes_accepted(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    h, seen = _handler(monkeypatch)
    good = _df(8001, 1, rid="11")
    dfs = [
        good,
        _df(8001, np.nan, rid="12"),
        _df("", 1, rid="13"),
        _df(9999, 1, rid="14"),
        _df(8002, 99, rid="15"),
    ]
    out, result = h.convert_to_csv(dfs, "AF")
    assert result == "ok"
    assert out == [good] and seen["dfs"] == [good]
    q = tmp_path / "data" / "_quarantine"
    assert (q / "blank_session" / "8001" / "AF" / "8001_ses-EMPTY_r12.csv").exists()
    assert (q / "empty_id" / "EMPTY" / "AF" / "EMPTY_ses-1_r13.csv").exists()
    assert (q / "test_id" / "9999" / "AF" / "9999_ses-1_r14.csv").exists()
    assert (q / "invalid_session" / "8002" / "AF" / "8002_ses-99_r15.csv").exists()
    rep = pd.read_csv(tmp_path / "meta" / "quarantine_report.csv")
    assert len(rep) == 4
    stdout = capsys.readouterr().out
    assert "accepted 1, quarantined 4" in stdout and "blank_session=1" in stdout

    # nightly re-run: same input again must not grow the report
    h.convert_to_csv(dfs, "AF")
    assert len(pd.read_csv(tmp_path / "meta" / "quarantine_report.csv")) == 4


def test_gate_all_valid_passthrough(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    h, seen = _handler(monkeypatch)
    dfs = [_df(8001, 1), _df(7100, 2)]
    h.convert_to_csv(dfs, "AF")
    assert seen["dfs"] == dfs
    assert not (tmp_path / "data").exists() and not (tmp_path / "meta").exists()


def test_convert_sets_result_id_attr_without_new_column():
    payload = json.dumps({"data": [{"subject_id": 8001, "session": 1, "condition": "a"}]})
    txt = pd.DataFrame({"file_content": [payload], "study_result_id": ["42"]})
    plain = pd.DataFrame({"file_content": [payload]})
    out = CONVERT_TO_CSV("AF").convert_to_csv([txt, plain])
    assert out[0].attrs["jatos_study_result_id"] == "42"
    assert "jatos_study_result_id" not in out[1].attrs
    assert "study_result_id" not in out[0].columns
    assert list(out[0].columns) == list(out[1].columns)
