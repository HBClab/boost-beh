import io
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from data_processing import pull_handler
from data_processing.pull_handler import Pull, _STUDY_RESULT_DIR


def test_study_result_dir_regex():
    m9 = _STUDY_RESULT_DIR.search("study_result_9/comp-result_1/data.txt")
    assert m9 and m9.group(1) == "9"
    m19 = _STUDY_RESULT_DIR.search("study_result_19/comp-result_2/data.txt")
    assert m19 and m19.group(1) == "19"


def test_extract_txt_files_exact_result_id():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("study_result_9/comp-result_1/data.txt", '{"data":[]}')
        zf.writestr("study_result_19/comp-result_2/data.txt", '{"data":[]}')
        zf.writestr("study_result_90/comp-result_3/data.txt", '{"data":[]}')
    pull = Pull([1], tease="", token="x", taskName="AF", proxy=False)
    frames = pull._extract_txt_files(buf.getvalue(), [9])
    assert len(frames) == 1
    assert isinstance(frames[0], pd.DataFrame)


NOW_MS = datetime.now().timestamp() * 1000
OLD_MS = NOW_MS - 30 * 24 * 3600 * 1000


def _result(result_id, state, when=NOW_MS, component_state="FINISHED", size=1):
    finished = state == "FINISHED"
    return {
        "id": result_id,
        "studyState": state,
        "startDate": when,
        "lastSeenDate": when,
        "endDate": when if finished else None,
        "componentResults": [
            {"componentState": component_state, "data": {"size": size}}
        ],
    }


def _load(monkeypatch, capsys, studies, ids=(16, 34)):
    """Run Pull.load on fake metadata; return (pulled result ids, log text)."""
    response = Mock(json=lambda: {"data": studies})
    monkeypatch.setattr(pull_handler.requests, "post", lambda *a, **k: response)
    pulled = []
    pull = Pull(list(ids), tease="", token="x", taskName="VNB", proxy=False)
    monkeypatch.setattr(pull, "return_data", lambda r: pulled.extend(r) or [])
    pull.load(days_ago=7)
    return pulled, capsys.readouterr().out


def _study(study_id, title, results):
    return {"studyId": study_id, "studyTitle": title, "studyResults": results}


def test_load_logs_states_and_warns_on_unfinished(monkeypatch, capsys):
    studies = [
        _study(16, "IA_VNB", [_result(1, "FINISHED", size=90000)]),
        _study(34, "IC_VNB", [
            _result(2, "FINISHED", size=90000),
            _result(3, "FAIL", size=90000),
            _result(4, "FAIL"),
            _result(5, "DATA_RETRIEVED", component_state="DATA_RETRIEVED"),
            _result(6, "FAIL", when=OLD_MS, size=90000),
        ]),
    ]
    pulled, log = _load(monkeypatch, capsys, studies)
    assert pulled == [1, 2]
    assert "IA_VNB (study 16): FINISHED=1" in log
    assert "IC_VNB (study 34): DATA_RETRIEVED=1, FAIL=2, FINISHED=1" in log
    assert "WARNING IC_VNB (study 34): 3 of 4 results are not FINISHED" in log
    assert "1 of them have a finished component with data" in log
    assert "WARNING IA_VNB" not in log


def test_load_does_not_warn_when_all_finished(monkeypatch, capsys):
    studies = [_study(16, "IA_VNB", [_result(1, "FINISHED"), _result(2, "FINISHED")])]
    pulled, log = _load(monkeypatch, capsys, studies, ids=[16])
    assert pulled == [1, 2]
    assert "IA_VNB (study 16): FINISHED=2" in log
    assert "WARNING" not in log


def test_load_with_no_results(monkeypatch, capsys):
    pulled, log = _load(monkeypatch, capsys, [_study(16, "IA_VNB", [])])
    assert pulled == []
    assert "IA_VNB (study 16): no results in window" in log
    assert "study 34 (task=VNB): not returned by JATOS" in log
    assert "WARNING" not in log
