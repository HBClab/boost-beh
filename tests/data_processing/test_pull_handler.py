import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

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


def test_proxies_requires_user(monkeypatch):
    monkeypatch.delenv("JATOS_PROXY_USER", raising=False)
    pull = Pull([1], tease="pw", token="x", taskName="AF", proxy=True)
    with pytest.raises(RuntimeError, match="JATOS_PROXY_USER"):
        pull._proxies()
    monkeypatch.setenv("JATOS_PROXY_USER", "  ")
    with pytest.raises(RuntimeError):
        pull._proxies()


def test_proxies_uses_env_user(monkeypatch):
    monkeypatch.setenv("JATOS_PROXY_USER", "someuser")
    pull = Pull([1], tease="pw", token="x", taskName="AF", proxy=True)
    proxies = pull._proxies()
    assert proxies["http"] == proxies["https"]
    assert proxies["http"].startswith("http://someuser:")
    assert proxies["http"].endswith("@proxy.divms.uiowa.edu:8888")


def test_no_proxy_never_needs_user(monkeypatch):
    monkeypatch.delenv("JATOS_PROXY_USER", raising=False)
    calls = {}

    class Resp:
        content = b""

        def raise_for_status(self):
            pass

    def fake_post(url, **kwargs):
        calls.update(kwargs)
        return Resp()

    monkeypatch.setattr("data_processing.pull_handler.requests.post", fake_post)
    pull = Pull([1], tease="", token="x", taskName="AF", proxy=False)
    assert pull.return_data([1]) == []
    assert "proxies" not in calls


def test_extract_txt_files_carries_study_result_id():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("study_result_19/comp-result_2/data.txt", '{"data":[]}')
    pull = Pull([1], tease="", token="x", taskName="AF", proxy=False)
    frames = pull._extract_txt_files(buf.getvalue(), [19])
    assert list(frames[0].columns) == ["file_content", "study_result_id"]
    assert frames[0]["study_result_id"].iloc[0] == "19"
