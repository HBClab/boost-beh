import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from data_processing.meta import META_RECREATE  # noqa: E402


def _cc_df(subject, session):
    return pd.DataFrame(
        {
            "subject_id": [subject] * 4,
            "session_number": [session] * 4,
            "condition": ["con", "con", "inc", "inc"],
            "correct": [1, 0, 1, 1],
            "response_time": [400, 500, 600, 700],
        }
    )


def _write(root, rel, df):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def test_meta_skips_quarantine_and_invalid_rows(tmp_path, capsys):
    data, meta = tmp_path / "data", tmp_path / "meta"
    _write(data, "int/UI/8001/AF/data/8001_ses-1_cat-1.csv", _cc_df(8001, 1))
    _write(data, "int/UI/8002/AF/data/8002_ses-2_cat-1.csv", _cc_df(8002, 2.0))
    # junk already on disk from before validation existed
    _write(data, "int/NE/83664/AF/data/83664_ses-1_cat-1.csv", _cc_df(83664, 1))
    _write(data, "int/UI/8003/AF/data/8003_ses-nan_cat-1.csv", _cc_df(8003, float("nan")))
    _write(data, "int/UI/8004/AF/data/8004_ses-33_cat-1.csv", _cc_df(8004, 33))
    _write(data, "int/NE/AF/data/_ses-nan_cat-1.csv", _cc_df(float("nan"), float("nan")))
    # quarantine tree must be ignored entirely, even though it would validate
    _write(data, "_quarantine/x/8005/AF/data/8005_ses-1_cat-1.csv", _cc_df(8005, 1))

    META_RECREATE(data_root=data, meta_root=meta).recreate("cc")
    out = pd.read_csv(meta / "cc_master.csv")
    assert list(out.columns) == ["task", "subject_id", "session", "condition", "accuracy", "mean_rt"]
    assert sorted(out.subject_id.unique()) == [8001, 8002]
    assert out.session.notna().all()
    text = (meta / "cc_master.csv").read_text().splitlines()
    assert text[1].split(",")[:3] == ["AF", "8001", "1"]
    assert any(line.split(",")[:3] == ["AF", "8002", "2"] for line in text)  # int, not 2.0
    assert "skipped 4 file(s)" in capsys.readouterr().out


def test_iter_task_files_skips_quarantine(tmp_path):
    data = tmp_path / "data"
    _write(data, "int/UI/8001/AF/data/a.csv", _cc_df(8001, 1))
    _write(data, "_quarantine/r/8001/AF/data/b.csv", _cc_df(8001, 1))
    rec = META_RECREATE(data_root=data, meta_root=tmp_path / "meta")
    names = [p.name for _, p in rec._iter_task_files({"AF"})]
    assert names == ["a.csv"]
