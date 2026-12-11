import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from data_processing.save_utils import SAVE_EVERYTHING, quarantine_df  # noqa: E402


def _df(subject=8001, session=1, result_id=None):
    df = pd.DataFrame(
        {"subject_id": [subject] * 3, "session_number": [session] * 3, "x": [1, 2, 3]}
    )
    if result_id is not None:
        df.attrs["jatos_study_result_id"] = result_id
    return df


def _report(meta):
    return pd.read_csv(meta / "quarantine_report.csv", dtype=str, keep_default_na=False)


def _all_files(root):
    return [p for p in Path(root).rglob("*") if p.is_file()]


def test_quarantine_layout_and_report(tmp_path):
    data, meta = tmp_path / "data", tmp_path / "meta"
    path = quarantine_df(
        _df(session=np.nan, result_id=77), "AF", 8001, np.nan, "blank_session",
        data_root=data, meta_root=meta, today="2026-12-09",
    )
    expected = data / "_quarantine" / "blank_session" / "8001" / "AF" / "8001_ses-EMPTY_r77.csv"
    assert Path(path) == expected and expected.exists()
    rep = _report(meta)
    assert list(rep.columns) == [
        "date_first_seen", "task", "subject_raw", "session_raw", "reason",
        "jatos_study_result_id", "quarantine_path",
    ]
    assert len(rep) == 1
    row = rep.iloc[0]
    assert (row.date_first_seen, row.task, row.subject_raw, row.session_raw) == (
        "2026-12-09", "AF", "8001", ""
    )
    assert row.reason == "blank_session" and row.jatos_study_result_id == "77"


def test_quarantine_idempotent(tmp_path):
    data, meta = tmp_path / "data", tmp_path / "meta"
    for day in ("2026-12-09", "2026-12-10"):
        quarantine_df(_df(result_id=5), "AF", 8001, 13, "invalid_session",
                      data_root=data, meta_root=meta, today=day)
    rep = _report(meta)
    assert len(rep) == 1 and rep.iloc[0].date_first_seen == "2026-12-09"
    # different task is a different row
    quarantine_df(_df(result_id=5), "NF", 8001, 13, "invalid_session",
                  data_root=data, meta_root=meta)
    assert len(_report(meta)) == 2
    assert not list(meta.glob("*.tmp"))


def test_quarantine_hash_key_and_empty_id(tmp_path):
    data, meta = tmp_path / "data", tmp_path / "meta"
    df = _df(subject="", session=1)
    p1 = quarantine_df(df, "AF", None, 1, "empty_id", data_root=data, meta_root=meta)
    p2 = quarantine_df(df.copy(), "AF", None, 1, "empty_id", data_root=data, meta_root=meta)
    assert p1 == p2
    p = Path(p1)
    assert p.parent == data / "_quarantine" / "empty_id" / "EMPTY" / "AF"
    assert p.name.startswith("EMPTY_ses-1_h") and len(p.stem.split("_")[-1]) == 13
    assert len(_report(meta)) == 1
    other = quarantine_df(_df(subject="", session=2), "AF", None, 1, "empty_id",
                          data_root=data, meta_root=meta)
    assert other != p1


def test_quarantine_unsafe_values(tmp_path):
    data, meta = tmp_path / "data", tmp_path / "meta"
    p = quarantine_df(_df(), "AF", "../../etc", "1 2", "non_numeric_id",
                      data_root=data, meta_root=meta)
    assert Path(p).resolve().is_relative_to((data / "_quarantine").resolve())
    assert _report(meta).iloc[0].subject_raw == "../../etc"


def _plot():
    fig, ax = plt.subplots()
    ax.plot([1, 2])
    return ax


def _saver(tmp_path):
    s = SAVE_EVERYTHING()
    s.datadir = str(tmp_path / "data")
    s.metadir = str(tmp_path / "meta")
    return s


def test_valid_df_saved_with_int_session(tmp_path):
    s = _saver(tmp_path)
    df = _df(subject=8001.0, session=1.0)
    s.save_dfs([[8001.0, 1, df]], "AF")
    s.save_plots([[8001.0, _plot()]], "AF")
    base = tmp_path / "data" / "int" / "UI" / "8001" / "AF"
    assert (base / "data" / "8001_ses-1_cat-1.csv").exists()
    assert (base / "plot" / "8001_ses-1.png").exists()
    assert not (tmp_path / "data" / "_quarantine").exists()


def test_routing_obs_and_ne(tmp_path):
    s = _saver(tmp_path)
    s.save_dfs([[7100, 1, _df(7100)], [9100, 1, _df(9100)]], "AF")
    assert (tmp_path / "data/obs/UI/7100/AF/data/7100_ses-1_cat-1.csv").exists()
    assert (tmp_path / "data/int/NE/9100/AF/data/9100_ses-1_cat-1.csv").exists()
    assert s._get_folder(7700) == ("obs", "UI")
    assert s._get_folder("abc") is None


def test_blank_session_quarantined_and_plot_skipped(tmp_path):
    s = _saver(tmp_path)
    df = _df(session=np.nan)
    s.save_dfs([[8001, 1, df]], "AF")
    ax = _plot()
    s.save_plots([[8001, ax]], "AF")  # must not raise
    data = tmp_path / "data"
    assert not (data / "int").exists() and not (data / "obs").exists()
    q = list((data / "_quarantine" / "blank_session" / "8001" / "AF").glob("*.csv"))
    assert len(q) == 1
    assert not list(data.rglob("*.png"))
    assert not plt.fignum_exists(ax.figure.number)


def test_empty_id_quarantined(tmp_path):
    s = _saver(tmp_path)
    df = _df(subject=np.nan, session=1)
    s.save_dfs([[np.nan, 1, df]], "AF")
    s.save_plots([[np.nan, _plot()]], "AF")
    q = list((tmp_path / "data" / "_quarantine" / "empty_id" / "EMPTY" / "AF").glob("*.csv"))
    assert len(q) == 1
    assert not (tmp_path / "data" / "int").exists()


def test_no_ses_nan_anywhere(tmp_path):
    s = _saver(tmp_path)
    s.save_dfs(
        [
            [8001, 1, _df(session=np.nan)],
            [8002, 1, _df(8002, session=1)],
            [9999, 1, _df(9999)],
            [8003, 1, _df(8003, session=99)],
        ],
        "AF",
    )
    names = [str(p.relative_to(tmp_path)) for p in _all_files(tmp_path)]
    assert not [n for n in names if "ses-nan" in n or "ses-1.0" in n]
    assert any("8002_ses-1_cat-1.csv" in n for n in names)
    assert len(_report(tmp_path / "meta")) == 3
