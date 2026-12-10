import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from tools import quarantine_existing_junk as q  # noqa: E402


def test_ignored_paths():
    assert q.classify_path("int/NE/9001/AF/data/.DS_Store") is None
    assert q.classify_path("_quarantine/empty_id/EMPTY/AF/data/x.csv") is None
    assert q.classify_path("int/NE/.DS_Store") is None


def test_task_named_folder():
    r = q.classify_path("int/NE/AF/data/_ses-nan_cat-1.csv")
    assert (r.action, r.reason, r.subject_folder, r.task) == ("move", "empty_id", "AF", "data")
    assert r.path == "data/int/NE/AF/data/_ses-nan_cat-1.csv"
    assert r.proposed_destination == "data/_quarantine/empty_id/EMPTY/data/_ses-nan_cat-1.csv"
    r = q.classify_path("int/NE/AF/plot/_ses-nan_plot1.png")
    assert r.action == "move" and r.session_raw == "nan"


@pytest.mark.parametrize(
    "folder,reason",
    [("00", "out_of_band_id"), ("0", "out_of_band_id"), ("9999", "test_id"),
     ("83664", "out_of_band_id"), ("abc", "non_numeric_id")],
)
def test_junk_subject_folders(folder, reason):
    r = q.classify_path(f"int/NE/{folder}/NNB/data/{folder}_ses-1_cat-1.csv")
    assert r.action == "move" and r.reason == reason
    assert r.proposed_destination == f"data/_quarantine/{reason}/{folder}/NNB/data/{folder}_ses-1_cat-1.csv"


def test_valid_file_not_reported():
    assert q.classify_path("int/UI/8001/NNB/data/8001_ses-1_cat-1.csv") is None
    assert q.classify_path("int/UI/8001/NNB/plot/8001_ses-1_plot2.png") is None
    assert q.classify_path("int/UI/8001/NNB/plot/8001.png") is None  # no session token


@pytest.mark.parametrize(
    "name,reason,raw",
    [("9007_ses-_cat-1.csv", "blank_session", ""),
     ("9007_ses-nan_cat-1.csv", "blank_session", "nan"),
     ("9007_ses-33_cat-1.csv", "invalid_session", "33"),
     ("9007_ses-1 2_cat-1.csv", "invalid_session", "1 2"),
     ("9007_ses-1111_plot1.png", "invalid_session", "1111"),
     ("9007_ses-2 2.png", "invalid_session", "2 2")],
)
def test_needs_lab_session(name, reason, raw):
    r = q.classify_path(f"int/NE/9007/NNB/data/{name}")
    assert (r.action, r.reason, r.session_raw, r.proposed_destination) == (
        "needs_lab_session", reason, raw, "")


def test_wrong_site_folder():
    r = q.classify_path("int/NE/8001/NNB/data/8001_ses-1_cat-1.csv")
    assert (r.action, r.reason, r.proposed_destination) == ("needs_review", "wrong_site_folder", "")


def _touch(root, rel):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x\n")


FILES = [
    "data/int/UI/8001/NNB/data/8001_ses-1_cat-1.csv",
    "data/int/NE/9007/NNB/data/9007_ses-_cat-1.csv",
    "data/int/NE/00/NNB/data/00_ses-1_cat-1.csv",
    "data/int/NE/AF/plot/_ses-nan_plot1.png",
    "data/int/NE/9001/AF/data/.DS_Store",
    "data/_quarantine/test_id/9999/AF/data/9999_ses-1_cat-1.csv",
]


def test_plan_and_dry_run(tmp_path):
    for f in FILES:
        _touch(tmp_path, f)
    rows = q.plan(str(tmp_path / "data"), str(tmp_path))
    assert [(r.action, r.subject_folder) for r in rows] == [
        ("move", "00"), ("move", "AF"), ("needs_lab_session", "9007")]
    report = tmp_path.parent / (tmp_path.name + "_report.csv")
    rc = q.main(["--data-root", str(tmp_path / "data"), "--repo-root", str(tmp_path),
                 "--report", str(report)])
    assert rc == 0
    with open(report, newline="") as fh:
        assert list(csv.reader(fh))[0] == q.REPORT_COLUMNS
    for f in FILES:
        assert (tmp_path / f).exists()
    s = q.summarize(rows)
    assert s["by_action"] == {"move": 2, "needs_lab_session": 1}
    assert s["lab_session_subjects"] == 1
    assert s["task_named_folders"] == ["AF"] and s["junk_subject_folders"] == ["00"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_apply_uses_git_mv(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    for f in FILES[:4]:
        _touch(tmp_path, f)
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    rows = q.plan(str(tmp_path / "data"), str(tmp_path))
    counts = q.apply(rows, str(tmp_path))
    assert counts == {"moved": 2, "skipped": 0}
    assert (tmp_path / "data/_quarantine/out_of_band_id/00/NNB/data/00_ses-1_cat-1.csv").exists()
    assert (tmp_path / "data/_quarantine/empty_id/EMPTY/plot/_ses-nan_plot1.png").exists()
    assert (tmp_path / FILES[1]).exists() and (tmp_path / FILES[0]).exists()
    status = subprocess.run(["git", "-C", str(tmp_path), "status", "--porcelain"],
                            capture_output=True, text=True, check=True).stdout
    assert status.count("R  ") == 2
    # second apply: sources gone -> skipped, nothing raised
    rows2 = q.plan(str(tmp_path / "data"), str(tmp_path))
    assert [r.action for r in rows2] == ["needs_lab_session"]
