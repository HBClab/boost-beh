"""Tests for PS QC categorisation, including the DSST branch."""
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_processing.ps_qc import PS_QC  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _ps():
    return PS_QC("response_time", "correct", 1, 0, "block_c", 30000)


def _dsst():
    return PS_QC("block_dur", "correct", 1, 0, "block_c", 125)


def _load(name):
    return pd.read_csv(FIXTURES / name)


def test_ps_high_accuracy_is_category_1():
    category, acc = _ps().ps_qc(_load("ps_lc.csv"), threshold=60)
    assert category == 1
    assert acc[0] == 90.0
    assert acc[1] == 80.0


def test_ps_low_condition_accuracy_is_category_2():
    df = _load("ps_lc.csv")
    # block 1 rows are indices 10-19; zero out the last six so block 1 lands at 40%.
    # accuracy comes back in percent, so the threshold is on the 0-100 scale
    df.loc[(df["block_c"] == 1) & (df.index >= 14), "correct"] = 0
    category, acc = _ps().ps_qc(df, threshold=60)
    assert category == 2
    assert acc[1] == 40.0


def test_dsst_high_accuracy_is_category_1():
    category, acc = _dsst().ps_qc(_load("ps_dsst.csv"), threshold=60, DSST=True)
    assert category == 1
    assert acc[0] == 90.0
    assert acc[1] == 80.0


def test_dsst_low_condition_accuracy_is_category_2():
    df = _load("ps_dsst.csv")
    df.loc[(df["block_c"] == 1) & (df.index >= 14), "correct"] = 0
    category, acc = _dsst().ps_qc(df, threshold=60, DSST=True)
    assert category == 2
    assert acc[1] == 40.0
