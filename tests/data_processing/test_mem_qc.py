"""Tests for MEM QC pass/flag categorisation."""
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_processing.mem_qc import MEM_QC  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "mem_fn.csv"


def _mem():
    return MEM_QC("response_time", "correct", 1, 0, "block_c", 4000)


def _load():
    return pd.read_csv(FIXTURE)


def test_mem_high_accuracy_is_category_1():
    category, acc = _mem().fn_sm_qc(_load(), threshold=60)
    assert category == 1
    assert acc[0] == 90.0
    assert acc[1] == 80.0


def test_mem_low_condition_accuracy_is_category_2():
    df = _load()
    # block 1 rows are indices 10-19; zero out the last six so block 1 lands at 40%.
    # accuracy comes back in percent, so the threshold is on the 0-100 scale
    df.loc[(df["block_c"] == 1) & (df.index >= 14), "correct"] = 0
    category, acc = _mem().fn_sm_qc(df, threshold=60)
    assert category == 2
    assert acc[1] == 40.0
