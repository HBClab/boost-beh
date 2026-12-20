"""Tests for CC QC categorisation and consecutive max-RT detection."""
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_processing.cc_qc import CCqC  # noqa: E402
from data_processing.utils import QC_UTILS  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "cc_af.csv"


def _cc():
    return CCqC("AF", 1800, "response_time", "correct", 1, 0, "condition")


def _load():
    return pd.read_csv(FIXTURE)


def test_cc_high_accuracy_is_category_1():
    category, acc = _cc().cc_qc(_load(), threshold=60)
    assert category == 1
    assert acc["AF"] == 90.0
    assert acc["NF"] == 80.0


def test_cc_low_condition_accuracy_is_category_2():
    df = _load()
    # NF rows are indices 10-19; zero out the last six so NF lands at 40%.
    # accuracy comes back in percent, so the threshold is on the 0-100 scale
    df.loc[(df["condition"] == "NF") & (df.index >= 14), "correct"] = 0
    category, acc = _cc().cc_qc(df, threshold=60)
    assert category == 2
    assert acc["NF"] == 40.0


def test_cc_detects_consecutive_max_rt_run():
    df = _load()
    num, max_consecutive, ranges = QC_UTILS.get_max_rt_info(df, 1800, "response_time")
    assert num == 3
    assert max_consecutive == 3
    assert ranges == [(3, 5)]
