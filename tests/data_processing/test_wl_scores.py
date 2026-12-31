"""Word-list scores in the master, worked out by hand on made-up sessions."""
import sys
from pathlib import Path

import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[2] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_processing.meta import META_RECREATE, WL_SCORE_COLUMNS  # noqa: E402

# Written out here on purpose, so that a word lost from the code is noticed.
STUDY = {
    "A": "book flower train rug meadow harp salt finger apple chimney button log key rattle gold",
    "B": "street grass door arm star wife window city pupil cabin lake pipe skin fire clock",
    "C": "tower wheat queen sugar home boy doctor camp flag letter corn nail cattle shore body",
}
DISTRACTOR = {
    "A": "bowl dawn judge grant insect plane county pool seed sheep meal coat bottle peach chair",
    "B": "baby ocean palace lip bar dress steam coin rock army building friend storm village cell",
    "C": "sky dollar valley butter hall diamond winter mother christmas meat forest tool plant "
         "money hotel",
}
REPEAT_COLUMNS = [f"{column}_repeats" for column in WL_SCORE_COLUMNS]


def _typed(words, condition, block_c, unsubmitted=""):
    """One row per key press, as the task saves them. Enter submits a word.
    When time runs out, one last row holds the letters typed so far and "None"."""
    rows, seconds = [], 0.0
    for word, enter in [(w, True) for w in words] + [(unsubmitted, False)]:
        for i, letter in enumerate(word, start=1):
            seconds += 0.2
            rows.append([condition, block_c, letter, word[:i], seconds])
        if enter:
            seconds += 0.2
            rows.append([condition, block_c, "enter", word + "enter", seconds])
        elif word:
            rows.append([condition, block_c, None, word + "None", 60.0])
    return pd.DataFrame(
        rows, columns=["condition", "block_c", "response", "multichar_response", "block_dur"]
    )


def _wl(blocks, distractor, immediate):
    """WL session: a start row, up to five learning blocks, then the other two phases."""
    parts = [pd.DataFrame([{"response": "space"}])]
    for number, words in enumerate(blocks, start=1):
        parts.append(words if isinstance(words, pd.DataFrame) else _typed(words, "learn", number))
    parts.append(_typed(distractor, "distr", 6))
    parts.append(_typed(immediate, "immed", 7))
    return pd.concat(parts, ignore_index=True)


def _dwl(words, unsubmitted=""):
    """DWL session: one row per word. The first row is already a word."""
    rows = [["enter", word + "enter"] for word in words]
    if unsubmitted:
        rows.append([None, unsubmitted + "None"])
    df = pd.DataFrame(rows, columns=["response", "multichar_response"])
    return df.assign(condition="delay", block_c=8, block_dur=2.0)


def _save(root, task, df, version="A", category=1):
    out = root / "data" / "obs" / "UI" / "101" / task / "data"
    out.mkdir(parents=True, exist_ok=True)
    df = df.assign(subject_id=101, session_number=1, task_vers=version)
    df.to_csv(out / f"101_ses-1_cat-{category}.csv", index=False)


def _score(root, version="A", wl=None, dwl=None):
    """The master row for one made-up participant."""
    for task, df in (("WL", wl), ("DWL", dwl)):
        if df is not None:
            _save(root, task, df, version)
    META_RECREATE(data_root=root / "data", meta_root=root / "meta").recreate("wl")
    master = pd.read_csv(root / "meta" / "wl_master.csv")
    assert len(master) == 1
    return master.loc[0]


@pytest.mark.parametrize("version", ["A", "B", "C"])
def test_perfect_response_scores_15_everywhere(tmp_path, version):
    study, distractor = STUDY[version].split(), DISTRACTOR[version].split()
    assert len(set(study)) == len(set(distractor)) == 15
    row = _score(tmp_path, version, _wl([study] * 5, distractor, study), _dwl(study))
    assert row[WL_SCORE_COLUMNS].tolist() == [15] * 8
    assert row[REPEAT_COLUMNS].tolist() == [0] * 8


def test_first_word_counts_in_every_block(tmp_path):
    row = _score(tmp_path, "A", _wl([["book"]] * 5, ["bowl"], ["book"]), _dwl(["book"]))
    assert row[WL_SCORE_COLUMNS].tolist() == [1] * 8


def test_repeats_count_once_and_have_their_own_column(tmp_path):
    words = ["book", "flower", "book", "flowr", "book"]   # 2 words, 3 repeats, 1 with a typo
    distractor = ["bowl", "bowl", "dawn"]                 # 2 words, 1 repeat
    row = _score(tmp_path, "A", _wl([words] * 5, distractor, words), _dwl(words))
    assert row[WL_SCORE_COLUMNS].tolist() == [2] * 8
    assert row[REPEAT_COLUMNS].tolist() == [3, 3, 3, 3, 3, 1, 3, 3]


def test_repeats_can_be_counted_again_with_one_setting(tmp_path, monkeypatch):
    monkeypatch.setattr("data_processing.scoring_rules.WL_REPEATS_ADD_POINTS", True)
    words = ["book", "flower", "book"]
    row = _score(tmp_path, "A", _wl([words] * 5, ["bowl"], words), _dwl(words))
    assert row[WL_SCORE_COLUMNS].tolist() == [3, 3, 3, 3, 3, 1, 3, 3]
    assert row[REPEAT_COLUMNS].tolist() == [1, 1, 1, 1, 1, 0, 1, 1]


def test_intrusions_score_nothing_and_are_not_repeats(tmp_path):
    # words of the other list, a word of no list, and one real answer
    study_block = ["bowl", "book", "bowl", "elephant"]
    distractor_block = ["book", "bowl", "book", "elephant"]
    row = _score(
        tmp_path, "A", _wl([study_block] * 5, distractor_block, study_block), _dwl(study_block)
    )
    assert row[WL_SCORE_COLUMNS].tolist() == [1] * 8
    assert row[REPEAT_COLUMNS].tolist() == [0] * 8


def test_letters_left_without_enter_do_not_move_a_word_to_another_block(tmp_path):
    """Block 1 ends while a long word is typed. The short first word of
    block 2 still belongs to block 2."""
    first = _typed(["book"], "learn", 1, unsubmitted="buttons")
    row = _score(tmp_path, "A", _wl([first, ["key"], ["log"], ["rug"], ["salt"]], ["bowl"], []))
    assert row[["block_1", "block_2", "block_3", "block_4", "block_5"]].tolist() == [1] * 5


def test_phases_that_never_ran_are_empty_not_zero(tmp_path):
    wl = pd.concat(
        [pd.DataFrame([{"response": "space"}]), _typed(["book", "rug"], "learn", 1)],
        ignore_index=True,
    )
    row = _score(tmp_path, "A", wl)
    assert row[["block_1", "block_1_repeats"]].tolist() == [2, 0]
    rest = [c for c in WL_SCORE_COLUMNS + REPEAT_COLUMNS if not c.startswith("block_1")]
    assert row[rest].isna().all()


def test_a_phase_that_ran_without_a_right_answer_is_zero(tmp_path):
    row = _score(tmp_path, "A", _wl([["book"]] * 5, ["zebra"], ["zebra"]), _dwl(["zebra"]))
    assert row[["distraction", "immediate", "delay"]].tolist() == [0, 0, 0]


def _all_blocks_end_with(study_word, distractor_word):
    """Every block: one submitted word, then a word cut off by the time limit."""
    learning = [_typed(["book"], "learn", n, unsubmitted=study_word) for n in range(1, 6)]
    wl = pd.concat(
        [pd.DataFrame([{"response": "space"}])] + learning
        + [_typed(["bowl"], "distr", 6, unsubmitted=distractor_word),
           _typed(["book"], "immed", 7, unsubmitted=study_word)],
        ignore_index=True,
    )
    return wl, _dwl(["book"], unsubmitted=study_word)


@pytest.mark.parametrize("word", ["rattle", "gold", "key"])
def test_word_without_enter_does_not_count_in_any_block(tmp_path, word):
    wl, dwl = _all_blocks_end_with(word, "peach")
    row = _score(tmp_path, "A", wl, dwl)
    assert row[WL_SCORE_COLUMNS].tolist() == [1] * 8


@pytest.mark.parametrize("word", ["rattle", "gold", "key"])
def test_words_without_enter_can_be_counted_with_one_setting(tmp_path, monkeypatch, word):
    monkeypatch.setattr("data_processing.scoring_rules.WL_UNSUBMITTED_WORDS_COUNT", True)
    wl, dwl = _all_blocks_end_with(word, "peach")
    row = _score(tmp_path, "A", wl, dwl)
    assert row[WL_SCORE_COLUMNS].tolist() == [2] * 8


@pytest.mark.parametrize("stopped_category, complete_category", [(3, 1), (1, 3)])
def test_a_stopped_attempt_does_not_replace_the_complete_session(
    tmp_path, stopped_category, complete_category
):
    """Two files for one session, read in either order."""
    stopped = _typed(["book", "rug", "log"], "learn", 1)
    complete = _wl([["book"]] * 5, ["bowl"], ["book", "rug"])
    _save(tmp_path, "WL", stopped, category=stopped_category)
    _save(tmp_path, "WL", complete, category=complete_category)
    row = _score(tmp_path)
    assert row[WL_SCORE_COLUMNS[:-1]].tolist() == [1, 1, 1, 1, 1, 1, 2]
