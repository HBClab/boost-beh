"""
Subject/session validation shared by the pull gate, the saver and meta rebuild.

Pure Python (no pandas/matplotlib import at module level). Anything that
fails validation must be quarantined, never saved under a guessed ID/session.

Subject bands (folder routing is unchanged from the historical behaviour):
    7000-7699  OBS     -> ('obs', 'UI')
    7700-7999  OO      -> ('obs', 'UI')
    8000-8999  INT_UI  -> ('int', 'UI')
    9000-9998  INT_NE  -> ('int', 'NE')
    9999       test ID (rejected)
"""
from __future__ import annotations

import math
import os
import re
from typing import Any, NamedTuple, Optional, Tuple

DEFAULT_MAX_SESSION = 12
MAX_SESSION = DEFAULT_MAX_SESSION  # default; env BOOST_MAX_SESSION overrides at call time
TEST_ID = 9999

REASONS = (
    "empty_id",
    "non_numeric_id",
    "test_id",
    "out_of_band_id",
    "blank_session",
    "invalid_session",
    "inconsistent_session",
)

_NUM_RE = re.compile(r"^\d+(\.0+)?$")
_SIGNED_NUM_RE = re.compile(r"^-?\d+(\.0+)?$")
_UNSAFE_RE = re.compile(r"[^A-Za-z0-9._-]")

# (low, high_inclusive, study, site_folder)
_BANDS = (
    (7000, 7699, "OBS", ("obs", "UI")),
    (7700, 7999, "OO", ("obs", "UI")),
    (8000, 8999, "INT_UI", ("int", "UI")),
    (9000, 9998, "INT_NE", ("int", "NE")),
)


class ValidationResult(NamedTuple):
    ok: bool
    subject: Optional[str] = None
    session: Optional[int] = None
    study: Optional[str] = None
    site_folder: Optional[Tuple[str, str]] = None
    reason: Optional[str] = None


def get_max_session(max_session: Optional[int] = None) -> int:
    """Explicit param > env BOOST_MAX_SESSION > module default."""
    if max_session is not None:
        return int(max_session)
    env = os.environ.get("BOOST_MAX_SESSION", "").strip()
    if env:
        try:
            return int(env)
        except ValueError:
            pass
    return MAX_SESSION


def is_blank(raw: Any) -> bool:
    """None, NaN, or a blank/'nan' string."""
    if raw is None:
        return True
    if isinstance(raw, float) and math.isnan(raw):
        return True
    if isinstance(raw, str):
        return raw.strip().lower() in ("", "nan")
    try:  # pandas NA/NaT and numpy NaN scalars
        return bool(raw != raw)
    except (TypeError, ValueError):
        return False


def stringify_raw(raw: Any) -> str:
    """Consistent text form of a raw value (None/NaN -> '', tuples joined by '|')."""
    if isinstance(raw, (tuple, list)):
        return "|".join(stringify_raw(x) for x in raw)
    if raw is None or (isinstance(raw, str) and raw.strip().lower() == "nan"):
        return ""
    if is_blank(raw):
        return ""
    return str(raw).strip()


def safe_path_component(raw: Any) -> str:
    """Filesystem-safe name: 'EMPTY' if blank, else [A-Za-z0-9._-] only, max 40 chars."""
    text = stringify_raw(raw)
    if not text:
        return "EMPTY"
    safe = _UNSAFE_RE.sub("_", text)[:40]
    if not safe.strip("."):  # '.', '..' and friends must never act as path parts
        safe = "_" * len(safe)
    return safe


def validate_subject(subject_raw: Any) -> ValidationResult:
    """Validate only the subject ID."""
    if is_blank(subject_raw):
        return ValidationResult(False, reason="empty_id")
    text = str(subject_raw).strip()
    if not _NUM_RE.match(text):
        return ValidationResult(False, reason="non_numeric_id")
    value = int(text.split(".")[0])
    if value == TEST_ID:
        return ValidationResult(False, reason="test_id")
    for low, high, study, folder in _BANDS:
        if low <= value <= high:
            return ValidationResult(
                True, subject=str(value), study=study, site_folder=folder
            )
    return ValidationResult(False, reason="out_of_band_id")


def _parse_session(session_raw: Any) -> Optional[int]:
    """Integer value of a session, or None if it is not integer-valued."""
    if isinstance(session_raw, bool):
        return None
    if isinstance(session_raw, str):
        text = session_raw.strip()
        if not _SIGNED_NUM_RE.match(text):
            return None
        return int(text.split(".")[0])
    try:
        as_float = float(session_raw)
    except (TypeError, ValueError):
        return None
    if math.isnan(as_float) or math.isinf(as_float) or not as_float.is_integer():
        return None
    return int(as_float)


def _session_key(value: Any) -> Any:
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value).strip()


def validate_subject_session(
    subject_raw: Any, session_raw: Any, max_session: Optional[int] = None
) -> ValidationResult:
    """
    Validate a (subject, session) pair.

    ``session_raw`` may be a scalar, or a tuple/list of the distinct session
    values found in a dataframe (as produced by ``extract_raw_ids``); more than
    one distinct value is rejected as ``inconsistent_session``.
    A subject failure takes precedence in ``reason``; on a session-only failure
    ``subject``/``study``/``site_folder`` are still populated.
    """
    subj = validate_subject(subject_raw)
    if not subj.ok:
        return subj

    def reject(reason: str) -> ValidationResult:
        return subj._replace(ok=False, reason=reason)

    if isinstance(session_raw, (tuple, list)):
        values = [v for v in session_raw if not is_blank(v)]
        if len({_session_key(v) for v in values}) > 1:
            return reject("inconsistent_session")
        session_raw = values[0] if values else None

    if is_blank(session_raw):
        return reject("blank_session")
    session = _parse_session(session_raw)
    if session is None or not 1 <= session <= get_max_session(max_session):
        return reject("invalid_session")
    return subj._replace(session=session)


def extract_raw_ids(df) -> Tuple[Any, Any]:
    """
    Pull (subject_raw, session_raw) out of a dataframe.

    subject_raw: first non-blank ``subject_id`` value, else None.
    session_raw: first non-blank value of ``session_number`` then ``session``;
    None if absent/all blank. If the column holds more than one distinct value
    a tuple of the distinct values is returned (validator -> inconsistent_session).
    """
    subject_raw = None
    if "subject_id" in df.columns:
        for value in df["subject_id"]:
            if not is_blank(value):
                subject_raw = value
                break

    session_raw = None
    for column in ("session_number", "session"):
        if column not in df.columns:
            continue
        distinct: list = []
        seen = set()
        for value in df[column]:
            if is_blank(value):
                continue
            key = _session_key(value)
            if key not in seen:
                seen.add(key)
                distinct.append(value)
        if distinct:
            session_raw = distinct[0] if len(distinct) == 1 else tuple(distinct)
            break
    return subject_raw, session_raw
