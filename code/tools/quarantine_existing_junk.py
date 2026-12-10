"""
One-time cleanup PLAN for junk data already committed under ``data/``.

Walks ``<data-root>/<obs|int>/<UI|NE>/<subject_folder>/<task>/<data|plot>/<file>``
and classifies every file with the same validator the pipeline uses
(``data_processing.validation``):

* ``move``             - bad subject folder (task-named/empty, non-numeric,
                         out-of-band, test ID). Proposed destination is
                         ``data/_quarantine/<reason>/<subject>/<rest of path>``.
* ``needs_lab_session``- valid subject but blank/invalid session in the file
                         name. NEVER moved: the lab must retag these by hand.
* ``needs_review``     - valid subject sitting in the wrong study/site folder.
                         Never moved.

Default is a DRY RUN: nothing but the report CSV is written (and the default
report lives in the system temp dir, never in the repo). ``--apply`` runs
``git mv`` for ``move`` rows only. ``.DS_Store`` files and the existing
``_quarantine`` tree are ignored.

Usage:
    python code/tools/quarantine_existing_junk.py --data-root data
    python code/tools/quarantine_existing_junk.py --data-root data --apply
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import date
from typing import Dict, List, NamedTuple, Optional

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from data_processing.save_utils import QUARANTINE_DIR  # noqa: E402
from data_processing.validation import (  # noqa: E402
    safe_path_component,
    validate_subject,
    validate_subject_session,
)

TASK_CODES = frozenset(
    "AF ATS DSST DWL FN LC NF NNB NTS PC SM VNB WL".split()
)
REPORT_COLUMNS = [
    "path",
    "action",
    "reason",
    "subject_folder",
    "task",
    "session_raw",
    "proposed_destination",
]
_SES_RE = re.compile(r"_ses-(.*?)(?=_cat-|_plot|\.png$|\.csv$)")


class PlanRow(NamedTuple):
    path: str
    action: str
    reason: str
    subject_folder: str
    task: str
    session_raw: str
    proposed_destination: str


def _parse_session(filename: str) -> Optional[str]:
    match = _SES_RE.search(filename)
    return match.group(1) if match else None


def classify_path(rel_path: str, data_prefix: str = "data") -> Optional[PlanRow]:
    """Classify one file given its path relative to the data root."""
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    if len(parts) < 4 or parts[0] == QUARANTINE_DIR or parts[-1] == ".DS_Store":
        return None
    study, site, subject_folder = parts[0], parts[1], parts[2]
    rest = parts[3:]
    task = rest[0] if len(rest) > 1 else ""
    filename = parts[-1]
    path = "/".join([data_prefix] + parts) if data_prefix else "/".join(parts)
    session_raw = _parse_session(filename)

    def row(action, reason, dest=""):
        return PlanRow(
            path, action, reason, subject_folder, task, session_raw or "", dest
        )

    if subject_folder in TASK_CODES:
        reason = "empty_id"
    else:
        result = validate_subject(subject_folder)
        reason = None if result.ok else result.reason
    if reason:
        safe = "EMPTY" if subject_folder in TASK_CODES else safe_path_component(subject_folder)
        dest_parts = [QUARANTINE_DIR, reason, safe] + rest
        if data_prefix:
            dest_parts.insert(0, data_prefix)
        return row("move", reason, "/".join(dest_parts))

    if session_raw is not None:
        sres = validate_subject_session(subject_folder, session_raw)
        if not sres.ok:
            return row("needs_lab_session", sres.reason)
    result = validate_subject(subject_folder)
    if result.site_folder != (study, site):
        return row("needs_review", "wrong_site_folder")
    return None


def _default_repo_root(data_root: str) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", data_root, "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.path.dirname(os.path.abspath(data_root))


def plan(data_root: str, repo_root: Optional[str] = None) -> List[PlanRow]:
    """Walk ``data_root`` and return the sorted plan (repo-relative paths)."""
    data_root = os.path.abspath(data_root)
    repo_root = os.path.abspath(repo_root or _default_repo_root(data_root))
    prefix = os.path.relpath(data_root, repo_root).replace(os.sep, "/")
    if prefix == ".":
        prefix = ""
    rows: List[PlanRow] = []
    for dirpath, dirnames, filenames in os.walk(data_root):
        if dirpath == data_root:
            dirnames[:] = [d for d in dirnames if d != QUARANTINE_DIR]
        for name in filenames:
            rel = os.path.relpath(os.path.join(dirpath, name), data_root)
            found = classify_path(rel.replace(os.sep, "/"), prefix)
            if found:
                rows.append(found)
    rows.sort(key=lambda r: (r.action, r.path))
    return rows


def write_report(rows: List[PlanRow], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(REPORT_COLUMNS)
        for r in rows:
            writer.writerow(list(r))


def apply(rows: List[PlanRow], repo_root: str) -> Dict[str, int]:
    """``git mv`` every ``move`` row; other actions are never touched."""
    counts = {"moved": 0, "skipped": 0}
    for r in rows:
        if r.action != "move":
            continue
        src = os.path.join(repo_root, r.path)
        dst = os.path.join(repo_root, r.proposed_destination)
        if not os.path.exists(src):
            print(f"WARN missing source, skipped: {r.path}", file=sys.stderr)
            counts["skipped"] += 1
            continue
        if os.path.exists(dst):
            print(f"WARN destination exists, skipped: {r.proposed_destination}", file=sys.stderr)
            counts["skipped"] += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        proc = subprocess.run(
            ["git", "-C", repo_root, "mv", r.path, r.proposed_destination],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(f"WARN git mv failed ({proc.stderr.strip()}): {r.path}", file=sys.stderr)
            counts["skipped"] += 1
        else:
            counts["moved"] += 1
    return counts


def summarize(rows: List[PlanRow]) -> dict:
    move = [r for r in rows if r.action == "move"]
    return {
        "total": len(rows),
        "by_action": dict(Counter(r.action for r in rows)),
        "by_action_reason": {
            f"{a}/{rs}": n for (a, rs), n in sorted(Counter((r.action, r.reason) for r in rows).items())
        },
        "junk_subject_folders": sorted({r.subject_folder for r in move if r.subject_folder not in TASK_CODES}),
        "task_named_folders": sorted({r.subject_folder for r in move if r.subject_folder in TASK_CODES}),
        "lab_session_subjects": len({r.subject_folder for r in rows if r.action == "needs_lab_session"}),
    }


def _print_summary(summary: dict) -> None:
    print(f"Total flagged files: {summary['total']}")
    print("By action:")
    for k, v in sorted(summary["by_action"].items()):
        print(f"  {k}: {v}")
    print("By action/reason:")
    for k, v in summary["by_action_reason"].items():
        print(f"  {k}: {v}")
    junk = summary["junk_subject_folders"]
    tasks = summary["task_named_folders"]
    print(f"Distinct junk subject folders: {len(junk)}  {', '.join(junk)}")
    print(f"Distinct task-named folders: {len(tasks)}  {', '.join(tasks)}")
    print(f"Real subjects with needs_lab_session files: {summary['lab_session_subjects']}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--report", default=None)
    ap.add_argument("--apply", action="store_true", help="git mv 'move' rows (default: dry run)")
    ap.add_argument("--repo-root", default=None)
    args = ap.parse_args(argv)

    if not os.path.isdir(args.data_root):
        print(f"data root not found: {args.data_root}", file=sys.stderr)
        return 2
    repo_root = os.path.abspath(args.repo_root or _default_repo_root(os.path.abspath(args.data_root)))
    report = args.report or os.path.join(
        tempfile.gettempdir(), f"quarantine_existing_junk_{date.today():%Y%m%d}.csv"
    )
    rows = plan(args.data_root, repo_root)
    write_report(rows, report)
    print(f"Report: {report}")
    _print_summary(summarize(rows))
    if args.apply:
        counts = apply(rows, repo_root)
        print(f"Applied: moved={counts['moved']} skipped={counts['skipped']}")
    else:
        print("Dry run: no files moved (use --apply to git mv 'move' rows).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
