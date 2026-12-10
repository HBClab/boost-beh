import csv
import hashlib
import os
import re
from datetime import date
import pandas as pd
import matplotlib.pyplot as plt
from termcolor import cprint
from pathlib import Path

from .validation import (
    extract_raw_ids,
    safe_path_component,
    stringify_raw,
    validate_subject,
    validate_subject_session,
)

QUARANTINE_DIR = "_quarantine"
QUARANTINE_REPORT = "quarantine_report.csv"
QUARANTINE_COLUMNS = [
    "date_first_seen",
    "task",
    "subject_raw",
    "session_raw",
    "reason",
    "jatos_study_result_id",
    "quarantine_path",
]
_DEDUP_COLUMNS = ("task", "subject_raw", "session_raw", "reason", "quarantine_path")


def quarantine_df(
    df,
    task,
    subject_raw,
    session_raw,
    reason,
    data_root="./data",
    meta_root="./meta",
    today=None,
):
    """
    Write a rejected dataframe under ``<data_root>/_quarantine/<reason>/...`` and
    log it once in ``<meta_root>/quarantine_report.csv``.

    Idempotent: the file name carries the JATOS study result id (or a content
    hash), and the report row is only appended if an identical
    (task, subject, session, reason, path) row is not already present.

    Returns the quarantine file path (str).
    """
    subject_text = stringify_raw(subject_raw)
    session_text = stringify_raw(session_raw)
    result_id = df.attrs.get("jatos_study_result_id")
    if result_id is not None and str(result_id).strip() != "":
        result_id = str(result_id).strip()
        key = "r" + safe_path_component(result_id)
    else:
        result_id = ""
        digest = hashlib.sha1(df.to_csv(index=False).encode("utf-8")).hexdigest()
        key = "h" + digest[:12]

    safe_subject = safe_path_component(subject_text)
    safe_session = safe_path_component(session_text)
    outdir = os.path.join(
        str(data_root), QUARANTINE_DIR, reason, safe_subject, safe_path_component(task)
    )
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, f"{safe_subject}_ses-{safe_session}_{key}.csv")
    df.to_csv(out_path, index=False)

    row = {
        "date_first_seen": _date_text(today),
        "task": task,
        "subject_raw": subject_text,
        "session_raw": session_text,
        "reason": reason,
        "jatos_study_result_id": result_id,
        "quarantine_path": os.path.normpath(out_path).replace(os.sep, "/"),
    }
    _append_quarantine_report(Path(meta_root) / QUARANTINE_REPORT, row)
    return out_path


def _date_text(today):
    if today is None:
        return date.today().isoformat()
    if isinstance(today, str):
        return today
    return today.isoformat()


def _append_quarantine_report(report_path, row):
    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if report_path.exists():
        with open(report_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    dedup_key = tuple(row[c] for c in _DEDUP_COLUMNS)
    if any(tuple(r.get(c, "") for c in _DEDUP_COLUMNS) == dedup_key for r in rows):
        return False
    rows.append(row)
    tmp_path = report_path.with_suffix(report_path.suffix + ".tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=QUARANTINE_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in QUARANTINE_COLUMNS})
    tmp_path.replace(report_path)
    return True


class SAVE_EVERYTHING:
    def __init__(self):
        self.datadir = './data'
        self.metadir = './meta'
        self.sessions = {}  # Dictionary to track session numbers for each subjectID
        self.quarantined = set()  # subjects with at least one rejected df

    def _get_folder(self, subjID):
        """(study folder, site folder) for a valid ID, or None for an invalid one."""
        return validate_subject(subjID).site_folder

    @staticmethod
    def _subject_key(subject_raw):
        result = validate_subject(subject_raw)
        return result.subject if result.ok else stringify_raw(subject_raw)

    def save_dfs(self, categories, task):
        cprint("saving task: " + task, "green")
        for subjectID, category, df in categories:
            _, session_raw = extract_raw_ids(df)
            result = validate_subject_session(subjectID, session_raw)
            if not result.ok:
                path = quarantine_df(
                    df, task, subjectID, session_raw, result.reason,
                    data_root=self.datadir, meta_root=self.metadir,
                )
                self.quarantined.add(self._subject_key(subjectID))
                cprint(
                    f"quarantined {task} subject={stringify_raw(subjectID) or 'EMPTY'} "
                    f"session={stringify_raw(session_raw) or 'EMPTY'} "
                    f"reason={result.reason} -> {path}",
                    "yellow",
                )
                continue

            folder1, folder2 = result.site_folder
            subject, session = result.subject, result.session
            outdir = os.path.join(self.datadir, folder1, folder2, subject, task, 'data')
            os.makedirs(outdir, exist_ok=True)
            csv_path = os.path.join(outdir, f"{subject}_ses-{session}_cat-{category}.csv")
            df.to_csv(csv_path, index=False)

            # Update the sessions dictionary
            if subject not in self.sessions:
                self.sessions[subject] = set()
            self.sessions[subject].add(session)

    @staticmethod
    def _close_plot(plot_obj):
        items = plot_obj if isinstance(plot_obj, tuple) else (plot_obj,)
        for item in items:
            fig = getattr(item, "figure", None)
            if fig is not None:
                plt.close(fig)

    def save_plots(self, plots, task):
        # Validate 'plots' for NoneType objects
        if plots is None or any(item is None for item in plots):
            raise ValueError("The 'plots' list contains NoneType objects, which are not allowed.")

        for subjectID, plot_obj in plots:
            # Ensure subjectID and plot_obj are valid
            if subjectID is None or plot_obj is None:
                raise ValueError(f"Invalid data in plots: subjectID={subjectID}, plot_obj={plot_obj}")

            subject = self._subject_key(subjectID)
            if subject in self.quarantined or subject not in self.sessions:
                self._close_plot(plot_obj)
                cprint(
                    f"skipping plot for {task} subject={subject or 'EMPTY'}: "
                    "no accepted session (quarantined or invalid)",
                    "yellow",
                )
                continue

            folder1, folder2 = self._get_folder(subject)
            outdir = os.path.join(self.datadir, folder1, folder2, subject, task, 'plot')
            os.makedirs(outdir, exist_ok=True)

            for session in self.sessions[subject]:
                if isinstance(plot_obj, tuple):  # Handle multiple plots
                    for i, individual_plot in enumerate(plot_obj):
                        plot_path = os.path.join(outdir, f"{subject}_ses-{session}_plot{i+1}.png")
                        individual_plot.figure.savefig(plot_path)
                        plt.close(individual_plot.figure)
                else:  # Handle a single plot
                    plot_path = os.path.join(outdir, f"{subject}_ses-{session}.png")
                    plot_obj.figure.savefig(plot_path)
                    plt.close(plot_obj.figure)


def normalize_category_exports(
    base_dir: str | Path = "data",
    dry_run: bool = False,
) -> dict[str, list]:
    """
    Rename tuple-suffixed QC CSV exports so filenames carry only the scalar category.

    For each file like ``*_cat-(1, {...}).csv`` we either:
      * rename it to ``*_cat-1.csv`` when no normalized file already exists, or
      * delete the tuple version if the normalized file is already present.

    Args:
        base_dir: Root directory to scan (defaults to project ``data`` folder).
        dry_run: When True, report planned actions without renaming/deleting.

    Returns:
        dict with keys ``renamed`` (list of (old, new) Paths), ``deleted`` (list of Paths),
        and ``skipped`` (Paths that matched the pattern but could not be normalized).
    """
    base_path = Path(base_dir).expanduser()
    if not base_path.exists():
        return {"renamed": [], "deleted": [], "skipped": []}

    matches = sorted(base_path.rglob("*.csv"))
    renamed: list[tuple[Path, Path]] = []
    deleted: list[Path] = []
    skipped: list[Path] = []

    for csv_path in matches:
        name = csv_path.name
        if "cat-" not in name:
            continue
        prefix_part, suffix_part = name.split("cat-", 1)
        if not suffix_part:
            continue

        first_char = suffix_part[0]
        if first_char == "(":
            cat_match = re.match(r"\((\d+)", suffix_part)
        elif first_char == "[":
            cat_match = re.match(r"\[(\d+)", suffix_part)
        else:
            continue

        if not cat_match:
            skipped.append(csv_path)
            continue

        category = cat_match.group(1)
        new_name = f"{prefix_part}cat-{category}{csv_path.suffix}"
        target_path = csv_path.with_name(new_name)

        if target_path.exists():
            deleted.append(csv_path)
            if not dry_run:
                try:
                    csv_path.unlink()
                except FileNotFoundError:
                    continue
            continue

        renamed.append((csv_path, target_path))
        if not dry_run:
            try:
                csv_path.rename(target_path)
            except FileNotFoundError:
                continue

    if renamed or deleted:
        msg = (
            f"Normalized QC exports: {len(renamed)} renamed, "
            f"{len(deleted)} duplicates removed."
        )
        cprint(msg, "yellow")

    if skipped:
        cprint(f"Skipped {len(skipped)} files; inspect patterns.", "red")

    return {"renamed": renamed, "deleted": deleted, "skipped": skipped}


"""

7000s- UI Observational
8000s- UI Intervention
9000s- NE Intervention

folder structure =
int -> UI/NE -> subID -> task -> data/plot
obs -> UI/NE -> subID -> task -> data/plot

"""
