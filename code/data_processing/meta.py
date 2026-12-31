from __future__ import annotations

from asyncio import tasks
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from . import scoring_rules
from .utils import QC_UTILS
from .wl_qc import WL_QC


@dataclass
class ParsedIdentifiers:
    subject_id: str
    session: Optional[object]


WL_SCORE_COLUMNS = [
    "block_1", "block_2", "block_3", "block_4", "block_5",
    "distraction", "immediate", "delay",
]
WL_REPEAT_COLUMNS = [f"{column}_repeats" for column in WL_SCORE_COLUMNS]


class META_RECREATE:
    """
    Rebuild domain-level meta aggregates by rescanning saved QC CSV exports.

    Usage
    -----
        META_RECREATE().recreate("cc")
        META_RECREATE().recreate("mem")
        META_RECREATE().recreate("ps")
        META_RECREATE().recreate("wl")
        META_RECREATE().recreate("ts")

    Each invocation rewrites the corresponding meta CSV(s) under ``meta/``.
    """

    CC_TASKS = {"AF", "NF", "NTS", "ATS", "NNB", "VNB"}
    MEM_TASKS = {"FN", "SM"}
    PS_TASKS = {"PC", "LC", "DSST"}
    WL_TASKS = {"WL", "DWL"}
    TS_TASKS = {"ATS", "NTS"}

    FILENAME_PATTERN = re.compile(r"(?P<subject>\d+)_ses-(?P<session>[^_]+)_cat-")

    def __init__(
        self,
        data_root: Path | str | None = None,
        meta_root: Path | str | None = None,
    ) -> None:
        base_dir = Path(__file__).resolve().parents[2]
        self.data_root = Path(data_root) if data_root else base_dir / "data"
        self.meta_root = Path(meta_root) if meta_root else base_dir / "meta"
        self.meta_root.mkdir(parents=True, exist_ok=True)

        self._qc_utils = QC_UTILS()

    # ------------------------------------------------------------------ public
    def recreate(self, domain: str) -> Dict[str, Path]:
        """
        Rebuild the meta CSV(s) for ``domain`` and return the paths written.

        Args:
            domain: One of ``cc``, ``mem``, ``ps``, or ``wl`` (case-insensitive).

        Returns:
            Mapping of output filename to absolute Path.
        """
        domain_key = domain.lower()
        if domain_key == "cc":
            df = self._build_cc_master()
            target = self.meta_root / "cc_master.csv"
            self._write_atomic(df, target)
            return {"cc_master.csv": target}

        if domain_key == "mem":
            df = self._build_mem_master()
            target = self.meta_root / "mem_master.csv"
            self._write_atomic(df, target)
            return {"mem_master.csv": target}

        if domain_key == "ps":
            df = self._build_ps_master()
            target = self.meta_root / "ps_master.csv"
            self._write_atomic(df, target)
            return {"ps_master.csv": target}
        
        if domain_key == "ts":
            df = self._build_ts_master()
            target = self.meta_root / "ts_master.csv"
            self._write_atomic(df, target)
            return {"ts_master.csv": target}

        if domain_key == "wl":
            wide, flat = self._build_wl_master()
            wide_target = self.meta_root / "wl_master_wide.csv"
            flat_target = self.meta_root / "wl_master.csv"
            self._write_atomic(wide, wide_target)
            self._write_atomic(flat, flat_target)
            return {
                "wl_master_wide.csv": wide_target,
                "wl_master.csv": flat_target,
            }
        
        

        raise ValueError(
            "Domain must be one of {'cc', 'mem', 'ps', 'wl', 'ts'}; "
            f"received '{domain}'."
        )
        

    # ----------------------------------------------------------------- helpers
    def _write_atomic(self, df: pd.DataFrame, path: Path) -> None:
        temp_path = path.with_suffix(path.suffix + ".tmp")
        df.to_csv(temp_path, index=False)
        temp_path.replace(path)

    def _iter_task_files(self, tasks: Iterable[str]) -> Iterable[Tuple[str, Path]]:
        for task in sorted(set(tasks)):
            pattern = f"**/{task}/data/*.csv"
            for path in sorted(self.data_root.glob(pattern)):
                yield task, path

    def _parse_identifiers(self, csv_path: Path, df: pd.DataFrame) -> ParsedIdentifiers:
        # Prefer dataframe values (they preserve floats when applicable)
        subject = self._extract_subject(df)
        session = self._extract_session(df)

        if subject is None or session is None:
            match = self.FILENAME_PATTERN.search(csv_path.name)
            if match:
                if subject is None:
                    subject = match.group("subject")
                if session is None:
                    session = self._coerce_session(match.group("session"))

        if subject is None:
            subject = csv_path.parent.parent.name  # fallback to folder name

        return ParsedIdentifiers(str(subject), session)

    @staticmethod
    def _extract_subject(df: pd.DataFrame) -> Optional[object]:
        if "subject_id" in df.columns:
            series = df["subject_id"].dropna()
            if not series.empty:
                return series.iloc[0]
        return None

    @staticmethod
    def _extract_session(df: pd.DataFrame) -> Optional[object]:
        for column in ("session_number", "session"):
            if column in df.columns:
                series = df[column].dropna()
                if not series.empty:
                    return series.iloc[0]
        return None

    @staticmethod
    def _coerce_session(value: str) -> object:
        try:
            if "." in value:
                return float(value)
            return int(value)
        except ValueError:
            return value

    @staticmethod
    def _normalize_correct_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        return df
    
    

    def _test_trials(self, df: pd.DataFrame, domain: str, task: str) -> pd.DataFrame:
        """Test trials of one file; empty, with a message, if it cannot be scored."""
        try:
            return self._qc_utils.get_test_trials(df, domain)
        except ValueError as err:
            # The nightly log is public: no file name, because it holds the participant ID
            print(f"WARNING: one {task} file is not scored: {err}")
            return df.iloc[0:0]

    def _rt_and_counts(self, scored: pd.DataFrame, task: str, cond_col: str):
        """Mean RT, scored trials and correct trials, each as {condition: value}."""
        timed = scored
        if task in scoring_rules.RT_CORRECT_TRIALS_ONLY:
            timed = scored[scored["correct"] == 1]
        rt_by = self._qc_utils.get_avg_rt(
            timed,
            rt_column_name="response_time",
            conditon_column_name=cond_col,
        )
        n_correct_by = self._qc_utils.get_count_correct(
            scored,
            block_cond_column_name=cond_col,
            acc_column_name="correct",
            correct_symbol=1,
        )
        n_trials_by = scored.groupby(cond_col).size().to_dict()
        return rt_by, n_trials_by, n_correct_by

    # ----------------------------------------------------------- domain builds
    def _build_cc_master(self) -> pd.DataFrame:
        records: List[Dict[str, object]] = []
        tasks = self.CC_TASKS

        for task, csv_path in self._iter_task_files(tasks):
            df = pd.read_csv(csv_path)
            if df.empty:
                continue

            identifiers = self._parse_identifiers(csv_path, df)
            cond_col = "condition" if task in {"AF", "NF", "NNB", "VNB"} else "block_cond"
            if cond_col not in df.columns:
                continue

            df = self._normalize_correct_column(df, "correct")
            df = self._test_trials(df, "cc", task)
            # n-back rows that start a block have no correct value and are not scored
            df = df[df["correct"].isin([0, 1])]
            if df.empty:
                continue

            acc_by = self._qc_utils.get_acc_by_block_cond(
                df,
                block_cond_column_name=cond_col,
                acc_column_name="correct",
                correct_symbol=1,
                incorrect_symbol=0,
            )
            rt_by, n_trials_by, n_correct_by = self._rt_and_counts(df, task, cond_col)

            for cond in sorted(acc_by, key=str):
                records.append(
                    {
                        "task": task,
                        "subject_id": identifiers.subject_id,
                        "session": identifiers.session,
                        "condition": cond,
                        "accuracy": float(acc_by[cond]),
                        "mean_rt": float(rt_by.get(cond, float("nan"))),
                        "n_trials": int(n_trials_by[cond]),
                        "n_correct": int(n_correct_by[cond]),
                    }
                )

        df = pd.DataFrame(
            records,
            columns=[
                "task",
                "subject_id",
                "session",
                "condition",
                "accuracy",
                "mean_rt",
                "n_trials",
                "n_correct",
            ],
        )
        if not df.empty:
            df = df.sort_values(["task", "subject_id", "session", "condition"]).reset_index(
                drop=True
            )
        return df
    
    def _build_ts_master(self) -> pd.DataFrame:
        records: List[Dict[str, object]] = []
        tasks = self.TS_TASKS  # {"ATS", "NTS"}

        # only scan intervention cache
        roots = [
            self.data_root / "int" / "UI",
            self.data_root / "obs" / "UI",
        ]

        for root in roots:
            for task in sorted(tasks):
                pattern = f"**/{task}/data/*.csv"
                for csv_path in sorted(root.glob(pattern)):
                    df = pd.read_csv(csv_path)
                    if df.empty:
                        continue

                    identifiers = self._parse_identifiers(csv_path, df)

                    switch_cost = self._qc_utils.get_switching_cost(
                        df,
                        correct_only=True,      # keep if that’s your convention
                        test_block_value="test" # keep if that’s your convention
                    )

                    mixing_cost = self._qc_utils.get_mixing_cost(
                        df,
                        correct_only=True,
                        test_block_value="test"
                    )

                    records.append({
                        "task": task,
                        "subject_id": identifiers.subject_id,
                        "session": identifiers.session,
                        "switch_cost": switch_cost,
                        "mixing_cost": mixing_cost,
                    })

        out = pd.DataFrame(
            records,
            columns=["task", "subject_id", "session", "switch_cost", "mixing_cost"],
        )
        if not out.empty:
            out = out.sort_values(["task", "subject_id", "session"]).reset_index(drop=True)
        return out

    def _build_mem_master(self) -> pd.DataFrame:
        records: List[Dict[str, object]] = []
        tasks = self.MEM_TASKS

        for task, csv_path in self._iter_task_files(tasks):
            df = pd.read_csv(csv_path)
            if df.empty:
                continue

            identifiers = self._parse_identifiers(csv_path, df)
            if "block_c" not in df.columns:
                continue

            df = self._normalize_correct_column(df, "correct")
            df = self._test_trials(df, "mem", task)
            df = df[df["correct"].isin([0, 1])]
            if df.empty:
                continue

            acc_by = self._qc_utils.get_acc_by_block_cond(
                df,
                block_cond_column_name="block_c",
                acc_column_name="correct",
                correct_symbol=1,
                incorrect_symbol=0,
            )
            rt_by, n_trials_by, n_correct_by = self._rt_and_counts(df, task, "block_c")

            for cond in sorted(acc_by, key=str):
                records.append(
                    {
                        "task": task,
                        "subject_id": identifiers.subject_id,
                        "session": identifiers.session,
                        "condition": cond,
                        "count_correct": int(n_correct_by[cond]),
                        "mean_rt": float(rt_by.get(cond, float("nan"))),
                        "accuracy": float(acc_by[cond]),
                        "n_trials": int(n_trials_by[cond]),
                        "n_correct": int(n_correct_by[cond]),
                    }
                )

        df = pd.DataFrame(
            records,
            columns=[
                "task",
                "subject_id",
                "session",
                "condition",
                "count_correct",
                "mean_rt",
                "accuracy",
                "n_trials",
                "n_correct",
            ],
        )
        if not df.empty:
            df = df.sort_values(["task", "subject_id", "session", "condition"]).reset_index(
                drop=True
            )
        return df

    def _build_ps_master(self) -> pd.DataFrame:
        records: List[Dict[str, object]] = []
        tasks = self.PS_TASKS

        for task, csv_path in self._iter_task_files(tasks):
            df = pd.read_csv(csv_path)
            if df.empty:
                continue

            identifiers = self._parse_identifiers(csv_path, df)
            if "block_c" not in df.columns:
                continue

            df = self._normalize_correct_column(df, "correct")
            df = self._test_trials(df, "ps", task)
            if df.empty:
                continue

            ct_by = self._qc_utils.get_count_correct(
                df,
                block_cond_column_name="block_c",
                acc_column_name="correct",
                correct_symbol=1,
            )

            for cond, count in ct_by.items():
                records.append(
                    {
                        "task": task,
                        "subject_id": identifiers.subject_id,
                        "session": identifiers.session,
                        "condition": cond,
                        "count_correct": int(count),
                    }
                )

        df = pd.DataFrame(
            records,
            columns=[
                "task",
                "subject_id",
                "session",
                "condition",
                "count_correct",
            ],
        )
        if not df.empty:
            df = df.sort_values(["task", "subject_id", "session", "condition"]).reset_index(
                drop=True
            )
        return df

    def _build_wl_master(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        rows: Dict[Tuple[str, object], Dict[str, object]] = {}
        blocks_reached: Dict[Tuple[Tuple[str, object], str], int] = {}

        for task, csv_path in self._iter_task_files(self.WL_TASKS):
            df = pd.read_csv(csv_path)
            if df.empty:
                continue
            df = self._prepare_wl_dataframe(df)

            identifiers = self._parse_identifiers(csv_path, df)
            version = self._extract_version(df)

            wl_qc = WL_QC()
            if task == "WL":
                df_all, _ = wl_qc.wl_qc(df, version)
                scores, repeats = wl_qc.wl_count_correct(df_all), wl_qc.wl_count_repeats(df_all)
            else:
                df_all, _ = wl_qc.dwl_qc(df, version)
                scores, repeats = wl_qc.dwl_count_correct(df_all), wl_qc.dwl_count_repeats(df_all)

            key = (identifiers.subject_id, identifiers.session)
            # Two files for one session: a stopped attempt never replaces, or
            # mixes with, an attempt that reached more blocks.
            blocks_run = self._wl_blocks_run(df)
            if len(blocks_run) < blocks_reached.get((key, task), 0):
                continue
            blocks_reached[(key, task)] = len(blocks_run)

            upd = {"task": task}
            for block in blocks_run:
                column = block.replace("learn_", "block_")
                upd[column] = scores.iloc[0][block]
                upd[f"{column}_repeats"] = repeats.iloc[0][block]

            rows.setdefault(
                key,
                {
                    "subject_id": identifiers.subject_id,
                    "session": identifiers.session,
                    "task": None,
                    # NA (not 0) when the WL or DWL source file is missing, or
                    # when the session stopped before the block
                    **{col: pd.NA for col in WL_SCORE_COLUMNS + WL_REPEAT_COLUMNS},
                },
            )

            rows[key].update(upd)

        count_columns = WL_SCORE_COLUMNS + WL_REPEAT_COLUMNS
        ordered_columns = ["task", "subject_id", "session"] + count_columns

        if rows:
            wide = pd.DataFrame(rows.values())
            wide = wide[ordered_columns]
            wide[count_columns] = wide[count_columns].astype("Int64")
            wide = wide.sort_values(["subject_id", "session"]).reset_index(drop=True)
        else:
            wide = pd.DataFrame(columns=ordered_columns)

        flat = wide.copy()
        return wide, flat

    @staticmethod
    def _wl_blocks_run(df: pd.DataFrame) -> List[str]:
        """Blocks the session reached, as labeled by WL_QC (``learn_1``, ``immediate``, ...)."""
        names = {"distr": "distraction", "immed": "immediate", "delay": "delay"}
        blocks = [name for label, name in names.items() if (df["condition"] == label).any()]
        learning = df[df["condition"] == "learn"]
        if not learning.empty:
            blocks += [f"learn_{int(block)}" for block in learning["block_c"].dropna().unique()]
        return blocks

    @staticmethod
    def _extract_version(df: pd.DataFrame) -> Optional[object]:
        for column in ("task_vers", "version"):
            if column in df.columns:
                series = df[column].dropna()
                if not series.empty:
                    return series.iloc[0]
        return None

    @staticmethod
    def _prepare_wl_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()
        for column in ("response", "multichar_response"):
            if column in cleaned.columns:
                cleaned[column] = cleaned[column].fillna("").astype(str)
        return cleaned
