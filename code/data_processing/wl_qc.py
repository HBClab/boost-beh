import pandas as pd
from data_processing import scoring_rules
from data_processing.utils import (
    WL_UTILS, DWL_UTILS, WL_QC_MEAN_SIMILARITY_MIN,
)

WL_BLOCKS = [
    'learn_1', 'learn_2', 'learn_3', 'learn_4', 'learn_5', 'distraction', 'immediate',
]
DWL_BLOCKS = ['delay']


class WL_QC:

    def __init__(self, WL=True):

        self.WL = WL
        self.CATEGORY = 1

    def wl_qc(self, submission, version):
        """

        calls WL_UTILS to get df_all

        parses df_all to categorize

        """
        df = submission

        wl_instance = WL_UTILS()
        df_all, self.CATEGORY = wl_instance.main(df, version)

        if self.CATEGORY == 3:
            return df_all, self.CATEGORY
        # Assuming df_all is the DataFrame and self.CATEGORY exists in the class context

        if self._low_phase_similarity(df_all, 'immediate'):
            self.CATEGORY = 2


        return df_all, self.CATEGORY

    def dwl_qc(self, submission, version):
        """

        Calls DWL_UTILS to return master df

        parses df to categorize

        """
        df = submission

        dwl_instance = DWL_UTILS()
        df_all, self.CATEGORY = dwl_instance.main(df, version)

        if self.CATEGORY == 3:
            return df_all, self.CATEGORY
        # Assuming df_all is the DataFrame and self.CATEGORY exists in the class context

        if self._low_phase_similarity(df_all, 'delay'):
            self.CATEGORY = 2

        return df_all, self.CATEGORY

    @staticmethod
    def _low_phase_similarity(df_all, block):
        """True when mean similarity across all entries in ``block`` is below
        WL_QC_MEAN_SIMILARITY_MIN (0-100 scale). Empty phases are not
        flagged."""
        phase = pd.to_numeric(
            df_all.loc[df_all['block'] == block, 'ratio'], errors='coerce'
        ).dropna()
        return (not phase.empty) and phase.mean() < WL_QC_MEAN_SIMILARITY_MIN

    @staticmethod
    def _count_by_block(rows, wanted):
        """Rows per block label, as a one-row DataFrame with the columns ``wanted``."""
        # learning blocks are numbers: learn_1..learn_5; other labels stay as they are
        labels = rows['block'].map(lambda b: f"learn_{int(b)}" if str(b).isdigit() else str(b))
        return labels.value_counts().reindex(wanted, fill_value=0).to_frame().T

    @staticmethod
    def _correct_and_repeats(df_all):
        """Entries that match a list word, and those that repeat one in the same block."""
        correct = pd.to_numeric(df_all['correct'], errors='coerce') == 1
        repeat = correct & (pd.to_numeric(df_all['repeat'], errors='coerce') == 1)
        scored = correct if scoring_rules.WL_REPEATS_ADD_POINTS else correct & ~repeat
        return df_all[scored], df_all[repeat]

    @classmethod
    def wl_count_correct(cls, df_all):
        """Score per block: list words recalled (see scoring_rules for repeats)."""
        return cls._count_by_block(cls._correct_and_repeats(df_all)[0], WL_BLOCKS)

    @classmethod
    def wl_count_repeats(cls, df_all):
        """List words entered again in the same block, per block."""
        return cls._count_by_block(cls._correct_and_repeats(df_all)[1], WL_BLOCKS)

    @classmethod
    def dwl_count_correct(cls, df_all):
        return cls._count_by_block(cls._correct_and_repeats(df_all)[0], DWL_BLOCKS)

    @classmethod
    def dwl_count_repeats(cls, df_all):
        return cls._count_by_block(cls._correct_and_repeats(df_all)[1], DWL_BLOCKS)
