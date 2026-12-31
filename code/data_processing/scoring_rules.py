"""
Scoring choices the study team can change.

A value marked DEFAULT stands in for an answer the study team has not given
yet. Change it here only: the masters read it from this module. Then rebuild
``meta/`` and update ``docs/data_dictionary.md``.
"""

# Tasks whose mean RT uses correct test trials only (issue #283). Any other
# CC or MEM task uses every scored test trial, right or wrong.
# The study documents ask for correct trials for flanker and task switching.
_RT_CORRECT_CONFIRMED = {"AF", "NF", "ATS", "NTS"}
# DEFAULT, not confirmed: the n-back tasks, FN and SM follow the same rule.
_RT_CORRECT_DEFAULT = {"NNB", "VNB", "FN", "SM"}
RT_CORRECT_TRIALS_ONLY = frozenset(_RT_CORRECT_CONFIRMED | _RT_CORRECT_DEFAULT)
