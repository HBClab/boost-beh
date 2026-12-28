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

# Whether a word that is entered again in the same word-list block adds a
# point each time (issue #284). Repeats always have their own columns.
# DEFAULT, not confirmed: a word counts once per block.
WL_REPEATS_ADD_POINTS = False

# Whether a word counts when time ran out before Enter was pressed.
# DEFAULT, not confirmed: it does not, in any word-list block.
WL_UNSUBMITTED_WORDS_COUNT = False
