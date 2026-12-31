"""
The word lists of the WL and DWL tasks.

Per version: the study list (learning blocks, immediate and delayed recall),
then the distractor list. Every list has 15 words. The words were checked
against what participants typed, not against the task files on JATOS. The
order within a list is not verified; scoring does not use it.
"""

WORD_LISTS = {
    "A": (
        ["book", "flower", "train", "rug", "meadow", "harp", "salt", "finger",
         "apple", "chimney", "log", "button", "key", "gold", "rattle"],
        ["bowl", "dawn", "judge", "grant", "insect", "plane", "county", "pool",
         "seed", "sheep", "meal", "coat", "bottle", "peach", "chair"],
    ),
    "B": (
        ["street", "grass", "door", "arm", "star", "wife", "window", "city",
         "pupil", "cabin", "lake", "pipe", "skin", "fire", "clock"],
        ["baby", "ocean", "palace", "lip", "bar", "dress", "steam", "coin",
         "rock", "army", "building", "friend", "storm", "village", "cell"],
    ),
    "C": (
        ["tower", "wheat", "queen", "sugar", "home", "boy", "doctor", "camp",
         "flag", "letter", "corn", "nail", "cattle", "shore", "body"],
        ["sky", "dollar", "valley", "butter", "hall", "diamond", "winter", "mother",
         "christmas", "meat", "forest", "tool", "plant", "money", "hotel"],
    ),
}


def lists_for_version(version):
    """Return (study list, distractor list) for version 'A', 'B' or 'C'."""
    if version not in WORD_LISTS:
        raise ValueError("Invalid version. Please choose 'A', 'B', or 'C'.")
    return WORD_LISTS[version]
