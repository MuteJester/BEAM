"""Where the profile's input data is.

The profile times BEAM on real repertoires, which are not part of the
repository, so the scripts take their location from the environment instead of
assuming one. `BEAM_PROFILE_DATA` names a folder laid out as README.md
describes.
"""
import os
import sys

VARIABLE = "BEAM_PROFILE_DATA"

#: Inside that folder.
DONORS = "10x_vdj"
RELEASE = "release_20260812_censored"
CORPUS = os.path.join(RELEASE, "tcrb_human_cdr3_abundance_productive_maxlen27_censored.parquet")
REPERTOIRES = os.path.join(RELEASE, "tcrb_human_repertoires_20260812.tsv")


def path(relative):
    """`relative` inside the data folder, or exit saying what to set."""
    root = os.environ.get(VARIABLE)
    if not root:
        sys.exit(f"set {VARIABLE} to the folder holding the profile's input data "
                 f"(it needs {relative}); see tools/runtime_profile/README.md")
    full = os.path.join(root, relative)
    if not os.path.exists(full):
        sys.exit(f"{VARIABLE} is {root!r}, which has no {relative}")
    return full
