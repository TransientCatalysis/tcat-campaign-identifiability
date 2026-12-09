"""Typography at the manuscript's final 6.5-inch figure width."""
import hashlib
import os
import warnings

import matplotlib as mpl

WIDTH = 6.5


def apply_style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "axes.titlelocation": "left", "axes.titleweight": "medium",
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "legend.frameon": False, "pdf.fonttype": 42,
        "savefig.bbox": None,
    })


def check_pin(raw: bytes, expected: str, name: str) -> None:
    """Fail if `raw` is not the pinned input, unless TCAT_ALLOW_REPIN=1.

    The pins tie each figure to the committed result it was drawn from. After rerunning a
    pipeline stage, set TCAT_ALLOW_REPIN=1 to draw from the regenerated file (the mismatch is
    then a warning), or replace the pinned digest with `sha256sum <file>`.
    """
    got = hashlib.sha256(raw).hexdigest()
    if got == expected:
        return
    msg = f"{name}: SHA-256 {got} differs from the pinned {expected}"
    if os.environ.get("TCAT_ALLOW_REPIN") == "1":
        warnings.warn(msg + " (TCAT_ALLOW_REPIN=1: using it anyway)", stacklevel=2)
        return
    raise ValueError(msg + ". After rerunning a pipeline stage, set TCAT_ALLOW_REPIN=1 or update the pin.")
