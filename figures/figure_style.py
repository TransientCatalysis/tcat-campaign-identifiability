"""Typography at the manuscript's final 6.5-inch figure width."""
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
