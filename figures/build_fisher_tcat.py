"""Plot the CO-oxidation Fisher matrix (Fig. identifiability) from the campaign results.

Run from a campaign checkout:
    python figures/build_fisher_tcat.py . results/figures/identifiability_hierarchy_tcat.pdf
Reads results/fim_coox_v3.json (pipeline/fim_coox.py) and checks its input hash. It does not
run the forward model. Adapted from the Overleaf scripts/plot_campaign_fisher.py (c3b6d05);
the only change is that the weak eigenvector weight printed in panel (c) is read from the data
instead of being typed into the script.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from figure_style import WIDTH, apply_style
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext
import numpy as np

INPUT = "results/fim_coox_v3.json"
SHA256 = "39dbad2c8e0b77a163f7c0f110c002eb5551ee85a4272f7ab6053c362afdd470"


def read(campaign):
    raw = (Path(campaign) / INPUT).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"Unexpected digest for {INPUT}")
    return json.loads(raw)


def sci(x):
    mant, exp = f"{x:.1e}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def draw(data, out, preview=None):
    matrix = np.array(data["FIM_sum"])
    values, vectors = np.linalg.eigh(matrix)
    np.testing.assert_allclose(values, data["eig_sum"], rtol=1e-8)
    scale = np.sqrt(np.diag(np.linalg.inv(matrix)))
    np.testing.assert_allclose(scale, data["sd_from_inverse"])
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), layout="constrained")
    for ax, numbers, labels, heading, unit in [
        (axes[0], values[::-1], ["Strong", "Weak"], "(a) Eigenvalues", r"Eigenvalue  (eV$^{-2}$)"),
        (axes[1], scale, [r"$E_{a,2}$", r"$E_{a,3}$"], "(b) Local scales", "Local scale  (eV)"),
    ]:
        ax.set_yscale("log")
        ax.scatter([0, 1], numbers, color=["#186077", "#a15424"], s=52, zorder=3)
        ax.set_xlim(-0.55, 1.55)
        ax.set_xticks([0, 1], labels)
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_ylabel(unit)
        ax.set_title(heading, loc="left")
        ax.grid(axis="y", color="#dddddd", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[2]
    weights = np.abs(vectors[:, ::-1])
    ax.pcolormesh(np.arange(3) - .5, np.arange(3) - .5, weights, cmap="Blues", vmin=0, vmax=1)
    ax.invert_yaxis()
    ax.set_title("(c) Direction weights", loc="left")
    ax.set_xticks([0, 1], ["Strong", "Weak"])
    ax.set_yticks([0, 1], [r"$E_{a,2}$", r"$E_{a,3}$"])
    for (i, j), weight in np.ndenumerate(weights):
        ax.text(j, i, "1.00" if weight > .99 else sci(weight),
                ha="center", va="center", color="white" if weight > .99 else "#233540", fontsize=8)
    fig.savefig(out, metadata={"Title": "Local Fisher information, CO oxidation", "CreationDate": None})
    if preview is not None:
        fig.savefig(preview, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    draw(read(args.campaign), args.destination)
