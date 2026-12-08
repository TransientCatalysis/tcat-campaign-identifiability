"""Render the 500 K coverage sweep (Fig. crossover) from the campaign results.

Run from a campaign checkout:
    python figures/build_crossover_tcat.py . results/figures/coverage_crossover_tcat.pdf
Reads results/coverage_crossover_v3.json (pipeline/coverage_crossover.py) and checks its input
hash. Adapted from the Overleaf scripts/plot_crossover.py (c3b6d05) without changes to the look.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from figure_style import WIDTH, apply_style
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

INPUT = "results/coverage_crossover_v3.json"
SHA256 = "7ce7b1eff896117099bac6c5337218fab33a4b848c8be76dd409142ace6c342d"


def read(campaign):
    raw = (Path(campaign) / INPUT).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"Unexpected digest for {INPUT}")
    return json.loads(raw)


def draw(d, out, preview=None):
    p = np.asarray(d["p_CO"])
    theta = np.asarray(d["theta_CO"])
    # The source divides the finite coverage change by its 0.001 eV perturbation.
    slope = np.abs(d["dtheta_dEa2"])
    lean = np.argmin(abs(p - .03))
    assert np.isclose(p[np.argmax(slope)], d["p_at_max_abs_sens"])
    assert np.isclose(theta[lean], d["theta_near_0.03"])
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), layout="constrained")
    for ax, y, title, label in zip(axes, (theta, slope),
            ("(a) CO coverage", "(b) Sensitivity to the R2 barrier"),
            (r"CO* site fraction", r"$|\Delta\theta_{\rm CO}/\Delta E_{a,2}|$ (eV$^{-1}$)")):
        ax.semilogx(p, y, color="#28647e")
        ax.plot(p[[lean, -1]], y[[lean, -1]], "o", color="#a44d2b", ms=4)
        ax.set(xlabel="CO partial pressure (bar)", ylabel=label, title=title)
        ax.set_xticks([.003, .01, .03, .1, .5], ["0.003", "0.01", "0.03", "0.1", "0.5"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="y", linewidth=.5, color="#dce0df")
    axes[1].set_yscale("log")
    fig.savefig(out, metadata={"Title": "CO coverage crossover at 500 K", "CreationDate": None})
    if preview is not None:
        fig.savefig(preview, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    draw(read(args.campaign), args.destination)
