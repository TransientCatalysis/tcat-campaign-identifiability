"""Compare archived and regenerated RWGS product channels (Fig. rwgs_reconciled).

Run from a campaign checkout with an output PDF path:
    python figures/build_rwgs_capacities_tcat.py . results/figures/rwgs_capacity_comparison_tcat.pdf

Adapted from the Overleaf scripts/plot_rwgs_capacities.py (c3b6d05). Same inputs and SHA-256
pins (frozen/rwgs_reconciled_data_v2.json, results/rwgs_data_v3.json), same validation of the
reapplied noise draws, same look. `conversions()` is exposed so a notebook can report the
20 g conversions it asserts.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from figure_style import WIDTH, apply_style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402

SOURCES = {
    "frozen/rwgs_reconciled_data_v2.json": "a318ef72df9fd6d0ebd327bc14b09b2dd5182b2a83a607529d1e7e625d350bd3",
    "results/rwgs_data_v3.json": "107acf102012ec244343e12489b63c9c1aa30008a69ed66a1a1e9dabf445f98f",
}
TEMPERATURES = (700, 730, 750, 780, 800)
LINE_STYLES = ("-", "--", ":", "-.", (0, (5, 1.5, 1, 1.5, 1, 1.5)))
COLORS = ("#164765", "#1d7767", "#594077", "#a55024", "#614b0c")
CHANNEL_MARKERS = ("o", "x")
CHANNEL_LABELS = ("CO observations", r"H$_2$O observations")


def load(campaign):
    out = []
    for rel, digest in SOURCES.items():
        raw = (Path(campaign) / rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{rel} does not match its pinned SHA-256")
        out.append(json.loads(raw))
    return out


def conversions(experiment):
    """CO2 conversion (%) at the last loading (20 g), equimolar feed, per temperature."""
    return [100 * (1 - np.asarray(experiment["per_T"][str(T)]["y_true"])[-1, 0] / .5) for T in TEMPERATURES]


def validate(archive, fixed):
    np.testing.assert_array_equal(archive["W"], fixed["W"])
    np.testing.assert_allclose(archive["W"], np.geomspace(.1, 20, 10), rtol=2e-15, atol=0)
    expected = ["CO2_g", "H2_g", "CO_g", "H2O_g"]
    assert archive["species_gas"] == fixed["species_gas"] == expected
    assert list(archive["per_T"]) == list(fixed["per_T"]) == list(map(str, TEMPERATURES))
    for experiment in (archive, fixed):
        for T in TEMPERATURES:
            block = experiment["per_T"][str(T)]
            truth, obs, sigma = (np.asarray(block[k]) for k in ("y_true", "y_obs", "sigma"))
            assert truth.shape == obs.shape == sigma.shape == (10, 4)
            assert np.all(np.isfinite(obs)) and np.all(sigma > 0)
            np.testing.assert_allclose(truth[:, 2], truth[:, 3], rtol=0, atol=2e-15)
    for T in TEMPERATURES:
        old, new = [e["per_T"][str(T)] for e in (archive, fixed)]
        draws = (np.asarray(old["y_obs"]) - old["y_true"]) / old["sigma"]
        np.testing.assert_allclose(new["y_obs"], new["y_true"] + np.asarray(new["sigma"]) * draws, rtol=0, atol=3e-16)


def plot(archive, fixed, output, preview=None, single=False):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
        "mathtext.fontset": "dejavusans", "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#27343c",
        "xtick.color": "#27343c", "ytick.color": "#27343c",
    })
    apply_style()
    if single:  # paper (SI): the equal-inventory data only
        fig, ax0 = plt.subplots(1, 1, figsize=(.62 * WIDTH, 3.05))
        fig.subplots_adjust(left=.17, right=.84, bottom=.235, top=.85)
        axes = [ax0]
        panels = ((fixed, ""),)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.05), sharex=True, sharey=True)
        fig.subplots_adjust(left=.105, right=.917, bottom=.235, top=.798, wspace=.29)
        panels = ((archive, "(a) Archived inlet-inferred sites"), (fixed, "(b) Regenerated equal site split"))
    for ax, (experiment, title) in zip(axes, panels):
        loadings = np.asarray(experiment["W"])
        for T, color, ls in zip(TEMPERATURES, COLORS, LINE_STYLES):
            block = experiment["per_T"][str(T)]
            truth = np.asarray(block["y_true"])
            ax.plot(loadings, truth[:, 2], color=color, ls=ls, linewidth=1.35, zorder=2)
            dy = {780: -2.5, 800: 3.0}.get(T, 0)
            ax.annotate(f"{T} K", (loadings[-1], truth[-1, 2]), xytext=(7, dy), textcoords="offset points",
                        ha="left", va="center", fontsize=8, color="#263238",
                        arrowprops=dict(arrowstyle="-", color=color, lw=.7, shrinkA=1, shrinkB=2))
            for j, marker in enumerate(CHANNEL_MARKERS, start=2):
                ax.errorbar(loadings, np.asarray(block["y_obs"])[:, j], yerr=np.asarray(block["sigma"])[:, j],
                            fmt=marker, color=color, markerfacecolor="white", markersize=2.65,
                            markeredgewidth=.58, elinewidth=.43, capsize=0, alpha=.83, zorder=3)
        ax.set_title(title, loc="left", fontsize=10, fontweight="medium", pad=5)
        ax.set_xscale("log")
        ax.set_xlim(.088, 22.7)
        ax.set_ylim(-.004, .202)
        ax.xaxis.set_major_locator(FixedLocator([.1, .3, 1, 3, 10, 20]))
        ax.set_xticklabels(["0.1", "0.3", "1", "3", "10", "20"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="both", which="major", width=.65, length=3, pad=3)
        ax.tick_params(axis="x", which="minor", length=1.5, width=.4)
        ax.set_yticks([0, .05, .10, .15, .20])
        ax.set_yticklabels(["0", "0.05", "0.10", "0.15", "0.20"])
        ax.grid(axis="y", color="#dee4e7", linewidth=.53)
        for spine in ax.spines.values():
            spine.set_color("#78858d")
            spine.set_linewidth(.62)
    axes[0].set_ylabel("Product mole fraction")
    fig.supxlabel("Catalyst loading (g)", x=.505 if single else .551, y=.092, fontsize=8.9, color="#27343c")
    keys = [Line2D([0], [0], color="#27343c", marker=m, markerfacecolor="white", linestyle="none",
                   markersize=3.5, markeredgewidth=.75, label=label)
            for m, label in zip(CHANNEL_MARKERS, CHANNEL_LABELS)]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(.505 if single else .542, .990 if single else .980), frameon=False, ncol=2,
               handlelength=1.3, handletextpad=.45, columnspacing=1.15)
    fig.savefig(output, metadata={"Title": "RWGS product observations under two site-capacity conventions",
                                  "Subject": "TCAT identifiability campaign", "CreationDate": None})
    if preview is not None:
        fig.savefig(preview, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--single", action="store_true", help="equal-inventory panel only (paper SI figure)")
    args = parser.parse_args()
    archive, fixed = load(args.campaign)
    validate(archive, fixed)
    np.testing.assert_array_equal(np.rint(conversions(archive)), [12, 22, 28, 34, 36])
    np.testing.assert_array_equal(np.rint(conversions(fixed)), [11, 18, 24, 31, 34])
    plot(archive, fixed, args.output, single=args.single)


if __name__ == "__main__":
    main()
