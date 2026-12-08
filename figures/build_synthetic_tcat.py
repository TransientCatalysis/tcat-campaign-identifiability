"""Render the four regenerated CO-oxidation panels (Fig. synthetic_v2) from the campaign store.

Run from a campaign checkout with an output PDF path:
    python figures/build_synthetic_tcat.py . results/figures/synthetic_data_panels_tcat.pdf

Adapted from the Overleaf scripts/make_figure3.py (c3b6d05). That script read
results/coox_data_v3.json through `git show 9d4581b:...`; this one reads the working file
and checks the same SHA-256. The dense E4 curve only refines the drawing abscissae: it is
recomputed with tcat_ident.coox at the generating kinetics and checked against the stored
means at the sampled loadings.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from figure_style import WIDTH, apply_style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
import numpy as np  # noqa: E402

INPUTS = {"results/coox_data_v3.json": "157e5b9e10cf9d855a0fe77bca5a9c62d55b9ef5347cc32a767edcaca05db0c1"}
GASES = ("CO", r"O$_2$", r"CO$_2$")
GAS_COLORS = ("#2466a5", "#aa4d04", "#18714e")
GAS_MARKS = ("o", "^", "s")
GAS_STYLES = ("-", "--", "-.")


def read(campaign, name="results/coox_data_v3.json"):
    raw = (Path(campaign) / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUTS[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    return json.loads(raw)


def e4_curve(campaign, block):
    sys.path.insert(0, str(Path(campaign).resolve() / "src"))
    from tcat_ident import coox
    weights = np.unique(np.r_[np.linspace(0.25, 4, 376), np.linspace(3.4, 3.46, 601), np.asarray(block["W"])])
    gas = coox.pfr(*coox.truth_params(550.0), 550.0, weights)
    selected = gas[np.searchsorted(weights, block["W"])]
    np.testing.assert_allclose(selected, block["y_true"], rtol=0, atol=2e-8)
    return weights, gas


def draw_gas(ax, block, channel, curve=None):
    weights = np.asarray(block["W"])
    truth = np.asarray(block["y_true"])
    curve_w, curve_y = (weights, truth) if curve is None else curve
    color = GAS_COLORS[channel]
    ax.plot(curve_w, curve_y[:, channel], ls=GAS_STYLES[channel], color=color, lw=1.35)
    ax.errorbar(weights, np.asarray(block["y_meas"])[:, channel], yerr=np.asarray(block["sigma"])[:, channel],
                color=color, fmt=GAS_MARKS[channel], ms=3.15, elinewidth=0.65, capsize=1.55, zorder=4)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.7, "axes.titlesize": 9,
        "axes.titleweight": "medium", "axes.labelsize": 8.8, "axes.linewidth": 0.7,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#dddddd",
        "grid.linewidth": 0.55, "grid.alpha": 0.72, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "pdf.fonttype": 42,
    })


def draw(data, dense, out, preview=None):
    e1, e2, e4, e9 = (data[k] for k in ("E1", "E2", "E4", "E9"))
    style()
    apply_style()
    figure, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(WIDTH, 4.6))
    figure.subplots_adjust(left=0.096, right=0.895, top=0.855, bottom=0.108, hspace=0.56, wspace=0.40)
    for axis, label in zip((a, b, c, d), ("(a) Gas, 500 K", "(b) Gas, 450 K",
                                          "(c) Gas, 550 K (near the front)", "(d) Steady CO* band")):
        axis.set_title(label, loc="left", pad=6)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=3)
    for axis in (a, b, c):
        axis.set_xlabel("Catalyst loading (g)")
    for axis in (a, c):
        axis.set_ylabel("Mole fraction")

    for channel in range(3):
        draw_gas(a, e1, channel)
        draw_gas(c, e4, channel, dense)
    a.set_xscale("symlog", linthresh=1)
    a.set_xlim(-0.10, 118)
    a.xaxis.set_major_locator(ticker.FixedLocator([0, 1, 10, 100]))
    a.xaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    c.set_xlim(0.11, 4.14)
    c.xaxis.set_major_locator(ticker.FixedLocator([0.25, 1, 2, 3, 4]))
    for axis in (a, c):
        axis.set_ylim(-0.029, 0.72)
        axis.yaxis.set_major_locator(ticker.MultipleLocator(0.2))

    for channel in (0, 1):
        draw_gas(b, e2, channel)
    b.set_xscale("log")
    b.set_xlim(0.79, 125)
    b.set_ylabel(r"CO, O$_2$ mole fraction")
    b.yaxis.set_major_locator(ticker.MaxNLocator(4))
    right = b.twinx()
    draw_gas(right, e2, 2)
    right.set_ylabel(r"CO$_2$ mole fraction", color=GAS_COLORS[2])
    right.tick_params(axis="y", colors=GAS_COLORS[2], length=3)
    right.yaxis.set_major_locator(ticker.MaxNLocator(4))
    right.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    right.spines[["top", "left", "bottom"]].set_visible(False)
    right.spines["right"].set_color(GAS_COLORS[2])
    right.grid(False)

    for key, color, marker, linestyle in (("450", "#705095", "o", "-"), ("500", "#a44454", "s", "--")):
        block = e9[key]
        d.plot(block["y_CO"], block["A_true"], color=color, ls=linestyle, lw=1.35)
        d.errorbar(block["y_CO"], block["A_meas"], yerr=block["sigma"], color=color, fmt=marker, ms=3.2,
                   elinewidth=0.65, capsize=1.45, label=f"{key} K", zorder=4)
    d.set_xlabel("Feed CO mole fraction")
    d.set_ylabel("CO* band amplitude")
    d.set_xlim(-0.005, 0.525)
    d.xaxis.set_major_locator(ticker.MultipleLocator(0.1))
    d.yaxis.set_major_locator(ticker.MaxNLocator(4))
    d.legend(loc="lower right", frameon=False, ncol=2, fontsize=8, columnspacing=0.7, handletextpad=0.2,
             borderpad=0.35)

    handles = [Line2D([], [], color=color, ls=ls, marker=marker, ms=3.2, label=name, lw=1.45)
               for color, ls, marker, name in zip(GAS_COLORS, GAS_STYLES, GAS_MARKS, GASES)]
    figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.50, 0.971),
                  handlelength=2.4, columnspacing=2.2)
    figure.savefig(out, metadata={"Title": "Synthetic CO oxidation campaigns and regenerated 550 K E4",
                                  "Subject": "TCAT E1/E2/E4/E9, results/coox_data_v3.json", "CreationDate": None})
    if preview is not None:
        figure.savefig(preview, dpi=165)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = read(args.campaign)
    draw(data, e4_curve(args.campaign, data["E4"]), args.output)


if __name__ == "__main__":
    main()
