"""Plot the regenerated TCAT CO and RWGS activation-energy profiles (Fig. profile_v2).

Run from a campaign checkout with an output PDF path:
    python figures/build_profile_tcat.py . images/profile_likelihood_tcat.pdf
This script renders stored profile points and checks their input hashes. It does
not run the forward solvers or optimize nuisance parameters. Inputs come from
pipeline/profile_coox.py and pipeline/profile_rwgs.py (+ converge_rwgs_lower.py).
Adapted from the Overleaf scripts/build_profile_tcat.py, which plotted the archived
RWGS profile (frozen/results_pl_v2.json).
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from figure_style import WIDTH, apply_style
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np


INPUTS = {
    "results/coox_profile_v3.json": "58a1d74616d36c0aea88391a29cb2c2702076b0614d7a3a53951962ed1632caa",
    "results/rwgs_profile_v3.json": "dc36b29fcf7ecd8ec853d6ffae5c60a1f9b98d0bbf0457f66e132398409727d3",
}
CO_TRUTH = 0.75                    # Ea3, CO-oxidation truth (results_pl_v2 coox_profile.true_value)
RWGS_TRUTH = 0.9518044893100158    # Ea_R5, RWGS truth (results_pl_v2 rwgs_profile.true_value)
THRESHOLD = 3.84
GUIDE = "#8a612c"
TRUTH = "#626c72"
FLAG = "#b52832"
TEAL = "#067080"
PLUM = "#734394"
BLUE = "#225887"
RUST = "#ad582d"


def read(campaign, name):
    raw = (campaign / name).read_bytes()
    if INPUTS[name] != "PIN_AFTER_CONVERGE" and hashlib.sha256(raw).hexdigest() != INPUTS[name]:
        raise ValueError(f"Unexpected digest for {name}")
    return json.loads(raw)


def crossing(grid, delta, argmin, step):
    for i in range(argmin, len(grid) - 1 if step == 1 else 0, step):
        j = i + step
        if delta[i] <= THRESHOLD < delta[j]:
            return float(grid[i] + (THRESHOLD - delta[i]) * (grid[j] - grid[i]) / (delta[j] - delta[i]))
    return None


def co_profiles(data):
    grid = np.asarray(data["grid_Ea3"])
    np.testing.assert_allclose(grid, np.linspace(0.55, 0.95, 15), rtol=0, atol=1e-14)
    series = {}
    for name, profile in data["profiles"].items():
        objective = np.asarray(profile["obj"])
        assert objective.shape == grid.shape and np.isfinite(objective).all()
        i = int(np.argmin(objective))
        delta = objective - objective[i]
        ends = {"lo": crossing(grid, delta, i, -1), "hi": crossing(grid, delta, i, 1)}
        np.testing.assert_allclose(grid[i], profile["ci95"]["argmin"], rtol=0, atol=1e-14)
        for side, got in ends.items():
            expected = profile["ci95"][side]
            if expected is None:
                assert got is None
            else:
                np.testing.assert_allclose(got, expected, rtol=0, atol=1e-14)
        series[name] = dict(grid=grid, delta=delta, crossings=ends, grid_min_eV=float(grid[i]))
    return series


def rwgs_profiles(data):
    """One point per (Ea_R5, arm). `checked` is False where the nuisance fit stopped at its
    evaluation budget (TRF status 0); those points are upper bounds on the profile."""
    series = {}
    for arm, prior in [("no_prior", False), ("with_prior", True)]:
        rows = sorted((r for r in data["runs"] if r["prior"] is prior), key=lambda r: r["Ea_R5"])
        grid = np.asarray([r["Ea_R5"] for r in rows])
        assert len(set(grid)) == len(grid) == 22
        objective = np.asarray([r["obj"] for r in rows])
        assert np.isfinite(objective).all()
        i = int(np.argmin(objective))
        delta = objective - objective[i]
        ends = {"lo": crossing(grid, delta, i, -1), "hi": crossing(grid, delta, i, 1)}
        stored = data["ci95"][arm]
        np.testing.assert_allclose(grid[i], stored["argmin"], rtol=0, atol=1e-12)
        for side in ("lo", "hi"):
            np.testing.assert_allclose(ends[side], stored[side], rtol=0, atol=1e-12)
        series[arm] = dict(grid=grid, delta=delta, crossings=ends,
                           checked=np.asarray([r["status"] > 0 for r in rows]))
    return series


def format_axis(ax, truth, limits, yticks, xticks, label):
    ax.set_yscale("symlog", linthresh=1)
    ax.set(ylim=limits, xlabel=label, ylabel=r"$\Delta$ objective")
    ax.set_xticks(xticks)
    ax.set_yticks(yticks, [f"{y:,}" for y in yticks])
    ax.grid(axis="y", color="#e3e8e9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#778086")
    ax.tick_params(labelsize=8, colors="#263238", length=2.8)
    ax.axhline(THRESHOLD, color=GUIDE, linestyle=(0, (4, 2.5)), linewidth=0.95)
    ax.axvline(truth, color=TRUTH, linestyle=":", linewidth=0.95)


def plot_series(ax, series, *, color, marker, style, label, inset_crossing=False, filled=False):
    x, y = series["grid"], series["delta"]
    line_x, line_y = x, y
    if inset_crossing and series["crossings"]["hi"] is not None:
        upper = series["crossings"]["hi"]
        i = int(np.searchsorted(x, upper))
        line_x, line_y = np.insert(x, i, upper), np.insert(y, i, THRESHOLD)
    ax.plot(line_x, line_y, color=color, linestyle=style, linewidth=1.1, zorder=3)
    # Nested symbols preserve both evaluations if profiles coincide on the grid.
    size, face = (2.6, color) if filled else (4.6, "none")
    ax.plot(x, y, ls="none", marker=marker, ms=size, mfc=face, mec=color, mew=.78, zorder=4)
    return Line2D([], [], color=color, linestyle=style, marker=marker, ms=size,
                  mfc=face, mew=.78, linewidth=1.1, label=label)


def draw(co, rwgs, rwgs_truth, co_truth, out, preview):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "axes.labelsize": 8.7, "path.simplify": False, "pdf.fonttype": 42})
    apply_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 3.65))
    fig.subplots_adjust(left=.088, right=.978, top=.73, bottom=.24, wspace=.32)
    format_axis(left, co_truth, (-.20, 470), [0, 1, 10, 100], [.55, .65, .75, .85, .95],
                r"$E_{a,3}$ (eV)")
    format_axis(right, rwgs_truth, (-.20, 118000), [0, 1, 10, 1000, 100000], [.3, .6, .9, 1.2, 1.5],
                r"$E_{a,\mathrm{R5}}$ (eV)")
    left.set_xlim(.531, .969)
    right.set_xlim(.248, 1.652)
    left.set_title("(a) CO oxidation", loc="left", fontweight="medium", pad=34)
    right.set_title("(b) Reverse water–gas shift", loc="left", fontweight="medium", pad=34)

    co_key = []
    names = {"L3": "Gas", "L4": "Gas + IR"}
    kinds = {"squared": "", "censored": ", censored"}
    for level, color, symbol in [("L3", PLUM, "o"), ("L4", TEAL, "s")]:
        for kind, style in [("squared", "-"), ("censored", "--")]:
            co_key.append(plot_series(left, co[f"{level}_{kind}"], color=color, marker=symbol, style=style,
                                      label=names[level] + kinds[kind], inset_crossing=True,
                                      filled=kind == "squared"))
    rwgs_key = []
    for arm, color, symbol, style, label in [
        ("no_prior", RUST, "s", "--", r"Gas"),
        ("with_prior", BLUE, "o", "-", r"Gas + penalty"),
    ]:
        series = rwgs[arm]
        rwgs_key.append(plot_series(right, series, color=color, marker=symbol, style=style, label=label))
        flagged = ~series["checked"]
        right.plot(series["grid"][flagged], series["delta"][flagged], ls="none",
                   marker="x", ms=5.2, mew=1.05, color=FLAG, zorder=5)
    for ax, key, columns in [(left, co_key, 2), (right, rwgs_key, 1)]:
        ax.legend(handles=key, loc="lower left", bbox_to_anchor=(0, 1.034), ncols=columns,
                  handlelength=2.2, handletextpad=.45, columnspacing=1.05,
                  labelspacing=.43, frameon=False, borderaxespad=0, borderpad=0, fontsize=8)
    references = [Line2D([], [], color=TRUTH, ls=":", label="True barrier"),
                  Line2D([], [], color=GUIDE, ls=(0, (4, 2.5)), label="Threshold (3.84)"),
                  Line2D([], [], color=FLAG, ls="none", marker="x", label="Refit at iteration limit (b)")]
    fig.legend(handles=references, loc="lower center", bbox_to_anchor=(.524, .027), ncols=3,
               frameon=False, fontsize=8, handlelength=2.15, columnspacing=1.1)
    fig.savefig(out, metadata={"Title": "Regenerated TCAT CO and RWGS activation-energy profiles",
                               "CreationDate": None, "ModDate": None})
    if preview:
        fig.savefig(preview, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output_pdf", type=Path)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    co_data, rwgs_data = [read(args.campaign, name) for name in INPUTS]
    co = co_profiles(co_data)
    rwgs = rwgs_profiles(rwgs_data)
    draw(co, rwgs, RWGS_TRUTH, CO_TRUTH, args.output_pdf, args.preview)
    print({name: v["crossings"] for name, v in {**co, **rwgs}.items()})


if __name__ == "__main__":
    main()
