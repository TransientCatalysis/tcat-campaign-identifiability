"""Redraw Fig. design_obs (synthetic CO-oxidation responses) with panel (c) from the campaign.

Run from a campaign checkout:
    python figures/build_design_obs_tcat.py . results/figures/design_observables_tcat.pdf

Adapted from the Overleaf scripts/plot_design_observables.py (c3b6d05). Sources by panel:
  (a) E7 CSTR feed switch, (b) E9 feed sweeps, (d) E8b oxygen isotope switch: CIRCX replays
      (20261121T040950Z) that this campaign does not regenerate. They are read from
      figures/data/design_observables_circx.json, a byte copy of the Overleaf
      scripts/data/design_observables.json, pinned by SHA-256 below.
  (c) E8 physical CO label: results/e8_switch_v3.json (pipeline/e8_switch.py), with the ideal
      washout time from its CSTR units and the archived relaxation prescription from
      frozen/refit_v2_truth_preview.json. The script checks that these equal the snapshot.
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
import numpy as np

INPUTS = {
    "figures/data/design_observables_circx.json": "5dbd69316cc3141e1376982974cc397c15758fb76e3c23fe6b4e4c202d27e6b3",
    "results/e8_switch_v3.json": "9d82c2177efd54e11841a957902883178ddd1cadaf9773cca575d940e4997658",
    "frozen/refit_v2_truth_preview.json": "313b1c140ca2b4c9ed94f686ea63cb555cf71cf103fc766ad6d5367ec2c8a11b",
}
CO, OXYGEN, GRAY = "#205b7a", "#af542e", "#47494b"


def _read(campaign, name):
    raw = (Path(campaign) / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUTS[name]:
        raise ValueError(f"Unexpected digest for {name}")
    return json.loads(raw)


def read(campaign):
    """Panel data, with E8 replaced by the campaign's own result."""
    data = _read(campaign, "figures/data/design_observables_circx.json")
    e8 = _read(campaign, "results/e8_switch_v3.json")
    legacy = _read(campaign, "frozen/refit_v2_truth_preview.json")["E8"]
    tcat = {"t": e8["t_s"], "label": e8["surface_COstar_label"],
            "washout_s": e8["units"]["tau_res_s"], "archive_s": legacy["tau_CO_true"]}
    for k, v in tcat.items():
        np.testing.assert_allclose(v, data["E8"][k], rtol=0, atol=1e-12)
    data["E8"] = tcat
    return data


def points(ax, x, y, color, marker="o"):
    return ax.plot(x, y, linestyle="none", marker=marker, markersize=3.3,
                   markeredgewidth=.72, markerfacecolor="white", markeredgecolor=color,
                   clip_on=True, zorder=4)[0]


def key(ax, handles, columns=2):
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -.37),
              frameon=False, ncol=columns, columnspacing=.95, handlelength=1.8,
              borderaxespad=0, handletextpad=.44, labelspacing=.36, fontsize=8)


def draw(data, out, preview=None):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.linewidth": .75, "lines.linewidth": 1.5, "pdf.fonttype": 42})
    apply_style()
    fig = plt.figure(figsize=(WIDTH, 4.95))
    # Equal plotting rectangles reserve room for each panel's own key below its axes.
    axes = [fig.add_axes((x, y, .369, .271)) for y in (.654, .17) for x in (.088, .600)]
    titles = ["(a)  E7   CSTR feed switch", "(b)  E9   Feed composition sweeps",
              "(c)  E8   CO isotope switch", "(d)  E8b   Oxygen isotope switch"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=10, fontweight="medium", pad=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, width=.7, pad=3)
        ax.grid(axis="y", color="#dce0df", linewidth=.5)
        ax.set_axisbelow(True)
        ax.set_ylim(-.055, 1.065)
        ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])

    ax = axes[0]
    a = data["E7"]
    t = np.asarray(a["t"])
    co, = ax.plot(t, a["co"], color=CO, label="CO* switch")
    oxygen, = ax.plot(t, a["o"], ls=(0, (5, 2)), color=OXYGEN, label="O* switch")
    start, = ax.plot(t, a["startup"], ":", color=GRAY, label="CO* startup")
    noisy = points(ax, t[a["samples"]], a["noisy"], CO)
    noisy.set_label("CO* samples")
    ax.set(xlabel="Time (s)", ylabel="Band amplitude (AU)", xlim=(-1.5, 64), xticks=[0, 20, 40, 60])
    key(ax, [co, start, oxygen, noisy])

    ax = axes[1]
    for row in data["E9"]:
        style, symbol = ("-", "o") if row["T"] == 450 else ("--", "s")
        y = np.asarray(row["y"])
        ax.plot(y, row["co"], style, color=CO)
        ax.plot(y, row["o"], style, color=OXYGEN)
        points(ax, y[row["samples"]], row["noisy"], CO, symbol)
    ax.set(xlabel="Feed CO mole fraction", ylabel="Band amplitude (AU)",
           xlim=(-.006, .517), xticks=[0, .1, .2, .3, .4, .5])
    ax.text(.49, .925, "CO* down", ha="right", va="top", color=CO, fontsize=8)
    ax.text(.49, .78, "O* up", ha="right", va="top", color="#383838", fontsize=8)
    ax.text(.49, .07, "CO* up, O* down", ha="right", va="bottom", color=GRAY, fontsize=8)
    key(ax, [Line2D([], [], color=GRAY, ls=s, marker=m, ms=3.4, mfc="white", label=lab)
             for s, m, lab in [("-", "o", "450 K"), ("--", "s", "500 K")]])

    ax = axes[2]
    c = data["E8"]
    t = np.asarray(c["t"])
    dense = np.linspace(0, t[-1], 600)
    wash, = ax.plot(dense, -np.expm1(-dense / c["washout_s"]), color=CO, label="Gas washout")
    old, = ax.plot(dense, -np.expm1(-dense / c["archive_s"]), "--", color=GRAY, label="Archived model")
    physical = points(ax, t, c["label"], CO)
    physical.set_label("Physical model")
    ax.set(xlabel="Time after switch (s)", ylabel=r"Surface $^{13}$CO fraction",
           xlim=(-8, 316), xticks=[0, 100, 200, 300])
    key(ax, [wash, old, physical])

    ax = axes[3]
    d = data["E8b"]
    t = np.asarray(d["t"])
    light, = ax.plot(t, d["S16"], color=CO, label=r"$^{16}$O* band")
    heavy, = ax.plot(t, d["S18"], "--", color=OXYGEN, label=r"$^{18}$O* band")
    points(ax, t[d["selected_indices"]], d["samples16"], CO)
    points(ax, t[d["selected_indices"]], d["samples18"], OXYGEN, "s")
    ax.set_xscale("log")
    ax.set(xlabel="Time after switch (s)", ylabel="Band amplitude (AU)", xlim=(.4, 1800))
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    key(ax, [light, heavy])
    fig.savefig(out, metadata={"Title": "Synthetic CO oxidation responses", "CreationDate": None})
    if preview is not None:
        fig.savefig(preview, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    draw(read(args.campaign), args.destination)
