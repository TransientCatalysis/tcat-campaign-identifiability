"""(Vendored unchanged from Gabriel's pre-release drivers (circx development repository @ 9af4572; not shipped in circx v0.1.0); identical to Overleaf scripts/.)
Draw profile likelihoods and pointwise isotope-path limits from saved fits."""

import argparse
import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from figure_style import WIDTH, apply_style
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

NAMES = {
    "GC": "GC",
    "GC+MS": "GC + MS",
    "GC+IR": "GC + IR",
    "GC+MS+IR": "All three",
}
COLORS = {
    "GC": "#56585d",
    "GC+MS": "#006b7d",
    "GC+IR": "#b3522d",
    "GC+MS+IR": "#4d4086",
}


STYLES = {"GC": "-", "GC+MS": "--", "GC+IR": "-.", "GC+MS+IR": ":"}
MARKERS = {"GC": "o", "GC+MS": "s", "GC+IR": "^", "GC+MS+IR": "D"}


def rows(out, name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))


def series(data, key):
    return np.array([float(x[key]) for x in data])


def draw(out, destination):
    data = json.loads((out / "results.json").read_text())
    profiles = rows(out, "profiles.csv")
    paths = rows(out, "trajectories.csv")
    limits = rows(out, "path_intervals.csv")
    apply_style()
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.7), layout="constrained")
    ax = axs[0]
    for mode, label in NAMES.items():
        s = sorted(
            (r for r in profiles if r["mode"] == mode), key=lambda v: float(v["k_des"])
        )
        ax.plot(
            series(s, "k_des"),
            series(s, "delta_chi2"),
            color=COLORS[mode],
            ls=STYLES[mode], marker=MARKERS[mode], ms=3.3,
            mfc="white", mew=.8, markevery=2 if mode == "GC" else 6, lw=1.4,
            label=label,
        )
    target = np.exp(data["generating_parameters"]["ln_kdes"])
    ax.axvline(target, ls=":", color="black", label="Generating rate")
    ax.axhline(data["threshold"], ls="--", lw=1, color="#666", label="95% cutoff")
    ax.set(
        xscale="log",
        xlim=(target / 3, target * 3),
        ylim=(-0.25, 11),
        title="(a) CO desorption profile",
        xlabel="Desorption rate at 500 K (s⁻¹)",
        ylabel=r"Profile $\Delta\chi^2$",
    )
    rate_ticks = [.005, .01, .02, .04]
    ax.set_xticks(rate_ticks, [f"{k:g}" for k in rate_ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        handlelength=1.5, columnspacing=.7, ncol=2,
        frameon=False,
        fontsize=8,
    )
    ax = axs[1]
    for mode in ["GC", "GC+MS", "GC+IR", "GC+MS+IR"]:
        p = [r for r in limits if r["mode"] == mode]
        t = series(p, "time_s")
        lo, hi = series(p, "low"), series(p, "high")
        if mode in ("GC", "GC+MS+IR"):
            ax.fill_between(
                t,
                lo,
                hi,
                facecolor="#e8e8e8" if mode == "GC" else "#c5bfd5",
                edgecolor="none" if mode == "GC" else "#595366",
                hatch=None if mode == "GC" else "////", linewidth=0,
                label=NAMES[mode] + " range",
            )
        else:
            ax.plot(
                t,
                lo,
                color=COLORS[mode],
                lw=1.0, ls=STYLES[mode], marker=MARKERS[mode],
                ms=3, mfc="white", mew=.65, markevery=(1 if mode == "GC+IR" else 0, 2),
                label=NAMES[mode] + " limits",
            )
            ax.plot(t, hi, color=COLORS[mode], lw=1.0, ls=STYLES[mode],
                    marker=MARKERS[mode], ms=3, mfc="white", mew=.65,
                    markevery=(1 if mode == "GC+IR" else 0, 2))
    p = [r for r in paths if r["mode"] == "GC+MS+IR"]
    ax.plot(
        series(p, "time_s"),
        series(p, "truth_CO13_surface"),
        color="black",
        lw=1.4,
        ls=":",
        label="Generating path",
    )
    ax.plot(
        series(p, "time_s"),
        series(p, "fit_CO13_surface"),
        color=COLORS["GC+MS+IR"],
        lw=1.4,
        marker="D", markevery=(15, 48), ms=3.3, mfc="white", mew=.8,
        label="Joint fit",
    )
    ax.set(
        title="(b) Labeled surface trajectory",
        xlabel="Time after the switch (s)",
        ylabel="Surface ¹³CO site fraction",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
        handlelength=1.5, columnspacing=.7, ncol=2,
        frameon=False,
        fontsize=8,
    )
    fig.savefig(destination, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    draw(args.directory, args.destination)
