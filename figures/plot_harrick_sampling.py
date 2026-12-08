"""(Vendored unchanged from Gabriel's pre-release drivers (circx development repository @ 9af4572; not shipped in circx v0.1.0); identical to Overleaf scripts/.)
Generate the companion manuscript figure from the saved isotope-switch fits."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from figure_style import WIDTH, apply_style
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def draw(directory, destination):
    cadence = json.loads((directory / "cadence.json").read_text())
    rates = read_csv(directory / "repeated_noise_estimates.csv")
    truth = next(
        float(r["truth"])
        for r in read_csv(directory / "parameter_intervals.csv")
        if r["parameter"] == "k_des_per_s"
    )
    path = [
        r
        for r in read_csv(directory / "state_trajectories.csv")
        if r["fit"] == "GC+MS+IR" and r["state"] == "site_13CO"
    ]
    clocks = {
        float(r["end_s"]): float(r["exposure_s"])
        for r in read_csv(directory / "observations.csv")
        if r["channel"] == "IR13"
    }
    times = np.array([float(r["time_s"]) for r in path])
    values = np.array([float(r["truth"]) for r in path])
    early, late, ink = "#176574", "#a84e23", "#293139"
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.labelcolor": ink,
        }
    )
    apply_style()
    fig, (ax, dist) = plt.subplots(
        1,
        2,
        figsize=(WIDTH, 3.0),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.27]},
    )
    ax.plot(times, values, color=ink, lw=1.25)
    for label, color, marker in [("early", early, "o"), ("late", late, "s")]:
        ends = np.array([t for t in cadence[label]["spectrum_end_times_s"] if t > 0])
        for end in ends:
            left = end - clocks[end]
            ax.plot(
                [left, end], np.interp([left, end], times, values), color=color, lw=3.1
            )
        ax.plot(
            ends,
            np.interp(ends, times, values),
            ls="",
            marker=marker,
            ms=4.0,
            color=color,
            label=label.capitalize() + " spectra",
        )
    ax.set(
        title="(a) Exposure timing",
        xlabel="Time after isotope switch (s)",
        ylabel="Surface ¹³CO site fraction",
        xlim=(-4, 248),
        ylim=(-0.025, 0.71),
    )
    ax.set_xticks([0, 60, 120, 180, 240])
    ax.legend(loc="lower right", frameon=False, fontsize=8, handlelength=1.1)
    designs = [
        ("GC+IR early", "GC + IR, early", early),
        ("GC+IR late", "GC + IR, late", late),
        ("GC+IR", "GC + IR", ink),
        ("GC+MS", "GC + MS", ink),
        ("GC+MS+IR", "All three", ink),
    ]
    ref = dist.axvline(truth, color="#646d73", ls="--", lw=1, label="Generating rate")
    for y, (name, _, color) in enumerate(designs):
        samples = [float(r["k_des"]) for r in rates if r["design"] == name]
        assert len(samples) == 256
        low, q1, mid, q3, high = np.quantile(samples, [0.05, 0.25, 0.5, 0.75, 0.95])
        dist.hlines(y, low, high, color=color, lw=1.3)
        dist.hlines(y, q1, q3, color=color, lw=4.5)
        dist.plot(mid, y, marker="o", ms=4.4, color="white", mec=color, mew=1.0)
    dist.set_yticks(range(len(designs)), [label for _, label, _ in designs])
    dist.set_ylim(4.6, -0.65)
    dist.set_xlabel("Fitted CO desorption rate (s⁻¹)")
    dist.set_title("(b) Fitted desorption rate")
    dist.xaxis.set_major_locator(MaxNLocator(5))
    dist.legend(handles=[ref], loc="lower right", frameon=False, fontsize=8)
    for panel in (ax, dist):
        panel.title.set_fontsize(10)
        panel.tick_params(length=3)
        panel.set_axisbelow(True)
        panel.grid(axis="x", color="#dce1e4", lw=0.45)
    fig.savefig(
        destination, metadata={"CreationDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    draw(args.directory, args.destination)
