"""Draw the signed seven-step RWGS cycle (Fig. pes) from the campaign's mechanism.

Run from a campaign checkout with an output PDF path:
    python figures/build_pes_tcat.py . results/figures/rwgs_seven_step_cycle_tcat.pdf

Adapted from the Overleaf scripts/plot_rwgs_energy.py (c3b6d05), which read the energy
levels from scripts/data/rwgs_energy_path.json. Here every level is recomputed from
tcat_ident.rwgs.mechanism() (the frozen rwgs_rh_data.json and rwgs_thermo_correction_v2.json),
and checked against the values in that Overleaf data file (copied below as ARCHIVED_*).
Activated steps are drawn with parabolic transition states, as in the c3b6d05 PDF.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from figure_style import WIDTH, apply_style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import rwgs as R  # noqa: E402

#: One stoichiometrically feasible path from CO2 + H2 to CO + H2O (one-based, sign = direction).
SIGNED_STEPS = (1, 2, 5, -7, -6, -4, -3)
TEMPERATURE = 723.0
LABELS = ["Feed", "R1 →", "R2 →", "R5 →", "R7 ←", "R6 ←", "R4 ←", "R3 ←"]

# Overleaf scripts/data/rwgs_energy_path.json (c3b6d05), kept as a regression reference.
ARCHIVED_RAW = [0.0, -0.30895985254028346, -1.4339717996467591, -2.11933914845439, -2.2591657059806387,
                -1.7711021593990957, -1.3355692708957925, 0.7489952571102201]
ARCHIVED_FREE = [0.0, 1.2931275185536688, 1.1475020045715127, 0.7901393986536634, 0.6503128411274149,
                 1.1383763877089579, 0.1591567240020728, 0.11227750427527727]
ARCHIVED_TS = [0.0, -0.30895985254028346, -0.4821673103367433, -1.1493983575194546, -1.0412320069272727,
               -1.3355692708957925, 0.7489952571102201]


def levels(T=TEMPERATURE):
    """Raw electronic levels, transition states, and reconciled standard free energies along the path."""
    mk = R.mechanism()
    raw, free, ts = [0.0], [0.0], []
    for s in SIGNED_STEPS:
        j, sign = abs(s) - 1, np.sign(s)
        barrier = mk["Ea"][j] if sign > 0 else mk["Ea"][j] - mk["dE0"][j]
        ts.append(raw[-1] + barrier)
        raw.append(raw[-1] + sign * mk["dE0"][j])
        free.append(free[-1] + sign * (mk["dE"][j] - T * mk["dS"][j]))
    return np.array(raw), np.array(ts), np.array(free)


def check_against_archive(raw, ts, free):
    for new, old in ((raw, ARCHIVED_RAW), (ts, ARCHIVED_TS), (free, ARCHIVED_FREE)):
        np.testing.assert_allclose(new, old, rtol=0, atol=1e-12)


def _parabola(ax, x0, y0, xp, yp, x1, y1, color):
    """Two half-parabolas meeting at the transition state with zero slope."""
    for xa, ya in ((x0, y0), (x1, y1)):
        x = np.linspace(xa, xp, 40)
        ax.plot(x, yp + (ya - yp) * ((x - xp) / (xa - xp)) ** 2, lw=.9, color=color)


def draw(raw, ts, free, out, preview=None):
    apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.8), sharex=True, layout="constrained")
    x = np.arange(8)
    for ax, y, color, title in zip(axes, (raw, free), ("#385d86", "#a4462d"),
                                   ("(a) Electronic energies", f"(b) Standard free energies at {TEMPERATURE:.0f} K")):
        ax.set_title(title, loc="left", fontsize=10)
        ax.axhline(0, color=".72", lw=.6)
        for i in x:
            ax.plot([i - .15, i + .15], [y[i], y[i]], color=color, lw=2.5, solid_capstyle="butt")
            if i == 7:
                continue
            if ax is axes[0] and ts[i] > max(y[i], y[i + 1]) + 1e-9:
                _parabola(ax, i + .15, y[i], i + .5, ts[i], i + .85, y[i + 1], color)
                ax.scatter(i + .5, ts[i], marker="o", s=13, color=color, zorder=3)
            else:
                ax.plot([i + .15, i + .85], [y[i], y[i + 1]], lw=.9, color=color,
                        ls="-" if ax is axes[0] else "--")
        ax.annotate(f"{y[-1]:+.2f} eV", (7.19, y[-1]), va="center", fontsize=8, color=color)
        ax.set(ylabel="Energy (eV)", xlim=(-.3, 8.1))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].scatter([], [], marker="o", s=15, color="#385d86", label="Transition state")
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    axes[1].set_xticks(x, labels=LABELS)
    axes[1].set_xlabel("Elementary step traversed from the preceding state")
    fig.savefig(out, metadata={"Title": "Seven-step RWGS cycle, TCAT campaign mechanism", "CreationDate": None})
    if preview is not None:
        fig.savefig(preview, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw, ts, free = levels()
    check_against_archive(raw, ts, free)
    draw(raw, ts, free, args.output)


if __name__ == "__main__":
    main()
