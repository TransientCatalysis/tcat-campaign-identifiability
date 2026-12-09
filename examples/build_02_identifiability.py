"""Author `02_identifiability.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_02_identifiability.py               # author, guard, execute (~1 min cold)
    python examples/build_02_identifiability.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "02_identifiability.ipynb", min_cells=23, min_markdown=11)

nb.md("""
# 2. Sensitivities and Fisher information: which barriers can the data see?

Paper: Fig. `identifiability` (Sec. `inverse`, "Identifiability diagnostics", and the first
paragraph of Sec. `res_netrates`) and Fig. `crossover` (Sec. `res_coverages`).

Before fitting anything, we can ask how strongly each measurement responds to each kinetic
parameter. For readings $y_i$ with noise standard deviations $\\sigma_i$ and parameters
$\\boldsymbol\\theta$, the **noise-standardised sensitivity Jacobian** is
$J_{ij} = (\\partial y_i/\\partial\\theta_j)/\\sigma_i$, and the local **Fisher information
matrix** is $\\mathbf F = \\mathbf J^\\top\\mathbf J$.

- Its eigenvectors are parameter directions. Its eigenvalues are the squared change in the
  readings, in noise units, for a unit step along each direction.
- A large eigenvalue marks a **stiff** direction: the data pin it. A tiny eigenvalue marks a
  **sloppy** direction: the parameters can move a long way along it without changing the
  readings beyond the noise.
- The **condition number** (largest / smallest eigenvalue) measures how unequal the two are.
- $\\sqrt{\\mathrm{diag}(\\mathbf F^{-1})}$ gives local quadratic scales. They are only local:
  a huge value says the curvature is near zero, not that the parameter has a measured interval.

The Fisher matrix is a local, linear statement at one parameter point (here the generating
kinetics). Notebook 05 asks the global question with likelihood profiles.

Cold runtime: about 1 minute. The stored Fisher matrices are read from `results/`; all
eight designs are then recomputed live (about 30 s), plus a step-size check and three
surface solves for the crossover.
""")

nb.code("""
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "pipeline"), str(ROOT / "figures")]
from tcat_ident.paper import PaperClaims
from tcat_ident import coox as C
import fim_coox

P = PaperClaims("02_identifiability")
fim = json.loads((ROOT / "results" / "fim_coox_v3.json").read_text())
cross = json.loads((ROOT / "results" / "coverage_crossover_v3.json").read_text())
T0 = time.time()
print(fim["protocol"])
""")

nb.md("""
## Part A: Fisher information for the CO-oxidation barriers

The mechanism has three steps: CO adsorption (R1), O$_2$ dissociative adsorption (R2) and
the surface reaction CO\\* + O\\* (R3). The adsorption barrier is fixed at zero, prefactors are
Eyring ($k_BT/h$), and the two free parameters are $E_{a,2}=0.981$ eV and $E_{a,3}=0.75$ eV.

`pipeline/fim_coox.py` evaluates eight plug-flow designs, as in the archived study:

- five **gas** (GC) designs: 27 readings each (CO, O$_2$, CO$_2$ at nine loadings 1–100 g),
  $\\sigma = 0.005$;
- three **coverage** designs: the three outlet surface fractions at 100 g, $\\sigma = 0.02$.

Sensitivities are central differences ($h = 10^{-5}$ eV) on a converged Radau solve. Each
design's Fisher matrix is computed separately, and the designs are summed, which assumes
independent noise.
""")

nb.code("""
rows = []
for name, feed, T, kind in fim_coox.DESIGNS:
    d = fim["designs"][name]
    F = np.asarray(d["FIM"])
    rows.append({"design": name, "T (K)": T, "kind": kind,
                 "readings": 27 if kind == "gc" else 3, "sigma": fim_coox.SIG[kind],
                 "F[Ea2,Ea2]": F[0, 0], "F[Ea3,Ea3]": F[1, 1],
                 "strong eig": d["eig"][1], "weak eig": d["eig"][0]})
designs = pd.DataFrame(rows).set_index("design")
pd.set_option("display.float_format", "{:.3g}".format)
designs
""")

nb.md("""
One design carries almost all the information: the 50:50 gas profile at 500 K. Every other
design contributes at least four orders of magnitude less. The reasons are physical:

- At 700 K, and in both CO-lean feeds, CO is already consumed at the first loading (outlet CO
  below $10^{-9}$ at 1 g), so the readings at 1–100 g barely change when a barrier moves.
- At 450 K the 50:50 feed converts less than 1% of the CO even at 100 g.
- The three coverage designs read the surface at 100 g, after CO is exhausted in all three
  cases. The surface there is essentially empty and insensitive to both barriers.

Even within the 500 K design, $F[E_{a,3},E_{a,3}]$ is about $10^{11}$ times smaller than
$F[E_{a,2},E_{a,2}]$. The CO-poisoned surface makes O$_2$ adsorption rate-limiting, so the gas
data see R2 and hardly see R3.
""")

nb.code("""
F_sum = np.asarray(fim["FIM_sum"])
ev, V = np.linalg.eigh(F_sum)
np.testing.assert_allclose(ev, fim["eig_sum"], rtol=1e-10)
gas500 = np.asarray(fim["designs"]["5050_GC_500K"]["eig"])
cond = ev[-1] / ev[0]
print(f"sum of eight designs: eigenvalues {ev[1]:.4e}, {ev[0]:.4e} eV^-2; condition number {cond:.4e}")
print(f"500 K gas alone:      eigenvalues {gas500[1]:.4e}, {gas500[0]:.4e} eV^-2")
print(f"strong eigenvalue change from adding the other seven designs: {100 * (ev[1] / gas500[1] - 1):.4f} %")
print("stiff direction (Ea2, Ea3):", np.round(V[:, 1], 8), "  sloppy direction:", np.round(V[:, 0], 8))
print("local scales sqrt(diag F^-1) (eV):", np.round(fim["sd_from_inverse"], 5))
""")

nb.md("""
The stiff direction is $E_{a,2}$ to within $2\\times10^{-6}$ in its components, and the sloppy
direction is $E_{a,3}$. The eigenvalues differ by almost fourteen orders of magnitude. The
local scale for $E_{a,2}$ is about 2 meV. The value for $E_{a,3}$, about $10^3$ eV, only says
that the local curvature along R3 is essentially zero; it is not a barrier interval.

### Live check: recompute all eight designs

`fim_coox.jac` evaluates the Jacobian with the TCAT forward. Recomputing every design
reproduces the stored matrices. Designs whose readings barely respond to either barrier
(CO already consumed at the first loading, or an empty surface) have matrices many orders of
magnitude below the 500 K gas design. Their finite differences are dominated by rounding and
differ between machines by a large fraction of their own size, so each design is compared
on the scale of the summed matrix, which is what the paper uses. The weak eigenvalue of the
sum is itself a finite-difference quantity (see the step test below) and is compared at the
three figures the paper prints.
""")

nb.code("""
t = time.time()
F_live = np.zeros((2, 2))
scale = np.abs(np.asarray(fim["FIM_sum"])).max()
rows = []
for name, feed, T, kind in fim_coox.DESIGNS:
    J = fim_coox.jac(feed, T, kind)
    F = J.T @ J / fim_coox.SIG[kind] ** 2
    F_live += F
    stored = np.asarray(fim["designs"][name]["FIM"])
    rows.append((name, float(np.abs(stored).max()),
                 float(np.abs(F - stored).max() / max(np.abs(stored).max(), 1e-300)),
                 float(np.abs(F - stored).max() / scale)))
ev_live = np.linalg.eigvalsh(F_live)
print(f"eight designs in {time.time() - t:.0f} s")
print(pd.DataFrame(rows, columns=["design", "max |F| stored", "diff / own max", "diff / max of sum"]).to_string(index=False))
print(f"live eigenvalues {ev_live[1]:.6e}, {ev_live[0]:.6e}")
worst = max(r[3] for r in rows)
P.claim("live per-design FIMs match the stored ones (relative to the summed FIM)", worst, 0.0, 1e-6)
P.claim("live weak eigenvalue of the sum matches the stored one (rel)", abs(ev_live[0] / fim["eig_sum"][0] - 1), 0.0, 1e-3)
P.claim("live strong eigenvalue of the sum matches the stored one (rel)", abs(ev_live[1] / fim["eig_sum"][1] - 1), 0.0, 1e-6)
""")

nb.md("""
### Is the sloppy eigenvalue a number or numerical noise?

The weak eigenvalue of the 500 K design is a small difference of two large numbers:
$F_{33} - F_{23}^2/F_{22} \\approx 2.33\\times10^{-4} - 2.32\\times10^{-4}$. Finite-difference
error could dominate it. A quick test is to change the difference step by a factor of ten in
each direction. The paper states the condition number "at this perturbation size" for this
reason.
""")

nb.code("""
H0 = fim_coox.H
weak = {}
try:
    for h in (1e-4, 1e-5, 1e-6):
        fim_coox.H = h
        J = fim_coox.jac("5050", 500.0, "gc")
        weak[h] = np.linalg.eigvalsh(J.T @ J / fim_coox.SIG["gc"] ** 2)
finally:
    fim_coox.H = H0
for h, e in weak.items():
    print(f"h = {h:.0e} eV: strong {e[1]:.5e}, weak {e[0]:.4e}")
spread = max(e[0] for e in weak.values()) / min(e[0] for e in weak.values())
print(f"weak eigenvalue varies by a factor {spread:.3f} over two decades of step size")
P.claim("weak eigenvalue within a factor of 2 for h = 1e-6..1e-4", spread, 1.0, 2.0)
""")

nb.md("""
The weak eigenvalue stays near $10^{-6}$ eV$^{-2}$ over two decades of step size, so its
order of magnitude is a property of the design, not of the difference step. Its digits are
not. At $h = 10^{-6}$ eV rounding starts to dominate and the result depends on the machine:
within a few per cent of the $h = 10^{-5}$ value on Apple arm64, but about 1.5 times larger
on Linux x86. The printed $9.23\\times10^{-7}$ and the condition number belong to
$h = 10^{-5}$ eV and are known to tens of per cent, not to three figures.

Now the numbers the paper prints. The eigenvalues are registered as mantissas (the paper
writes the power of ten), with bands from the printed precision.
""")

nb.code("""
assert fim_coox.H == 1e-5 and len(fim_coox.DESIGNS) == 8
P.claim("five gas designs", sum(k == "gc" for *_, k in fim_coox.DESIGNS), 5, 5)
P.claim("three coverage designs", sum(k == "cov" for *_, k in fim_coox.DESIGNS), 3, 3)
P.number("pnFimGasStrongMant", gas500[1] / 1e7, 6.045, 6.055, "{:.2f}",
         "500 K gas design alone: strong eigenvalue (x1e7 eV^-2)")
P.number("pnFimGasWeakMant", gas500[0] / 1e-7, 9.075, 9.085, "{:.2f}",
         "500 K gas design alone: weak eigenvalue (x1e-7 eV^-2)")
P.number("pnFimStrongMant", ev[1] / 1e7, 6.045, 6.055, "{:.2f}",
         "eight-design sum: strong eigenvalue (x1e7 eV^-2)")
P.number("pnFimWeakMant", ev[0] / 1e-7, 9.225, 9.235, "{:.2f}",
         "eight-design sum: weak eigenvalue (x1e-7 eV^-2)")
P.number("pnFimCondMant", cond / 1e13, 6.555, 6.565, "{:.2f}",
         "eight-design condition number (x1e13)")
P.claim("strong eigenvalue changes by < 0.01% across designs", 100 * (ev[1] / gas500[1] - 1), 0.0, 0.01)
P.claim("eigenvalues span nearly fourteen decades", np.log10(cond), 13.5, 14.0)
P.number("pnFimMixMant", abs(V[1, 1]) / 1e-6, 1.95, 2.05, "{:.1f}",
         "Ea3 component of the stiff eigenvector (x1e-6)")
P.claim("stiff direction is Ea2", abs(V[0, 1]), 0.999999, 1.0)
P.claim("sloppy direction is Ea3", abs(V[1, 0]), 0.999999, 1.0)
""")

nb.md("""
### The figure

`figures/build_fisher_tcat.py` draws Fig. `identifiability` from the stored file (it checks the
file's SHA-256). Panel (a) shows the two eigenvalues, (b) the local scales and (c) the
absolute eigenvector components.
""")

nb.code("""
import build_fisher_tcat as FF

out = ROOT / "results" / "figures"; out.mkdir(parents=True, exist_ok=True)
FF.draw(FF.read(ROOT), out / "identifiability_hierarchy_tcat.pdf", out / "identifiability_hierarchy_tcat.png")
from IPython.display import Image
Image(str(out / "identifiability_hierarchy_tcat.png"))
""")

nb.md("""
## Part B: a surface observable whose sensitivity depends on the operating point

Part A used outlet readings from a reactor. Fig. `crossover` asks a simpler question about
the surface itself. At 500 K and 1 bar, fix the gas composition (CO in O$_2$ balance), relax the
surface to its pseudo-steady state, and record the CO coverage. Repeat with $E_{a,2}$ raised by
1 meV. The forward difference is the coverage sensitivity to the R2 barrier.

This is how a design question starts: the same observable carries different information at
different operating points. A coverage reading on a CO-saturated surface says little about
$E_{a,2}$; the same reading where the coverage starts to fall says more.
""")

nb.code("""
p = np.asarray(cross["p_CO"]); th = np.asarray(cross["theta_CO"]); s = np.asarray(cross["dtheta_dEa2"])
i03 = int(np.argmin(np.abs(p - 0.03))); imax = int(np.argmax(np.abs(s)))
pd.DataFrame({"p_CO (bar)": p[[0, i03, -1]], "theta_CO": th[[0, i03, -1]],
              "dtheta/dEa2 (1/eV)": s[[0, i03, -1]]}, index=["lower end", "near 0.03 bar", "0.5 bar"])
""")

nb.md("""
The coverage falls from 0.989 at 0.5 bar to 0.844 near 0.03 bar, and the magnitude of the
sensitivity rises steadily as $p_\\mathrm{CO}$ drops. Its largest sampled value is at the lower
end of the sweep, 0.003 bar, so the sweep does not bracket a maximum. As a live check we
re-solve the surface at those three pressures, at the generating kinetics and with
$E_{a,2}$ + 1 meV, exactly as `pipeline/coverage_crossover.py` does.
""")

nb.code("""
def theta_co(Ea, pc, T=500.0):
    k = C.rate_constants(np.full(3, C.eyring(T)), Ea, T)
    th_, _ = C.relax_surface(k, np.array([pc, 1 - pc, 0.0]), C.clean_surface())
    return th_[0]

Ep = C.EA_TRUE.copy(); Ep[1] += 0.001
for i in (0, i03, len(p) - 1):
    t0, t1 = theta_co(C.EA_TRUE, p[i]), theta_co(Ep, p[i])
    print(f"p_CO {p[i]:.4f}: theta {t0:.6f} (stored {th[i]:.6f}), slope {(t1 - t0) / 0.001:.4f} (stored {s[i]:.4f})")
    assert abs(t0 - th[i]) < 1e-8 and abs((t1 - t0) / 0.001 - s[i]) < 1e-5 * max(1, abs(s[i]))
""")

nb.code("""
P.number("pnFimCrossThetaRich", cross["theta_at_0.5"], 0.9885, 0.9895, "{:.3f}", "CO coverage at p_CO = 0.5 bar, 500 K")
P.number("pnFimCrossThetaLean", cross["theta_near_0.03"], 0.8435, 0.8445, "{:.3f}", "CO coverage at the grid point nearest 0.03 bar")
P.number("pnFimCrossPLean", cross["p_near_0.03"], 0.03065, 0.03075, "{:.4f}", "grid pressure nearest 0.03 bar (bar)")
P.number("pnFimCrossPMaxSens", cross["p_at_max_abs_sens"], 0.0025, 0.0035, "{:.3f}", "pressure of largest |dtheta/dEa2| (bar)")
P.claim("largest sensitivity is at the lower end of the sweep", imax, 0, 0)
""")

nb.md("""
`figures/build_crossover_tcat.py` draws Fig. `crossover` from the stored sweep. The circles mark
the two pressures compared in panel (a).
""")

nb.code("""
import build_crossover_tcat as FC

FC.draw(FC.read(ROOT), out / "coverage_crossover_tcat.pdf", out / "coverage_crossover_tcat.png")
Image(str(out / "coverage_crossover_tcat.png"))
""")

nb.md("""
## Claims

Every number above that the paper prints is registered here and written to
`results/paper_numbers/02_identifiability.json`. Then `pipeline/export_paper_numbers.py` turns
it into `\\newcommand`s in `paper/paper_numbers.tex`. The eigenvalue macros hold mantissas; the
paper keeps the powers of ten in its own text.
""")

nb.code("""
print(f"notebook body ran in {time.time() - T0:.0f} s")
P.save()
P.check_claims()
""")

nb.md("""
## Provenance

The campaign commit and the tcat-kinetics identity this notebook ran on (`tcat-campaign check`
compares them with the pins in `campaign.json`).
""")

nb.code("""
from tcat_ident.paper import print_provenance
print_provenance()
""")

if __name__ == "__main__":
    nb.main()
