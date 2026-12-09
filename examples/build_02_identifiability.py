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

Cold runtime: about 2 minutes. The stored Fisher matrices are read from `results/`; the
three experiments are then recomputed live, plus three surface solves for the crossover.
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

`pipeline/fim_coox.py` evaluates the paper's three gas experiments (Table `experiments`), with
the paper's noise law $\\sigma=\\max(0.01|y|,10^{-4})$ on outlet CO, O$_2$ and CO$_2$:

- **E1**, 500 K: the inlet (0 g) and nine loadings, 1–100 g;
- **E2**, 450 K: nine loadings, 1–100 g;
- **E4**, 550 K: ten loadings, 0.25–4 g, near the CO depletion front.

It also evaluates **coverage readings at the same conditions**: the CO\\* and O\\* band
amplitudes (relative heights 1.0 and 0.8, $\\sigma=0.01$) at each outlet. These are kept
separate, so the gas-only sum is what Fig. `identifiability` shows.

Sensitivities are central differences ($h = 10^{-5}$ eV) on a converged Radau solve. Each
experiment's Fisher matrix is computed separately, and the experiments are summed, which
assumes independent noise.

Until 2026-12-09 this notebook used eight archived designs (700 K, a 3% CO feed, constant
noise) that the paper does not run; an external reproduction test pointed this out, and the
figure now uses the paper's own experiments.
""")

nb.code("""
rows = []
for name, (T, W) in fim_coox.EXPERIMENTS.items():
    d, c = fim["designs"][name], fim["coverage"][name]
    F = np.asarray(d["FIM"])
    rows.append({"experiment": name, "T (K)": T, "gas readings": d["readings"],
                 "F[Ea2,Ea2]": F[0, 0], "F[Ea3,Ea3]": F[1, 1],
                 "strong eig": d["eig"][1], "weak eig": d["eig"][0],
                 "bands: strong eig": c["eig"][1], "bands: weak eig": c["eig"][0]})
designs = pd.DataFrame(rows).set_index("experiment")
pd.set_option("display.float_format", "{:.3g}".format)
designs
""")

nb.md("""
The 500 K and 550 K experiments carry most of the information about R2; the 450 K experiment
converts little CO and carries about 40 times less. Each experiment on its own is almost
blind to R3 (weak eigenvalues of $10^{-9}$ to $10^{-4}$ eV$^{-2}$). The temperatures see slightly
different combinations of the two barriers, so the sum has a larger weak eigenvalue than any
single experiment.
""")

nb.code("""
F_sum = np.asarray(fim["FIM_sum"])
ev, V = np.linalg.eigh(F_sum)
np.testing.assert_allclose(ev, fim["eig_sum"], rtol=1e-10)
e1 = np.asarray(fim["designs"]["E1"]["eig"])
evc = np.asarray(fim["eig_with_coverage"]); Vc = np.asarray(fim["eigvec_with_coverage"])
cond = ev[-1] / ev[0]
print(f"sum of E1, E2, E4: eigenvalues {ev[1]:.4e}, {ev[0]:.4e} eV^-2; condition number {cond:.4e} (10^{np.log10(cond):.2f})")
print(f"E1 alone:          eigenvalues {e1[1]:.4e}, {e1[0]:.4e} eV^-2")
print(f"E1 share of the strong eigenvalue: {100 * e1[1] / ev[1]:.1f} %; weak eigenvalue of the sum / E1 alone: {ev[0] / e1[0]:.0f}")
print(f"with coverage readings: eigenvalues {evc[1]:.4e}, {evc[0]:.4e}; weak eigenvalue +{100 * (evc[0] / ev[0] - 1):.0f} %")
print("stiff direction (Ea2, Ea3):", np.round(V[:, 1], 8), "  sloppy direction:", np.round(V[:, 0], 8))
print("sloppy direction with coverage readings:", np.round(Vc[:, 0], 8))
print("local scales sqrt(diag F^-1) (eV):", np.round(fim["sd_from_inverse"], 5))
""")

nb.md("""
The stiff direction is $E_{a,2}$ to within a few parts in $10^6$ in its components, and the
sloppy direction is $E_{a,3}$. The eigenvalues differ by about eleven orders of magnitude.
The local scale for $E_{a,2}$ is about 0.1 meV. The value for $E_{a,3}$, tens of eV, only says
that the local curvature along R3 is essentially zero; it is not a barrier interval.

Unlike in the archived design set, the 500 K data alone do **not** give both eigenvalues: E1
supplies about two thirds of the strong eigenvalue, and the weak eigenvalue of the sum is about
a hundred times that of E1 alone, because combining temperatures separates the two barriers a
little. Coverage readings taken at the gas-experiment conditions raise the weak eigenvalue by
about 60% and leave its direction unchanged: the surface is nearly saturated with CO there.

### Live check: recompute the three experiments

`fim_coox.fims` evaluates the Jacobians with the TCAT forward. Recomputing reproduces the stored
matrices. Each experiment is compared on the scale of the summed matrix, which is what the
paper uses; the weak eigenvalue of the sum is a finite-difference quantity (see the step test
below) and is compared at the precision the paper prints.
""")

nb.code("""
t = time.time()
gas_live, cov_live = fim_coox.fims()
scale = np.abs(F_sum).max()
rows = []
for name in fim_coox.EXPERIMENTS:
    stored = np.asarray(fim["designs"][name]["FIM"])
    rows.append((name, float(np.abs(stored).max()), float(np.abs(gas_live[name] - stored).max() / scale)))
ev_live = np.linalg.eigvalsh(sum(gas_live.values()))
evc_live = np.linalg.eigvalsh(sum(gas_live.values()) + sum(cov_live.values()))
print(f"three experiments in {time.time() - t:.0f} s")
print(pd.DataFrame(rows, columns=["experiment", "max |F| stored", "diff / max of sum"]).to_string(index=False))
print(f"live eigenvalues {ev_live[1]:.6e}, {ev_live[0]:.6e}")
P.claim("live per-experiment FIMs match the stored ones (relative to the summed FIM)", max(r[2] for r in rows), 0.0, 1e-6)
P.claim("live weak eigenvalue of the sum matches the stored one (rel)", abs(ev_live[0] / ev[0] - 1), 0.0, 5e-2)
P.claim("live strong eigenvalue of the sum matches the stored one (rel)", abs(ev_live[1] / ev[1] - 1), 0.0, 1e-6)
P.claim("live weak eigenvalue with coverage matches the stored one (rel)", abs(evc_live[0] / evc[0] - 1), 0.0, 5e-2)
""")

nb.md("""
### Is the sloppy eigenvalue a number or numerical noise?

The weak eigenvalue is a small difference of two large numbers, so finite-difference error
could dominate it. `fim_coox.py` repeats the sum with the difference step changed by a factor
of ten in each direction.
""")

nb.code("""
steps = {float(k): v for k, v in fim["step_check"].items()}
for h, e in sorted(steps.items(), reverse=True):
    print(f"h = {h:.0e} eV: strong {e[1]:.5e}, weak {e[0]:.4e}")
spread = max(e[0] for e in steps.values()) / min(e[0] for e in steps.values())
print(f"weak eigenvalue varies by a factor {spread:.3f} over two decades of step size")
P.claim("weak eigenvalue of the sum within 10% for h = 1e-6..1e-4", spread, 1.0, 1.10)
""")

nb.md("""
For the paper's experiments the weak eigenvalue is stable to a few per cent over two decades
of step size, so the printed value is good to about two figures. (A much larger step,
$10^{-3}$ eV, is not converged at the 550 K depletion front and overstates the span.)

Now the numbers the paper prints. The eigenvalues are registered as mantissas and exponents.
""")

nb.code("""
assert fim_coox.H == 1e-5 and list(fim_coox.EXPERIMENTS) == ["E1", "E2", "E4"]
def mant_exp(x):
    e = int(np.floor(np.log10(x))); return x / 10.0 ** e, e
ms, es = mant_exp(ev[1]); mw, ew = mant_exp(ev[0])
P.number("pnFimStrongMant", ms, 3.295, 3.305, "{:.2f}", "E1+E2+E4 gas sum: strong eigenvalue mantissa (eV^-2)")
P.number("pnFimStrongExp", es, 8, 8, "{:.0f}", "E1+E2+E4 gas sum: strong eigenvalue exponent")
P.number("pnFimWeakMant", mw, 1.75, 1.95, "{:.1f}", "E1+E2+E4 gas sum: weak eigenvalue mantissa (eV^-2)")
P.number("pnFimWeakExp", ew, -3, -3, "{:.0f}", "E1+E2+E4 gas sum: weak eigenvalue exponent")
P.number("pnFimSpanDecades", np.log10(cond), 11.15, 11.35, "{:.0f}", "decades between the strong and weak eigenvalues")
P.number("pnFimEOneStrongPct", 100 * e1[1] / ev[1], 65.5, 66.8, "{:.0f}", "E1 share of the strong eigenvalue (%)")
P.number("pnFimCovWeakPct", 100 * (evc[0] / ev[0] - 1), 55.0, 70.0, "{:.0f}", "increase of the weak eigenvalue from coverage readings at the gas conditions (%)")
P.claim("strong direction is Ea2", abs(V[0, 1]), 0.999999, 1.0)
P.claim("sloppy direction is Ea3", abs(V[1, 0]), 0.999999, 1.0)
P.claim("coverage readings leave the sloppy direction unchanged", abs(Vc[1, 0]), 0.999999, 1.0)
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
