"""Author `05_profiles.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_05_profiles.py               # author, guard, execute (~3 min cold)
    python examples/build_05_profiles.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "05_profiles.ipynb", min_cells=18, min_markdown=8)

nb.md("""
# 5. Profile likelihood: when is a barrier actually bounded?

Paper: Fig. `profile_v2`, Sec. `res_netrates` (RWGS interval) and Sec. `res_coverages`
(CO-oxidation crossings).

A local Fisher calculation (notebook 02) says how curved the likelihood is *at* the fit. A
profile asks a global question: fix one parameter on a grid, re-optimise every other
parameter at each grid point, and see how far the best objective rises. With Gaussian
noise and one profiled parameter, the 95% limit is where the profile crosses its minimum
plus $\\chi^2_{1,0.95} = 3.84$.

Two things make a profile trustworthy, and this notebook checks both:

1. **The nuisance fits converged.** A grid point whose inner optimisation stopped early is
   only an *upper bound* on the profile. If it sits next to a crossing it can move the limit.
2. **The crossing is bracketed.** Following the acceptance rule used for the CIRCX profiles, a
   numerical limit needs two converged points on opposite sides of the threshold.
   Otherwise the limit is reported as not established.

Cold runtime: about 3 minutes. The profiles are read from the store (`results/`). One
CO-oxidation point is recomputed live as a check, which takes about 2 minutes.
""")

nb.code("""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "pipeline"), str(ROOT / "figures")]
from tcat_ident.paper import PaperClaims

P = PaperClaims("05_profiles")
THRESHOLD = 3.84
co = json.loads((ROOT / "results" / "coox_profile_v3.json").read_text())
rwgs = json.loads((ROOT / "results" / "rwgs_profile_v3.json").read_text())
print(co["protocol"].splitlines()[0])
print(rwgs["protocol"].splitlines()[0])
""")

nb.md("""
## Part A: CO oxidation, $E_{a,3}$

The CO-oxidation profile uses the 450 and 550 K gas campaigns (L3) and adds the steady
CO\\* and O\\* band amplitudes from the Harrick ladder (L4). Prefactors are pinned at
$k_BT/h$, $E_{a,1}=0$, and $E_{a,2}$ is profiled out by bounded Brent minimisation at each
of 15 grid values of $E_{a,3}$.

Some low readings were clipped at zero when the noise was added. The profile is computed
twice: with plain squared residuals (as archived), and with a censored (Tobit) likelihood
that treats a clipped zero as "at or below zero" rather than "exactly zero".
""")

nb.code("""
grid = np.asarray(co["grid_Ea3"])
rows = []
for name, prof in co["profiles"].items():
    obj = np.asarray(prof["obj"])
    rows.append({"profile": name, "grid minimum (eV)": prof["ci95"]["argmin"],
                 "max Δ on grid": float(obj.max() - obj.min()),
                 "lower crossing": prof["ci95"]["lo"], "upper crossing": prof["ci95"]["hi"]})
print("clipped readings per experiment:", co["clipped"])
pd.DataFrame(rows).set_index("profile")
""")

nb.md("""
L3 never rises more than a fraction of an objective unit across 0.55–0.95 eV. The gas data
alone carry essentially no information about $E_{a,3}$, which matches the sloppy direction
in the Fisher analysis. Adding the band amplitudes (L4) gives an **upper** crossing, but
neither objective gives a lower one on the grid. The censored likelihood moves the upper
crossing down by about 0.01 eV and puts its minimum at the low grid boundary.

As a check, we recompute one stored L4 point from scratch: the regenerated data, a fresh
Brent fit of $E_{a,2}$, and the TCAT forward.
""")

nb.code("""
import profile_coox

i = 10
live = profile_coox.profile_point(("L4", "squared", grid[i]))
stored = co["profiles"]["L4_squared"]["obj"][i]
print(f"Ea3 = {grid[i]:.4f} eV: live {live['obj']:.6f}, stored {stored:.6f}")
assert abs(live["obj"] - stored) < 1e-6 * max(1.0, abs(stored))
""")

nb.code("""
l3_flat = max(float(np.ptp(co["profiles"][k]["obj"])) for k in ("L3_squared", "L3_censored"))
P.number("pnCoLThreeMaxDelta", l3_flat, 0.0, 0.1, "{:.2f}", "L3 profiles: max rise over the grid")
P.claim("L4 squared: grid-interpolated upper crossing (eV)", co["profiles"]["L4_squared"]["ci95"]["hi"], 0.8475, 0.8485)
P.claim("L4 censored: grid-interpolated upper crossing (eV)", co["profiles"]["L4_censored"]["ci95"]["hi"], 0.8365, 0.8375)
# The grid is 0.029 eV wide and the profile curves upward at the crossing, so straight-line
# interpolation between grid points lands early. pipeline/refine_coox_crossings.py recomputes the
# profile every 0.001 eV across the bracketing interval (and around the minimum); the paper prints
# the refined crossings.
ref = json.loads((ROOT / "results" / "coox_profile_refined_v3.json").read_text())["profiles"]
for name in ("L4_squared", "L4_censored"):
    print(f"{name}: grid crossing {ref[name]['coarse_hi']:.4f} eV, refined {ref[name]['hi']:.4f} eV; "
          f"failed R2 refits near the minimum (excluded): {ref[name]['failed_refits']}")
P.number("pnCoUpperSquared", ref["L4_squared"]["hi"], 0.8515, 0.8535, "{:.3f}",
         "L4 squared-residual upper crossing, refined to 0.001 eV (eV)")
P.number("pnCoUpperCensored", ref["L4_censored"]["hi"], 0.8375, 0.8395, "{:.3f}",
         "L4 censored upper crossing, refined to 0.001 eV (eV)")
P.claim("L4 squared: no lower crossing", co["profiles"]["L4_squared"]["ci95"]["lo"] is None, 1, 1)
P.claim("L4 censored: no lower crossing", co["profiles"]["L4_censored"]["ci95"]["lo"] is None, 1, 1)
""")

nb.md("""
## Part B: reverse water–gas shift, $E_{a,\\mathrm{R5}}$

The RWGS profile is harder. Fixing $E_{a,\\mathrm{R5}}$ leaves **13** nuisance parameters
(all seven $\\ln A$ and the six other barriers), each fitted to 200 GC readings at five
temperatures. Every residual evaluation runs the two-site PSSH bed model. The profile is
run twice: once with only the gas $\\chi^2$, and once adding a Gaussian penalty that pulls
each $\\ln A$ toward its Eyring value.

The data are the `rwgs_data_reconciled_preview` draws reapplied to the regenerated truth
(a different noise draw from the progressive fits, as in the archived study).
""")

nb.code("""
runs = pd.DataFrame([{k: r[k] for k in ("Ea_R5", "prior", "obj", "status", "nfev")} for r in rwgs["runs"]])
runs["converged"] = runs.status > 0
pivot = runs.pivot(index="Ea_R5", columns="prior", values=["obj", "status"])
pivot.loc[0.88:1.0]
""")

nb.md("""
TRF status 0 means the inner fit used its whole evaluation budget. Status 2–4 means it
stopped on a tolerance. Near the low-side crossing without the penalty, the valley is long
and flat: $\\ln A_1$ and $\\ln A_7$ sit on their bounds while the other prefactors and
barriers trade off, so convergence is slow. Those points were re-run with larger budgets
(`pipeline/profile_rwgs.py polish`, then `pipeline/converge_rwgs_lower.py` with 2000
evaluations from two starts). For each grid point the best objective was kept, and the
superseded runs are stored under `runs_superseded`.

Now we apply the bracketing rule to each of the four limits.
""")

nb.code("""
from build_profile_tcat import crossing

def limits(prior):
    sub = runs[runs.prior == prior].sort_values("Ea_R5").reset_index(drop=True)
    x, obj, ok = sub.Ea_R5.to_numpy(), sub.obj.to_numpy(), sub.converged.to_numpy()
    i = int(np.argmin(obj)); d = obj - obj[i]
    out = {}
    for side, step in (("lo", -1), ("hi", 1)):
        val = crossing(x, d, i, step)
        j = next(k for k in range(i, len(x) - 1 if step == 1 else 0, step)
                 if d[k] <= THRESHOLD < d[k + step])
        out[side] = dict(limit=val, inside=(x[j], ok[j]), outside=(x[j + step], ok[j + step]),
                         bracketed=bool(ok[j] and ok[j + step]))
    return x[i], obj[i], out

table = []
for prior in (True, False):
    xmin, omin, out = limits(prior)
    for side, r in out.items():
        table.append({"penalty": prior, "side": side, "limit (eV)": round(r["limit"], 4),
                      "inside point": r["inside"], "outside point": r["outside"],
                      "bracketed by converged fits": r["bracketed"]})
pd.DataFrame(table)
""")

nb.code("""
ci = rwgs["ci95"]
TRUTH = 0.9518044893100158
for prior in (True, False):
    _, _, out = limits(prior)
    for side in ("lo", "hi"):
        assert abs(out[side]["limit"] - ci["with_prior" if prior else "no_prior"][side]) < 1e-12
        if prior or side == "hi":
            P.claim(f"{'penalty' if prior else 'no penalty'} {side}: bracketed", out[side]["bracketed"], 1, 1)
# No penalty, low side: the two grid points around the crossing (0.930, 0.935) stopped at their
# evaluation budget, so the CIRCX rule does not establish this limit. An unconverged fit is an
# upper bound on the profile, so a point already below the threshold is certainly inside; the
# limit therefore lies between the nearest converged outside point and the nearest inside point.
sub = runs[~runs.prior].sort_values("Ea_R5").reset_index(drop=True)
d = sub.obj - sub.obj.min()
inside = sub[(sub.Ea_R5 < sub.Ea_R5[d.idxmin()]) & (d <= THRESHOLD)].Ea_R5.min()
outside = sub[(sub.Ea_R5 < inside) & (d > THRESHOLD) & sub.converged].Ea_R5.max()
_, _, out_free = limits(False)
P.claim("no penalty lo: not bracketed by converged fits", not out_free["lo"]["bracketed"], 1, 1)
P.claim("no penalty lo: inside the certain bracket", outside < ci["no_prior"]["lo"] <= inside, 1, 1)
P.number("pnRwgsLoFreeBracketLo", outside, 0.9245, 0.9255, "{:.3f}", "no-penalty lower limit: nearest converged point outside (eV)")
P.number("pnRwgsLoFreeBracketHi", inside, 0.9345, 0.9355, "{:.3f}", "no-penalty lower limit: nearest point inside, an upper bound on the profile (eV)")
P.number("pnRwgsLoPenalty", ci["with_prior"]["lo"], 0.9405, 0.9415, "{:.3f}", "RWGS 95% lower limit, penalty (eV)")
P.number("pnRwgsHiPenalty", ci["with_prior"]["hi"], 0.9565, 0.9575, "{:.3f}", "RWGS 95% upper limit, penalty (eV)")
P.number("pnRwgsLoFree", ci["no_prior"]["lo"], 0.9325, 0.9335, "{:.3f}", "RWGS 95% lower limit, no penalty (eV)")
P.number("pnRwgsHiFree", ci["no_prior"]["hi"], 0.9565, 0.9575, "{:.3f}", "RWGS 95% upper limit, no penalty (eV)")
P.number("pnRwgsWidthPenalty", ci["with_prior"]["hi"] - ci["with_prior"]["lo"], 0.0160, 0.0170, "{:.3f}",
         "RWGS interval width, penalty (eV)")
P.number("pnRwgsWidthFree", ci["no_prior"]["hi"] - ci["no_prior"]["lo"], 0.0233, 0.0243, "{:.3f}",
         "RWGS interval width, no penalty (eV)")
for arm in ("with_prior", "no_prior"):
    P.claim(f"{arm} interval contains the generating barrier", ci[arm]["lo"] < TRUTH < ci[arm]["hi"], 1, 1)
""")

nb.md("""
Three of the four limits are bracketed by converged fits, and both intervals contain the
generating barrier, 0.9518 eV. The exception is the lower limit without the penalty: the fits
at 0.930 and 0.935 eV were still improving slowly after 2400 evaluations (42 h each), so by
the CIRCX rule that limit is not established. It is still bounded. An unconverged fit is an
upper bound on the profile, so 0.935 eV (already below the threshold) is certainly inside,
and the converged fit at 0.925 eV is well outside; the limit lies between them. The archived
study used local three-point quadratics through unconverged points and concluded that
neither 95% limit was established.

Where does the information come from? Around the upper crossing (0.955–0.975 eV) the two
profiles agree to within a few hundredths, so the upper limit is set by the gas data. The
penalty matters only on the low side: with it the lower limit is about 0.941 eV, and without
it R5 can compensate down to about 0.933 eV by moving prefactors that the data do not pin.
""")

nb.code("""
hi_side = runs[runs.Ea_R5.between(0.955, 0.975)].pivot(index="Ea_R5", columns="prior", values="obj")
gap = float((hi_side[True] - hi_side[False]).abs().max())
P.number("pnRwgsHighSideGap", gap, 0.0, 0.05, "{:.2f}", "max |penalty - no penalty| objective, 0.955 <= Ea_R5 <= 0.975")
print(f"largest difference between the two profiles at 0.955-0.975 eV: {gap:.3f}")
""")

nb.md("""
## The figure

`figures/build_profile_tcat.py` draws Fig. `profile_v2` from the same stored files and
re-derives every crossing before plotting. Red crosses mark grid points whose nuisance fit
stopped at its evaluation budget. Only the no-penalty lower limit depends on them (see above).
""")

nb.code("""
import build_profile_tcat as F

co_series = F.co_profiles(co)
rwgs_series = F.rwgs_profiles(rwgs)
out = ROOT / "results" / "figures"; out.mkdir(parents=True, exist_ok=True)
F.draw(co_series, rwgs_series, F.RWGS_TRUTH, F.CO_TRUTH, out / "profile_likelihood_tcat.pdf",
       out / "profile_likelihood_tcat.png")
from IPython.display import Image
Image(str(out / "profile_likelihood_tcat.png"))
""")

nb.md("""
## Claims

Every number above that the paper prints is registered here and written to
`results/paper_numbers/05_profiles.json`. Then `pipeline/export_paper_numbers.py` turns
it into `\\newcommand`s in `paper/paper_numbers.tex`.
""")

nb.code("""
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
