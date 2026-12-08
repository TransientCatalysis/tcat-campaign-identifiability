"""Author `04_rwgs_recovery.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_04_rwgs_recovery.py               # author, guard, execute (~15 s cold)
    python examples/build_04_rwgs_recovery.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "04_rwgs_recovery.ipynb", min_cells=24, min_markdown=11)

nb.md(r"""
# 4. RWGS: joint fits across temperatures, and what a prefactor prior constrains

Paper: Table `rwgs_v2`, Fig. `progressive_v2`(b), Fig. `rwgs_reconciled`, and the R5 and R6
sentences of Sec. `res_netrates` (per-temperature $|\Delta\ln k_5|$, the joint R5 barrier
error, and whether R6 is recovered).

A rate constant measured at one temperature is one number, $\ln k(T)$. Splitting it into a
prefactor and a barrier, $\ln k = \ln A - E_a/k_BT$, needs several temperatures, and even
then the two trade off: raising $E_a$ and $\ln A$ together leaves $k$ unchanged at one
temperature in the middle of the range. This notebook follows the three-stage RWGS fit from
per-temperature rate constants to joint $(\ln A, E_a)$ estimates and asks three questions:

1. Which rate constants do the gas data determine at each temperature?
2. When a barrier is recovered jointly, how do $\ln A$ and $E_a$ compensate?
3. What does a prior on $\ln A$ add when the data say nothing about a step?

The data are the regenerated five-temperature campaign (700–800 K, ten loadings 0.1–20 g,
four gas species) with fixed, equal hollow- and step-site inventories (rebuild log §4).

Cold runtime: about 15 seconds. The 35 stored fits (up to 32 min each) are read from
`results/rwgs_fits_v3.json`. One live check re-evaluates the joint objective twice (about
5 s each): at a stored optimum, and with the R6 and R7 barriers moved to their true values.
""")

nb.code(r"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "pipeline"), str(ROOT / "figures")]
from tcat_ident.paper import PaperClaims
import fit_rwgs as FR

P = PaperClaims("04_rwgs_recovery")
R, mk, data = FR._ctx()
fits = json.loads((ROOT / "results" / "rwgs_fits_v3.json").read_text())
temps = list(data["per_T"])
KB = FR.KB
print(fits["protocol"])
print("temperatures (K):", temps, "  loadings (g):", np.round(data["W"], 3))
print("generating ln A (all seven steps):", np.unique(np.round(mk["logA"], 5)))
print("generating Ea R5, R6, R7 (eV):", np.round(mk["Ea"][FR.FIT], 5))
""")

nb.code(r"""
# the checkpoint file and the summary file hold the same fits
ck = [json.loads(line) for line in (ROOT / "results" / "rwgs_fits_v3.jsonl").read_text().splitlines()]
assert sorted(json.dumps(c["rec"], sort_keys=True) for c in ck if c["stage"] == "fit3") == \
       sorted(json.dumps(r, sort_keys=True) for r in fits["fit3"])
assert len(fits["fit1"]) == 25 and len(fits["fit3"]) == 10
P.number("pnRwgsFitLnATrue", mk["logA"][4], 30.375, 30.385, "{:.2f}", "generating ln A (Eyring at 750 K)")
P.claim("ln A is the Eyring value at 750 K", float(mk["logA"][4] - np.log(KB * 750 / 4.135667696e-15)), -1e-6, 1e-6)
P.number("pnRwgsFitEaFiveTrue", mk["Ea"][4], 0.9515, 0.9525, "{:.3f}", "generating Ea R5 (eV)")
P.number("pnRwgsFitEaSixTrue", mk["Ea"][5], 0.7295, 0.7305, "{:.3f}", "generating Ea R6 (eV)")
P.number("pnRwgsFitEaSevenTrue", mk["Ea"][6], 1.1095, 1.1105, "{:.3f}", "generating Ea R7 (eV)")
P.number("pnRwgsFitBoxLnA", FR.BOX_LA, 5, 5, "{:.0f}", "joint-fit box: ln A within this of truth")
_ = P.number("pnRwgsFitBoxEa", FR.BOX_EA, 0.6, 0.6, "{:.1f}", "joint-fit box: Ea within this of truth (eV)")
""")

nb.md(r"""
## Stage 1: one temperature at a time

At each temperature, the forward rate constants of R5 (CO$_2$\* dissociation), R6 (H$_2$O\*
dissociation) and R7 (OH\* dissociation) are fitted as free $\ln k$, with R1–R4 at their true
values. Each of five starts shifts the three rate constants by an amount equivalent to a
uniform $\pm0.3$ eV barrier change (`default_rng(1000 + seed)`, the same shift at every
temperature). Each rate constant may move up to $\pm0.4$ eV-equivalent from its start. The
table converts each fitted $\ln k$ back to an equivalent barrier error, $-k_BT\,\Delta\ln k$,
and shows how far R6 and R7 ended from their starts: $-0.4$ is the *fast* edge of the box
(a larger rate constant), $+0.4$ the slow edge.
""")

nb.code(r"""
rows = []
for r in fits["fit1"]:
    T, s = float(r["T"]), r["seed"]
    shift = np.random.default_rng(1000 + s).uniform(-FR.PERT, FR.PERT, 3)
    lf_true = FR.lf_true(mk, T)[FR.FIT]
    dlnk = np.asarray(r["lf_fit"])[FR.FIT] - lf_true
    end = np.asarray(r["dEa_equiv_err_R567"])
    np.testing.assert_allclose(end, -dlnk * KB * T, rtol=0, atol=1e-12)
    rows.append({"T": int(T), "seed": s, "dlnk5": dlnk[0],
                 "R6 start": shift[1], "R6 end": end[1], "R7 start": shift[2], "R7 end": end[2],
                 "cost": r["cost_final"], "cost at truth": r["cost_truth"], "status": r["status"]})
st1 = pd.DataFrame(rows).sort_values(["T", "seed"]).reset_index(drop=True)
for step in ("R6", "R7"):
    st1[f"{step} end-start"] = st1[f"{step} end"] - st1[f"{step} start"]
    st1[f"{step} at fast edge"] = (st1[f"{step} end-start"] + FR.BOX1).abs() < 5e-3
st1.drop(columns=["R6 start", "R7 start"]).round(4)
""")

nb.md(r"""
Three patterns:

* **R5 is determined at every temperature.** All five starts give the same $\ln k_5$, and
  it is within 0.005 of the truth (the noise in one dataset moves it, not the start).
* **At 700–750 K, R6 and R7 run to the fast edge of the box from every start.** Making
  these steps faster never hurts the fit, and below some speed it does: the data put a
  *lower bound* on $k_6$ and $k_7$, not a value. Where each fit stops is set by its start
  plus the box width, so the "barrier errors" in these columns are the start shifts minus
  0.4 eV.
* **At 780 and 800 K some rate constants end inside the box.** At 800 K all five starts put
  $k_7$ at the same value, 0.067 eV-equivalent slower than the truth; at 780 K three starts
  put $k_6$ 0.22 eV-equivalent slow, and the other two end on the slow edge at slightly
  higher objectives (the 780 K objectives span 17.13–17.24). One temperature can constrain
  a rate constant locally, but these values are not the truth and they do not line up
  across temperatures.

Every fit ends below the objective at the true parameters ("cost at truth"), as expected
when the parameters absorb some of the noise.
""")

nb.code(r"""
dlnk5_max = float(st1["dlnk5"].abs().max())
lowT = st1[st1["T"] <= 750]
r7_800 = st1[st1["T"] == 800]["R7 end"]
print(f"largest per-temperature |dln k5| over 25 fits: {dlnk5_max:.5f}")
print("700-750 K fits with R6 / R7 at the fast edge:", int(lowT["R6 at fast edge"].sum()), "/",
      int(lowT["R7 at fast edge"].sum()), "of", len(lowT))
print(f"800 K: R7 ends at {r7_800.min():.4f} to {r7_800.max():.4f} eV-equivalent from all five starts")
print("per-T objective range (max - min):", st1.groupby("T")["cost"].agg(lambda c: round(float(c.max() - c.min()), 4)).to_dict())
P.claim("R6 and R7 at the fast box edge in all 15 fits at 700-750 K",
        int(lowT["R6 at fast edge"].sum() + lowT["R7 at fast edge"].sum()), 30, 30)
P.claim("800 K: the five starts agree on k7 to 0.001 eV-equivalent", float(np.ptp(r7_800)), 0.0, 0.001)
P.claim("every per-T fit ends below the cost at truth", int((st1["cost"] < st1["cost at truth"]).sum()), 25, 25)
_ = P.number("pnRwgsFitDlnkFiveMax", dlnk5_max, 0.004895, 0.004905, "{:.5f}",
             "largest per-temperature |dln k5| across starts")
""")

nb.md(r"""
## Stage 2: Arrhenius regression of each start's $\ln k(T)$

For each start, the five per-temperature $\ln k$ values are regressed on $-1/k_BT$. For R5
this gives a sensible $(\ln A, E_a)$. For R6 and R7 it is fitting box-edge values at
700–750 K and interior values at 780–800 K, which follow no Arrhenius line, and the result
is meaningless (negative barriers, $\ln A$ tens of units off).
These values serve only as starting points for stage 3.
""")

nb.code(r"""
st2 = pd.DataFrame([{"seed": r["seed"],
                     **{f"lnA R{i + 1}": r["logA"][i] for i in FR.FIT},
                     **{f"Ea R{i + 1}": r["Ea"][i] for i in FR.FIT}} for r in fits["fit2"]]).set_index("seed")
st2.round(4)
""")

nb.md(r"""
## Stage 3: joint $(\ln A, E_a)$ fits across all five temperatures

Now all six parameters of R5–R7 are fitted to all 200 readings at once, from each start's
stage-2 point (clipped into the box $\ln A$ within 5 and $E_a$ within 0.6 eV of the truth).
The data block is scaled by $1/\sqrt{N}$, so the objective is half the mean $\chi^2$ per
reading. Each start is fitted twice: without a prior, and with a weak Gaussian penalty
pulling each $\ln A$ toward its Eyring value ($w = 10^{-2}$ on the mean of
$((\ln A - \ln A_\mathrm{true})/0.3)^2$).

First, R5. Its barrier comes out 0.0023 eV low, and its $\ln A$ 0.036 low, in every fit. The
two errors are not independent: they compensate so that $k_5$ itself stays nearly exact
over the measured range. The temperature at which the compensation is exact is
$T^* = \Delta E_a / (k_B\,\Delta\ln A)$.
""")

nb.code(r"""
f3 = pd.DataFrame([{"seed": r["seed"], "prior": r["prior"], "cost": r["cost_final"], "at bound": r["at_bound"],
                    "status": r["status"], **{f"dEa R{i + 1}": r["dEa"][i] for i in FR.FIT},
                    **{f"dlnA R{i + 1}": r["dlogA"][i] for i in FR.FIT}} for r in fits["fit3"]])
Tstar = f3["dEa R5"] / (KB * f3["dlnA R5"])
Tgrid = np.array([float(T) for T in temps])
dlnk5_joint = np.array([[r["dlnA R5"] - r["dEa R5"] / (KB * T) for T in Tgrid] for _, r in f3.iterrows()])
print(f"T* across the ten fits: {Tstar.min():.1f} to {Tstar.max():.1f} K (data span {Tgrid.min():.0f}-{Tgrid.max():.0f} K)")
print(f"joint-fit |dln k5| at the five temperatures: at most {np.abs(dlnk5_joint).max():.4f}")
ea5_joint = float(f3["dEa R5"].mean())
P.claim("T* lies inside the measured range", float(Tstar.mean()), 700, 800)
P.claim("joint R5 barrier within 0.003 eV of truth in every fit", float(f3["dEa R5"].abs().max()), 0.0, 0.003)
_ = P.number("pnRwgsFitEaFiveJoint", ea5_joint, -0.00235, -0.00225, "{:.4f}",
             "joint R5 barrier error, mean of all ten fits (eV)")
""")

nb.md(r"""
$T^*$ falls inside the measured window, and over 700–800 K the jointly fitted $k_5$ is
within 0.4% of the truth. A barrier error of a few meV is the visible end of an error in
$\ln A$ that the five temperatures cannot fully separate from it. The prior hardly changes
this, because R5's prefactor is already near its Eyring value.

## Table `rwgs_v2`

Signed mean and population SD of the barrier error across the five starts, and the largest
$|\Delta\ln A|$, for each arm.
""")

nb.code(r"""
tab = {}
for prior, arm in ((True, "with_prior"), (False, "no_prior")):
    sub = f3[f3["prior"] == prior]
    s = fits["summary"][arm]
    for j, i in enumerate(FR.FIT):
        step = f"R{i + 1}"
        mean, sd, mx = sub[f"dEa {step}"].mean(), sub[f"dEa {step}"].std(ddof=0), sub[f"dlnA {step}"].abs().max()
        np.testing.assert_allclose([mean, sd, mx], [s["Ea_err_mean"][j], s["Ea_err_std"][j], s["dlogA_max_abs"][j]],
                                   rtol=1e-10)
        tab[(step, "penalty" if prior else "no penalty")] = {"dEa mean": mean, "dEa SD": sd, "max |dlnA|": mx}
tab = pd.DataFrame(tab).T.unstack(1)
tab
""")

nb.code(r"""
def get(step, arm, col):
    return float(tab.loc[step, (col, arm)])

PEN, FREE = "penalty", "no penalty"
P.number("pnRwgsFitRFiveDEaPrior", get("R5", PEN, "dEa mean"), -0.002265, -0.002255, "{:.5f}", "R5 dEa, penalty (eV)")
P.number("pnRwgsFitRFiveSDPrior", get("R5", PEN, "dEa SD"), 0.0000015, 0.0000025, "{:.6f}", "R5 dEa SD, penalty (eV)")
P.number("pnRwgsFitRFiveDlnAPrior", get("R5", PEN, "max |dlnA|"), 0.03615, 0.03625, "{:.4f}", "R5 max |dlnA|, penalty")
P.number("pnRwgsFitRFiveDEaFree", get("R5", FREE, "dEa mean"), -0.002275, -0.002265, "{:.5f}", "R5 dEa, no penalty (eV)")
P.number("pnRwgsFitRFiveSDFree", get("R5", FREE, "dEa SD"), 0.0000095, 0.0000105, "{:.6f}", "R5 dEa SD, no penalty (eV)")
P.number("pnRwgsFitRFiveDlnAFree", get("R5", FREE, "max |dlnA|"), 0.03645, 0.03655, "{:.4f}", "R5 max |dlnA|, no penalty")
P.number("pnRwgsFitRSixDEaPrior", get("R6", PEN, "dEa mean"), -0.4285, -0.4275, "{:.3f}", "R6 dEa, penalty (eV)")
P.number("pnRwgsFitRSixSDPrior", get("R6", PEN, "dEa SD"), 0.0865, 0.0875, "{:.3f}", "R6 dEa SD, penalty (eV)")
P.number("pnRwgsFitRSixDlnAPrior", get("R6", PEN, "max |dlnA|") * 1e5, 2.45, 2.55, "{:.1f}\\times10^{{-5}}",
         "R6 max |dlnA|, penalty")
P.number("pnRwgsFitRSixDEaFree", get("R6", FREE, "dEa mean"), -0.4365, -0.4355, "{:.3f}", "R6 dEa, no penalty (eV)")
P.number("pnRwgsFitRSixSDFree", get("R6", FREE, "dEa SD"), 0.0245, 0.0255, "{:.3f}", "R6 dEa SD, no penalty (eV)")
P.number("pnRwgsFitRSixDlnAFree", get("R6", FREE, "max |dlnA|"), 4.95, 5.05, "{:.1f}", "R6 max |dlnA|, no penalty")
P.number("pnRwgsFitRSevenDEaPrior", get("R7", PEN, "dEa mean"), -0.5515, -0.5505, "{:.3f}", "R7 dEa, penalty (eV)")
P.number("pnRwgsFitRSevenSDPrior", get("R7", PEN, "dEa SD"), 0.0735, 0.0745, "{:.3f}", "R7 dEa SD, penalty (eV)")
P.number("pnRwgsFitRSevenDlnAPrior", get("R7", PEN, "max |dlnA|") * 1e5, 2.95, 3.05, "{:.1f}\\times10^{{-5}}",
         "R7 max |dlnA|, penalty")
P.number("pnRwgsFitRSevenDEaFree", get("R7", FREE, "dEa mean"), -0.5845, -0.5835, "{:.3f}", "R7 dEa, no penalty (eV)")
P.number("pnRwgsFitRSevenSDFree", get("R7", FREE, "dEa SD"), 0.0135, 0.0145, "{:.3f}", "R7 dEa SD, no penalty (eV)")
P.number("pnRwgsFitRSevenDlnAFree", get("R7", FREE, "max |dlnA|"), 4.375, 4.385, "{:.2f}", "R7 max |dlnA|, no penalty")
P.claim("no-penalty arm: one fit ends on the ln A box (R6 at -5)", fits["summary"]["no_prior"]["n_at_bound"], 1, 1)
P.claim("penalty arm: no fit within 1e-9 of a bound", fits["summary"]["with_prior"]["n_at_bound"], 0, 0)
edge = min(FR.BOX_EA - abs(r["dEa"][i]) for r in fits["fit3"] if r["prior"] for i in FR.FIT)
print(f"penalty arm: closest barrier to the Ea box edge is {edge:.1e} eV inside it")
""")

nb.md(r"""
## What the prior on $\ln A$ does, and what it does not

Look at R6 and R7. With the penalty, $\ln A_6$ and $\ln A_7$ sit on their Eyring values to
$3\times10^{-5}$: the prior worked exactly as designed. Yet $E_{a,6}$ and $E_{a,7}$ are off by
0.29–0.57 eV and 0.40–0.60 eV, and differ from start to start. Without the penalty, $\ln A_6$
drifts toward the $-5$ box edge instead, and the barriers are just as wrong.

The reason is visible in the objective column: **all ten fits end at the same objective**,
whatever their R6 and R7 parameters. The gas data are flat along both steps. A prior on
$\ln A$ removes one of the two directions in each $(\ln A, E_a)$ pair, but the data were
already silent on the other one. With $\ln A$ pinned, $k = A e^{-E_a/k_BT}$ is set by
$E_a$ alone, and any $E_a$ that keeps the step fast enough fits equally well.
So the prior makes the prefactor *look* recovered while the barrier is not.
""")

nb.code(r"""
view = f3[["seed", "prior", "cost", "dEa R6", "dlnA R6", "dEa R7", "dlnA R7"]].copy()
view["ln(k6/k6 true) at 750 K"] = view["dlnA R6"] - view["dEa R6"] / (KB * 750)
view["ln(k7/k7 true) at 750 K"] = view["dlnA R7"] - view["dEa R7"] / (KB * 750)
cost_range = float(f3["cost"].max() - f3["cost"].min())
print(f"objective across all ten joint fits: {f3['cost'].min():.6f} to {f3['cost'].max():.6f} (range {cost_range:.1e})")
P.claim("all ten joint fits reach the same objective (range < 1e-4)", cost_range, 0.0, 1e-4)
P.claim("penalty arm: R6 barrier errors spread over > 0.2 eV",
        float(np.ptp(f3[f3.prior]["dEa R6"])), 0.2, 1.0)
view.round(5)
""")

nb.md(r"""
The last two columns show that every fit makes R6 and R7 *faster* than the truth at 750 K:
by factors of $e^{4.5}$ to $e^{9}$ with the penalty, and $e^{1}$ to $e^{7}$ without it. The data can say "fast enough", which is a one-sided
statement; they cannot say how fast.

### Live check: put R6 and R7 back at the truth

If the data are flat along R6 and R7, then moving those two barriers from the fitted values
back to the generating values should barely change the objective. We re-evaluate the joint
objective at the stored seed-0 optimum (penalty arm), then again with $E_{a,6}$ and
$E_{a,7}$ set to the truth and everything else unchanged. With the data block scaled by
$1/\sqrt{N}$, a change $\Delta$ in the objective is a change $2N\Delta$ in $\chi^2$.
""")

nb.code(r"""
def joint_cost(lA, Ea, use_prior):
    obs = {T: (np.array(data["per_T"][T]["y_obs"]), np.array(data["per_T"][T]["sigma"])) for T in temps}
    n = sum(o[0].size for o in obs.values())
    parts = [((R.pfr(lA, Ea, float(T), data["W"]) - obs[T][0]) / obs[T][1]).ravel() / np.sqrt(n) for T in temps]
    if use_prior:
        parts.append(np.sqrt(FR.PW / 3) / FR.PS * (lA[FR.FIT] - mk["logA"][FR.FIT]))
    return 0.5 * float(np.sum(np.concatenate(parts) ** 2)), n

rec = next(r for r in fits["fit3"] if r["seed"] == 0 and r["prior"])
lA, Ea = np.array(rec["logA"]), np.array(rec["Ea"])
c_fit, N = joint_cost(lA, Ea, True)
Ea_back = Ea.copy(); Ea_back[5:7] = mk["Ea"][5:7]
c_back, _ = joint_cost(lA, Ea_back, True)
dchi2 = 2 * N * (c_back - c_fit)
print(f"objective at the stored optimum: live {c_fit:.10f}, stored {rec['cost_final']:.10f}")
print(f"with Ea6, Ea7 at the truth: {c_back:.6f}  ->  delta chi2 = {dchi2:.3f} over N = {N} readings")
assert abs(c_fit - rec["cost_final"]) < 1e-9 and N == 200
P.claim("moving R6, R7 barriers to the truth costs < 3.84 in chi2", dchi2, 0.0, 3.84)
""")

nb.md(r"""
Moving two barriers by 0.29 and 0.40 eV changes $\chi^2$ by about half a unit over 200
readings, well below the 3.84 that would mark a 95% difference for one parameter. The gas
data cannot tell the fitted R6/R7 from the true ones. This is the correct reading of the
R6 rows of Table `rwgs_v2`: R6 and R7 are not determined by these data, with or without the
prior. (The archived "R6 with penalty, $-0.012$ eV" was the luck of that run's start, not a
recovery; see rebuild log §4b.)

## Fig. `progressive_v2`(b)

`figures/build_progressive_tcat.py` (see notebook 03) draws both panels. In panel (b),
filled teal markers are these fits with equal site inventories; open grey markers are the
archived fits with inlet-inferred capacities, kept for comparison. Circles omit and squares
include the prefactor penalty. The vertical scale is linear within 0.0025 eV of zero.
""")

nb.code(r"""
import build_progressive_tcat as BP
from IPython.display import Image, display

co_rows, rwgs_rows = BP.load(ROOT)
out = ROOT / "results" / "figures"; out.mkdir(parents=True, exist_ok=True)
BP.plot(co_rows, rwgs_rows, out / "progressive_recovery_tcat.pdf", out / "progressive_recovery_tcat.png")
eq = pd.DataFrame([r for r in rwgs_rows if r["source"] == "TCAT fixed"])
P.claim("panel (b): 30 equal-site points (10 fits x 3 steps)", len(eq), 30, 30)
display(Image(str(out / "progressive_recovery_tcat.png")))
""")

nb.md(r"""
R5 forms a tight cluster just below zero for both site models. R6 and R7 scatter by tenths
of an eV in both, which is the "not determined" pattern again, not a difference between the
site models.

## Fig. `rwgs_reconciled`: the data behind these fits

`figures/build_rwgs_capacities_tcat.py` (shared with the data-generation notebook) draws the
archived campaign, whose site inventories were inferred at the inlet, next to the
regenerated one with equal inventories, and checks that the regenerated observations
reapply the archived standardized noise draws.
""")

nb.code(r"""
import build_rwgs_capacities_tcat as RC

archive, fixed = RC.load(ROOT)
RC.validate(archive, fixed)
conv = np.rint(RC.conversions(fixed))
print("CO2 conversion at 20 g, 700-800 K (%): archived", np.rint(RC.conversions(archive)), " regenerated", conv)
P.claim("regenerated 20 g conversions are 11/18/24/31/34%", float(np.abs(conv - [11, 18, 24, 31, 34]).max()), 0, 0)
RC.plot(archive, fixed, out / "rwgs_capacity_comparison_04.pdf", out / "rwgs_capacity_comparison_04.png")
display(Image(str(out / "rwgs_capacity_comparison_04.png")))
""")

nb.md(r"""
The two panels differ because the site model differs, not the kinetics: with equal
inventories, conversion at 20 g is lower at every temperature (11–34% against 12–36%). The
fits in this notebook use panel (b). Whatever the site model, this campaign measures one
rate constant well, $k_5$, and leaves R6 and R7 to the priors and the starts.

## Claims

Every number above that the paper prints is registered and written to
`results/paper_numbers/04_rwgs_recovery.json`; `pipeline/export_paper_numbers.py` turns it
into `\newcommand`s.
""")

nb.code(r"""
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
