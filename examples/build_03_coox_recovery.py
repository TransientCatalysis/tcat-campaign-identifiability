"""Author `03_coox_recovery.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_03_coox_recovery.py               # author, guard, execute (~15 s cold)
    python examples/build_03_coox_recovery.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "03_coox_recovery.ipynb", min_cells=27, min_markdown=13)

nb.md(r"""
# 3. CO oxidation: what a multistart fit can and cannot tell you

Paper: Table `coox_v2`, Fig. `progressive_v2`(a), the Arrhenius-versus-Eyring offset in
Sec. `res_netrates`, and the E1 + E8 refit in App. `e8_units`.

A single least-squares fit returns one point. To learn whether that point is *the* answer,
fit the same data from several starting guesses (a **multistart**) and compare the endings.
Two patterns matter, and this notebook shows both on the same CO-oxidation campaign:

* **Every start reaches the same objective.** Then there is one basin, at least among the
  starts tried. Any spread between the starts in the *parameters* is a flat direction of
  that basin, not a set of competing solutions.
* **A parameter ends where it started.** Then the data carry almost no information about
  it. Its fitted value is the start, which here is also the centre of its prior.

Neither pattern is a confidence interval. All starts fit one noise realisation, so the
spread between them says nothing about repeated experiments (notebook 05 does the interval
calculation with profiles).

Cold runtime: about 15 seconds. The 15 multistart fits (2–14 min each) are read from
`results/coox_levels_v3.jsonl`. Two cheap checks run live: one stored L4 optimum is
re-evaluated from scratch, and the E8 spectra of the two E1 + E8 modes are recomputed.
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
from tcat_ident import coox as C

P = PaperClaims("03_coox_recovery")
runs = [json.loads(line) for line in (ROOT / "results" / "coox_levels_v3.jsonl").read_text().splitlines()]
stored = json.loads((ROOT / "results" / "coox_levels_v3.json").read_text())
print(stored["protocol"])
print("generating barriers Ea1, Ea2, Ea3 (eV):", C.EA_TRUE)
""")

nb.md(r"""
## The protocol

The mechanism has three steps: CO adsorption (R1), O$_2$ dissociation (R2) and the surface
reaction CO\* + O\* (R3). Each fit estimates three $\ln A$ and three $E_a$. The priors are
weak: $\ln A \sim N(\ln(k_BT/h)|_{500\,\mathrm{K}}, 1)$, $E_{a,1}\sim N(0, 10^{-3})$, and
$E_{a,2}, E_{a,3} \sim N(E_\mathrm{init}, 0.5)$, where $E_\mathrm{init}$ is the start. Each
start shifts $E_{a,2}$ and $E_{a,3}$ from the truth by a uniform draw in $\pm 0.25$ eV
(`default_rng(1000 + seed)`), so the prior is centred on the start, not on the truth.

Three campaigns (levels) are fitted:

| Level | Data |
|---|---|
| L1 | 500 K gas profile (E1) |
| L3 | 450 and 550 K gas profiles (E2, E4) |
| L4 | L3 plus steady CO\* band amplitudes at 450 and 500 K (E9) |

L2 (E1 + the E8 isotope switch) uses a different likelihood and is treated at the end.

The archived study ran a fixed Adam budget. TCAT drives each start to a converged MAP with
bounded trust-region least squares (`scipy.optimize.least_squares`, TRF). The table below
shows every start: where $E_{a,3}$ began, where both barriers ended, and the data
discrepancy per reading, $\chi^2/N$ (prior penalty excluded).
""")

nb.code(r"""
def start(seed):
    rng = np.random.default_rng(1000 + seed)
    pert = rng.uniform(-0.25, 0.25, size=2)
    return np.array([0.0, max(C.EA_TRUE[1] + pert[0], 0.0), max(C.EA_TRUE[2] + pert[1], 0.0)])

rows = []
for r in sorted(runs, key=lambda r: (r["level"], r["seed"])):
    init = start(r["seed"])
    if "Ea_init" in r:
        np.testing.assert_allclose(r["Ea_init"], init, rtol=0, atol=1e-15)
    rows.append({"level": r["level"], "seed": r["seed"], "Ea2 start": init[1], "Ea2 fit": r["Ea_fit"][1],
                 "Ea3 start": init[2], "Ea3 fit": r["Ea_fit"][2],
                 "Ea3 moved": r["Ea_fit"][2] - init[2], "chi2/N": r["chi2_per_N"], "TRF status": r["status"]})
fits = pd.DataFrame(rows)
assert len(fits) == 15 and fits.groupby("level").size().eq(5).all()
fits.round(5)
""")

nb.md(r"""
Read the table level by level.

* **$\chi^2/N$ is the same for all five starts at every level** (the range is below
  $5\times10^{-4}$). The archive reported $\chi^2/N$ from 1.24 to $3.8\times10^6$ and classified
  starts as "recovered" or not by a cutoff. Those were unconverged runs, not distinct basins.
* **$E_{a,2}$ is determined.** In L1 it lands within 0.04 eV of the truth from every start.
  In L3 and L4 all ten starts agree to $10^{-5}$ eV, at 1.019 eV (see the offset section).
* **$E_{a,3}$ is not determined by the gas data.** In L1 and L3 it ends within a few meV of
  its start. The optimizer had no reason to move it, because the objective is flat along it.
  Adding the band amplitudes (L4) moves some starts, but five different $E_{a,3}$ values,
  0.51 to 0.79 eV, still explain the data equally well.

TRF status 3 means the step-size tolerance (`xtol`) stopped the fit. A step-size exit alone
does not prove stationarity, which is why the next cells check the objective directly.
""")

nb.code(r"""
spread = fits.groupby("level")["chi2/N"].agg(lambda s: float(s.max() - s.min()))
gas_move = float(fits[fits.level.isin(["L1", "L3"])]["Ea3 moved"].abs().max())
l4_move = float(fits[fits.level == "L4"]["Ea3 moved"].abs().max())
l34_ea2 = fits[fits.level.isin(["L3", "L4"])]["Ea2 fit"]
print("chi2/N range across starts:", spread.to_dict())
print(f"largest |Ea3 fit - start|: gas only (L1, L3) {gas_move:.4f} eV, L4 {l4_move:.4f} eV")
print(f"Ea2 across the ten L3/L4 starts: {l34_ea2.min():.6f} to {l34_ea2.max():.6f} eV")
for lv, s in spread.items():
    P.claim(f"{lv}: all starts reach the same chi2/N (range < 1e-3)", s, 0.0, 1e-3)
P.claim("gas-only fits move Ea3 less than 0.004 eV from its start", gas_move, 0.0, 0.004)
P.claim("all 15 fits returned with TRF status > 0", int((fits["TRF status"] > 0).sum()), 15, 15)
_ = P.number("pnCoFitLFourEaThreeMove", l4_move, 0.1765, 0.1775, "{:.3f}",
         "L4: largest Ea3 move from its prior-centred start (eV)")
""")

nb.md(r"""
### Live check: re-evaluate a stored optimum

Fourteen of the fifteen records were recovered from the run log, which did not record the
fitted $\ln A$. The L4 seed-4 record is complete. We rebuild its residual vector from the
regenerated data and the TCAT forward (two PFR integrations and two Harrick ladders) and
compare it with the stored $\chi^2$ and penalised objective.
""")

nb.code(r"""
import fit_coox_levels as FL

Cmod, data = FL._setup()
rec = next(r for r in runs if r["level"] == "L4" and r["seed"] == 4)
x = np.r_[rec["logA_fit"], rec["Ea_fit"]]
mu = np.r_[np.full(3, Cmod.eyring(500.0)), rec["Ea_init"]]
sd = np.r_[np.ones(3), 1e-3, 0.5, 0.5]
res, n = FL.residuals(x, FL.LEVELS["L4"], mu, sd, Cmod, data)
chi2_live, obj_live = float(np.sum(res[:n] ** 2)), float(np.sum(res ** 2))
print(f"chi2 live {chi2_live:.10f}  stored {rec['chi2']:.10f}   (N = {n})")
print(f"objective live {obj_live:.10f}  stored {rec['objective']:.10f}")
assert n == rec["n_points"] == 81
# relative 1e-9: the recomputation agrees to ~1e-10 across platforms (macOS vs Linux CI)
assert abs(chi2_live - rec["chi2"]) < 1e-9 * abs(rec["chi2"]) and abs(obj_live - rec["objective"]) < 1e-9 * abs(rec["objective"])
""")

nb.md(r"""
## Table `coox_v2`

Each entry is computed from the five starts of a level: the mean absolute barrier error and
the population standard deviation across starts, and the mean $\chi^2/N$. The spread is
between optimizer starts on one dataset. It is not a measurement uncertainty.
""")

nb.code(r"""
truth = np.asarray(C.EA_TRUE)
table = []
for lv in ("L1", "L3", "L4"):
    ok = [r for r in runs if r["level"] == lv and r["ok"]]
    err = np.abs(np.array([r["Ea_fit"] for r in ok]) - truth)
    np.testing.assert_allclose(err, [r["abs_dEa"] for r in ok], rtol=0, atol=1e-14)
    row = {"level": lv, "returned": len(ok), "|dEa2| mean": err[:, 1].mean(), "|dEa2| SD": err[:, 1].std(),
           "|dEa3| mean": err[:, 2].mean(), "|dEa3| SD": err[:, 2].std(),
           "chi2/N": float(np.mean([r["chi2_per_N"] for r in ok]))}
    s = stored["summary"][lv]
    np.testing.assert_allclose([row["|dEa2| mean"], row["|dEa3| mean"], row["|dEa2| SD"], row["|dEa3| SD"], row["chi2/N"]],
                               [s["mean_abs_dEa"][1], s["mean_abs_dEa"][2], s["std_abs_dEa"][1], s["std_abs_dEa"][2],
                                s["mean_chi2_per_N"]], rtol=1e-12)
    table.append(row)
tab = pd.DataFrame(table).set_index("level")
tab
""")

nb.code(r"""
T = tab.to_dict("index")
for lv, name in (("L1", "LOne"), ("L3", "LThree"), ("L4", "LFour")):
    P.number(f"pnCoFit{name}Returned", T[lv]["returned"], 5, 5, "{:.0f}", f"{lv}: fits returned (of 5)")
P.number("pnCoFitLOneDEaTwo", T["L1"]["|dEa2| mean"], 0.0105, 0.0115, "{:.3f}", "L1 mean |dEa2| (eV)")
P.number("pnCoFitLOneDEaTwoSD", T["L1"]["|dEa2| SD"], 0.0125, 0.0135, "{:.3f}", "L1 SD |dEa2| (eV)")
P.number("pnCoFitLOneDEaThree", T["L1"]["|dEa3| mean"], 0.1335, 0.1345, "{:.3f}", "L1 mean |dEa3| (eV)")
P.number("pnCoFitLOneDEaThreeSD", T["L1"]["|dEa3| SD"], 0.0715, 0.0725, "{:.3f}", "L1 SD |dEa3| (eV)")
P.number("pnCoFitLOneChi", T["L1"]["chi2/N"], 0.5735, 0.5745, "{:.3f}", "L1 mean chi2/N")
P.number("pnCoFitLThreeDEaTwo", T["L3"]["|dEa2| mean"], 0.038155, 0.038165, "{:.5f}", "L3 mean |dEa2| (eV)")
P.number("pnCoFitLThreeDEaTwoSD", T["L3"]["|dEa2| SD"], 0.000005, 0.000015, "{:.5f}", "L3 SD |dEa2| (eV)")
P.number("pnCoFitLThreeDEaThree", T["L3"]["|dEa3| mean"], 0.1335, 0.1345, "{:.3f}", "L3 mean |dEa3| (eV)")
P.number("pnCoFitLThreeDEaThreeSD", T["L3"]["|dEa3| SD"], 0.0705, 0.0715, "{:.3f}", "L3 SD |dEa3| (eV)")
P.number("pnCoFitLThreeChi", T["L3"]["chi2/N"], 1.0255, 1.0265, "{:.3f}", "L3 mean chi2/N")
P.number("pnCoFitLFourDEaTwo", T["L4"]["|dEa2| mean"], 0.0381635, 0.0381645, "{:.6f}", "L4 mean |dEa2| (eV)")
P.number("pnCoFitLFourDEaTwoSD", T["L4"]["|dEa2| SD"], 0.0000025, 0.0000035, "{:.6f}", "L4 SD |dEa2| (eV)")
P.number("pnCoFitLFourDEaThree", T["L4"]["|dEa3| mean"], 0.0715, 0.0725, "{:.3f}", "L4 mean |dEa3| (eV)")
P.number("pnCoFitLFourDEaThreeSD", T["L4"]["|dEa3| SD"], 0.0855, 0.0865, "{:.3f}", "L4 SD |dEa3| (eV)")
P.number("pnCoFitLFourChi", T["L4"]["chi2/N"], 0.9805, 0.9815, "{:.3f}", "L4 mean chi2/N")

l1_runs = [r for r in runs if r["level"] == "L1"]
n_e1 = int(np.size(data["E1"]["y_meas"]))
chi2_e1 = float(np.mean([r["chi2_per_N"] for r in l1_runs])) * n_e1
P.number("pnCoFitEOneN", n_e1, 30, 30, "{:.0f}", "E1 readings")
_ = P.number("pnCoFitEOneChiSq", chi2_e1, 17.205, 17.215, "{:.2f}", "E1 (L1) chi2 at the converged MAP")
""")

nb.md(r"""
The L4 row differs from the one printed in the paper at Overleaf `c3b6d05` (4/5 returned,
$0.038165\pm0.000003$, $0.088\pm0.089$). That row was built when the fifth L4 start had
failed in the forward calculation. The rerun of seed 4 converged (it rejected four trial
points on forward failure and finished on `xtol`). Seed 4 also moved $E_{a,3}$ the most of
any start, from 0.565 to 0.742 eV, which lowers the mean $|\Delta E_{a,3}|$ to 0.072 eV. The
largest L4 move is now 0.177 eV, not 0.164 eV.

## Why $E_{a,2}$ comes out 0.038 eV high at two temperatures

L3 and L4 put $E_{a,2}$ at 1.019 eV, against a generating value of 0.981 eV, with all ten
starts agreeing to $10^{-5}$ eV. That is not noise or a bad optimum. It is a model-form
mismatch. The generator uses an Eyring prefactor, $k = (k_BT/h)\,e^{-E_a/k_BT}$, while the
fit uses a temperature-independent Arrhenius $A$. Fitting $\ln k = \ln A - E/k_BT$ through
the exact Eyring rate constants at 450 and 550 K gives an apparent barrier larger by

$$\Delta E = k_B \frac{\ln(550/450)}{1/450 - 1/550}.$$

The noisy reactor fits give a shift of the same sign and size. The one-temperature fit
(L1) has no such offset, because at one temperature $A$ absorbs the whole prefactor.
""")

nb.code(r"""
KB = C.KB_EV
analytic = KB * np.log(550 / 450) / (1 / 450 - 1 / 550)
ea2_multi = float(l34_ea2.mean())
offset = ea2_multi - C.EA_TRUE[1]
# the same number from an explicit two-point Arrhenius fit to Eyring rate constants
Ts = np.array([450.0, 550.0])
lnk = np.array([C.eyring(T) for T in Ts]) - C.EA_TRUE[1] / (KB * Ts)
slope = np.polyfit(-1 / (KB * Ts), lnk, 1)[0]
assert abs(slope - C.EA_TRUE[1] - analytic) < 1e-10
print(f"analytic Arrhenius-vs-Eyring offset (450/550 K): {analytic:.5f} eV")
print(f"L3/L4 fitted Ea2 {ea2_multi:.5f} eV, offset {offset:+.5f} eV")
P.number("pnCoFitEaTwoMultiT", ea2_multi, 1.0185, 1.0195, "{:.3f}", "L3/L4 fitted Ea2 (eV)")
P.number("pnCoFitEyringOffset", offset, 0.0375, 0.0385, "{:.3f}", "L3/L4 Ea2 minus generating value (eV)")
_ = P.number("pnCoFitEyringAnalytic", analytic, 0.04275, 0.04285, "{:.4f}",
         "analytic Arrhenius-vs-Eyring barrier shift, 450/550 K (eV)")
""")

nb.md(r"""
The fitted shift (0.038 eV) is a little smaller than the exact two-point value (0.043 eV).
The reactor data do not measure the R2 rate constant directly at the two temperatures; they
measure outlet compositions that depend on all three steps and on the bed. So the analytic
number gives the direction and scale, not the exact value.

## E1 + E8 (level L2): two modes, then one

E8 is a 500 K ¹²CO→¹³CO switch read by IR absorbance. App. `e8_units` shows that, with a
dimensionally consistent reactor, the surface label simply follows gas washout. So E8
should add almost nothing about the kinetics. The refit tests this.

`pipeline/fit_e1_e8.py` profiles $E_{a,3}$ on a 0.05 eV grid (the other parameters
re-optimised at each point) for three likelihoods: E1 alone, E1 + E8 with the absorbance
scale factor (gain) fixed at 1, and E1 + E8 with a free log gain. Clipped absorbances (46 of
180) enter through a censored term. `pipeline/refine_e1_e8.py` then resamples each local
minimum on a 0.01 eV grid. A profile is a cleaner multistart: instead of five random starts,
every value of $E_{a,3}$ is a start, and the plot shows where the basins are.
""")

nb.code(r"""
coarse = json.loads((ROOT / "results" / "fit_e1_e8_v3.json").read_text())
fine = json.loads((ROOT / "results" / "fit_e1_e8_refined_v3.json").read_text())
e8 = json.loads((ROOT / "results" / "e8_switch_v3.json").read_text())
P.claim("E8 readings clipped at zero", e8["n_clipped"], 46, 46)
P.number("pnEEightThetaCO", 100 * e8["steady_state"]["theta"][1], 98.8, 99.0, "{:.1f}",
         "E8 steady CO* coverage at 500 K (%)")
P.number("pnEEightInventoryPct", 100 * e8["inventory_ratio_COstar_to_gasCO"], 0.38, 0.39, "{:.3f}",
         "E8 surface CO inventory as % of gas CO holdup")
P.number("pnEEightWashoutSigma", e8["physical_vs_washout_max_absorbance_sigma"], 0.07, 0.08, "{:.3f}",
         "E8 largest absorbance difference from ideal washout (sigma)")
prof =pd.DataFrame({o["mode"]: [p["pen_nll"] for p in o["profile"]] for o in coarse["results"]},
                    index=pd.Index(coarse["grid"], name="Ea3 (eV)"))
(prof - prof.min()).round(4).T
""")

nb.md(r"""
The rows give the penalised negative log-likelihood above each profile's own minimum. E1
alone has one broad minimum near 0.80 eV: across 0.55–1.0 eV it rises by less than 0.13,
far below the 1.92 (half of 3.84) that would bound $E_{a,3}$. With the gain fixed, E8 adds a
second, narrow minimum at 1.10 eV that is slightly *lower* than the broad one. With a free
gain, the narrow minimum disappears and the profile again looks like E1 alone.

On the fine grids, the two flat minima are noisy at the level of about $10^{-3}$ in the
objective (the inner fits and the censored E8 terms are not smooth to that level). A
three-point quadratic through the lowest points then measures noise, not curvature. The
next cell compares that estimate with a quadratic fitted to the whole fine window.
""")

nb.code(r"""
est = []
for o in fine["results"]:
    g = np.array([r["Ea3"] for r in o["rows"]]); v = np.array([r["pen_nll"] for r in o["rows"]])
    a, b, c = np.polyfit(g, v, 2)
    est.append({"mode": o["mode"], "window": f"{g[0]:.2f}-{g[-1]:.2f}",
                "3-pt min": o["Ea3_min"], "3-pt SD": 1 / np.sqrt(o["curvature_per_eV2"]),
                "window min": -b / (2 * a), "window SD": 1 / np.sqrt(2 * a),
                "window NLL min": c - b * b / (4 * a), "3-pt NLL min": o["pen_nll_min"],
                "roughness": float(np.std(np.diff(v, 2))), "ln k3 (3-pt)": o["ln_k3_at_min"]})
est = pd.DataFrame(est)
est.round(4)
""")

nb.md(r"""
"SD" here is $1/\sqrt{\text{profile curvature}}$, the local posterior standard deviation for
one noise realisation (the same quantity as the inverse-Hessian SD in the appendix).

* **E1 alone** is smooth (roughness $10^{-5}$); both estimates agree: $0.801 \pm 0.491$ eV.
* **Fixed gain, narrow mode**: $1.100 \pm 0.054$ eV from the three-point fit. This profile is
  steep and asymmetric, so the three-point fit is the right local measure there.
* **Fixed gain, broad mode** and **free gain**: the profiles are flat to within the noise, so
  we report the window quadratic, at two decimals: $0.81 \pm 0.65$ and $0.80 \pm 0.45$ eV.
  The free-gain SD is close to the E1-alone SD: once the gain is free, E8 adds little local
  information about $E_{a,3}$.

The broad mode cannot be placed better than "0.80 to 0.84 eV", so its R3 rate constant is
uncertain by a factor of about two, and so is the ratio of the two modes' rate constants.
""")

nb.code(r"""
e1 = est[est["mode"] == "E1"].iloc[0]
hi = est[(est["mode"] == "known_gain") & (est["3-pt min"] > 1.0)].iloc[0]
lo = est[(est["mode"] == "known_gain") & (est["3-pt min"] < 1.0)].iloc[0]
fr = est[est["mode"] == "free_gain"].iloc[0]
P.number("pnCoFitEEightEOneEaThree", e1["3-pt min"], 0.8005, 0.8015, "{:.3f}", "E1 alone: Ea3 at the profile minimum (eV)")
P.number("pnCoFitEEightEOneSD", e1["3-pt SD"], 0.4905, 0.4915, "{:.3f}", "E1 alone: local SD of Ea3 (eV)")
P.claim("E1 alone: window and 3-pt SD agree to 0.001 eV", abs(e1["3-pt SD"] - e1["window SD"]), 0.0, 0.001)
P.number("pnCoFitEEightHighEaThree", hi["3-pt min"], 1.0995, 1.1005, "{:.3f}", "E1+E8 fixed gain: narrow mode Ea3 (eV)")
P.number("pnCoFitEEightHighSD", hi["3-pt SD"], 0.0535, 0.0545, "{:.3f}", "E1+E8 fixed gain: narrow-mode local SD (eV)")
P.number("pnCoFitEEightLowEaThree", lo["window min"], 0.805, 0.815, "{:.2f}", "E1+E8 fixed gain: broad mode Ea3 (eV)")
P.number("pnCoFitEEightLowSD", lo["window SD"], 0.645, 0.655, "{:.2f}", "E1+E8 fixed gain: broad-mode local SD (eV)")
dnll = lo["3-pt NLL min"] - hi["3-pt NLL min"]
P.number("pnCoFitEEightDeltaNLL", dnll, 0.195, 0.205, "{:.2f}", "E1+E8 fixed gain: NLL(broad) - NLL(narrow)")
P.claim("narrow mode is the lower one", dnll > 0, 1, 1)
P.number("pnCoFitEEightFreeEaThree", fr["window min"], 0.795, 0.805, "{:.2f}", "E1+E8 free gain: Ea3 (eV)")
P.number("pnCoFitEEightFreeSD", fr["window SD"], 0.445, 0.455, "{:.2f}", "E1+E8 free gain: local SD (eV)")
P.claim("free gain: a single minimum on the coarse profile",
        len(next(o for o in coarse["results"] if o["mode"] == "free_gain")["minima"]), 1, 1)
broad = next(o for o in fine["results"] if o["mode"] == "known_gain" and o["centre"] < 1.0)["rows"]
ratio = np.exp([lo["ln k3 (3-pt)"] - hi["ln k3 (3-pt)"],
                np.interp(lo["window min"], [r["Ea3"] for r in broad], [r["ln_k3_fwd"] for r in broad])
                - hi["ln k3 (3-pt)"]])
print("ratio of forward R3 rate constants at 500 K, broad/narrow mode:", np.round(ratio, 0))
P.claim("k3 ratio between the modes is 1e2 to 1e4", float(ratio.min()), 1e2, 1e4)
""")

nb.md(r"""
### Live check: the two fixed-gain modes differ mostly by a gain

If the narrow mode exists only because the gain is fixed, then rescaling its predicted
spectrum by one constant should make it match the broad mode's spectrum. We recompute both
E8 spectra (180 absorbances each, before clipping) from the stored polished parameters,
fit the single scale factor by least squares, and measure the largest remaining difference
in units of the absorbance noise, $\sigma = 0.01$.
""")

nb.code(r"""
import fit_e1_e8 as F8

ctx = F8._ctx()
modes = next(o for o in coarse["results"] if o["mode"] == "known_gain")["minima"]
S = [np.asarray(ctx[1].switch(np.array(m["lnA"]), np.array(m["Ea"]))["S"]) for m in modes]
for m in modes:   # the stored penalised NLL is reproduced at each polished mode
    r = F8.residuals(np.r_[m["lnA"], m["Ea"]], "known_gain", *ctx)
    assert abs(0.5 * float(np.sum(r ** 2)) - m["pen_nll"]) < 1e-9 * max(1.0, abs(m["pen_nll"]))
S_lo, S_hi = S if modes[0]["Ea"][2] < modes[1]["Ea"][2] else S[::-1]
gain = float(np.sum(S_lo * S_hi) / np.sum(S_hi * S_hi))
raw, scaled = (float(np.max(np.abs(g * S_hi - S_lo)) / ctx[1].SIG) for g in (1.0, gain))
print(f"Ea3 of the two modes: {sorted(m['Ea'][2] for m in modes)}")
print(f"before rescaling: max difference {raw:.3f} sigma; best gain {gain:.5f}; after: {scaled:.4f} sigma")
P.number("pnCoFitEEightGain", gain, 1.00175, 1.00185, "{:.4f}", "gain that maps the narrow-mode spectrum onto the broad one")
_ = P.number("pnCoFitEEightGainSigma", scaled, 0.00115, 0.00125, "{:.4f}", "max spectral difference after that gain (sigma)")
""")

nb.md(r"""
A 0.18% change of gain brings the two spectra to within about a thousandth of a noise
standard deviation, although their R3 rate constants differ by a factor of several hundred.
The E8 spectra carry the absolute band amplitude, not the R3 rate. With a fixed gain the
optimizer can trade a small amplitude error for a large kinetic change, which is where the
narrow mode comes from. Freeing the gain removes it.

### Main text L627: how different are the two rates, and how close are the label paths?

The broad mode is so flat that the ratio of the R3 rate constants depends on where along it
we stand. The next cell takes every point of the refined broad-mode profile whose objective
is within 0.01 of that profile's lowest point. At each point it recomputes the surface
$^{13}$CO\* label fraction at the ten E8 acquisition times, and compares it with the
narrow-mode optimum.
""")

nb.code(r"""
kg = [o for o in fine["results"] if o["mode"] == "known_gain"]
nar = min(next(o for o in kg if o["centre"] > 1.0)["rows"], key=lambda r: r["pen_nll"])
brd = next(o for o in kg if o["centre"] < 1.0)["rows"]
floor = min(r["pen_nll"] for r in brd)
xn = np.array(nar["x"]); b_n = ctx[1].switch(xn[:3], xn[3:6])["b"]
flat = []
for r in brd:
    if r["pen_nll"] <= floor + 0.01:
        x = np.array(r["x"]); b = ctx[1].switch(x[:3], x[3:6])["b"]
        flat.append({"Ea3": r["Ea3"], "NLL - min": r["pen_nll"] - floor,
                     "k3 ratio": float(np.exp(r["ln_k3_fwd"] - nar["ln_k3_fwd"])),
                     "max |label diff|": float(np.max(np.abs(b - b_n)))})
flat = pd.DataFrame(flat)
print(f"narrow mode at {nar['Ea3']:.3f} eV; broad-mode points within 0.01 of its minimum: "
      f"{flat['Ea3'].min():.2f}-{flat['Ea3'].max():.2f} eV")
P.claim("k3 ratio exceeds 100 everywhere on the flat broad mode", float(flat["k3 ratio"].min()), 100, 1e5)
P.claim("label fractions agree within 2e-5 at the ten times, everywhere on it", float(flat["max |label diff|"].max()), 0, 2e-5)
flat.round(6)
""")

nb.md(r"""
Across that flat stretch the ratio runs from about $10^2$ to about $3\times10^3$. So the
robust statement is "more than two orders of magnitude", and "more than three" holds only at
the low-energy end. The label fractions agree to within $2\times10^{-5}$ at every point.

## Fig. `progressive_v2`

`figures/build_progressive_tcat.py` is the paper's `scripts/build_progressive.py` with the
CO-oxidation input re-pinned to the 15-fit file and L4 labelled 5/5. Panel (a) plots the
absolute errors per start: circles R2, squares R3. The shaded column is the archived E1 + E8
fits under the prescribed isotope relaxation, kept as in the paper. Panel (b) is RWGS
(notebook 04).
""")

nb.code(r"""
import build_progressive_tcat as BP
from IPython.display import Image

co_rows, rwgs_rows = BP.load(ROOT)
out = ROOT / "results" / "figures"; out.mkdir(parents=True, exist_ok=True)
BP.plot(co_rows, rwgs_rows, out / "progressive_recovery_tcat.pdf", out / "progressive_recovery_tcat.png")
tcat = pd.DataFrame([r for r in co_rows if r["source"] == "TCAT"])
P.claim("panel (a): 30 TCAT points (3 levels x 5 starts x 2 barriers)", len(tcat), 30, 30)
Image(str(out / "progressive_recovery_tcat.png"))
""")

nb.md(r"""
In panel (a) the R2 circles collapse to one point at L3 and L4 (the 0.038 eV model-form
offset), while the R3 squares keep the spread of their starts. That spread is the
"parameter stays at its start" pattern, not a range of recovered values.

## Claims

Every number above that the paper prints is registered and written to
`results/paper_numbers/03_coox_recovery.json`; `pipeline/export_paper_numbers.py` turns it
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
