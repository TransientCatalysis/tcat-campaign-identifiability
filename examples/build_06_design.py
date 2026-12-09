"""Author `06_design.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_06_design.py               # author, guard, execute (~30 s cold)
    python examples/build_06_design.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "06_design.ipynb", min_cells=23, min_markdown=11)

nb.md("""
# 6. Experimental design: where and when to measure, at a fixed number of readings

Paper: the front-loading comparison at 550 K (Sec. `res_netrates`, the two paragraphs after
Fig. `synthetic_v2`; Sec. `disc_design`; Conclusions), Fig. `design_obs`, Table
`timescale_ladder` and the turnover times and $D_s$ statements of Sec. `disc_timescales`.

Notebook 02 measured how much Fisher information a fixed set of designs carries. Design turns
the question around: **given a budget of readings, where should they go?** A reading earns its
place by how much it changes the predictions, in noise units, when the parameter of interest
moves. Two readings of equal cost can differ by orders of magnitude in what they tell us.

This notebook works through three cases:

- **A.** Where along the catalyst bed to sample the gas at 550 K (catalyst loading).
- **B.** Which transient responses a synthetic CO-oxidation experiment produces, and which of
  them are physically validated (Fig. `design_obs`).
- **C.** What temperature does to turnover, exchange and signal size in RWGS
  (Table `timescale_ladder`), and what is still missing for the $D_s$ design calculation.

Cold runtime: about 30 seconds. Stored results are read from `results/`. The 550 K sensitivities
(ten plug-flow solves, about 12 s) and the six ladder points (a few seconds) are recomputed live.
""")

nb.code("""
import hashlib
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
from tcat_ident import rwgs as R

P = PaperClaims("06_design")
front = json.loads((ROOT / "results" / "front_loading_v3.json").read_text())
ladder = json.loads((ROOT / "results" / "timescale_ladder_v3.json").read_text())
T0 = time.time()
""")

nb.md("""
## Part A: sampling near the reaction front at 550 K

At 550 K with a 50:50 CO:O$_2$ feed, CO is used up within the first few grams of catalyst. A
conventional loading series (1, 2, 5, 10, 20, 30, 50, 70, 100 g) puts eight of its nine
points downstream of that front, where the outlet is fully converted and no longer responds to
the kinetics. A front-focused series (0.25–4 g, ten loadings) samples the region where the
composition is still changing.

`pipeline/front_loading.py` compares the two by the Fisher information about the R2 barrier,
$E_{a,2}$, at the generating kinetics, in two ways:

- **diagonal**: $F_{22}$, the information when $E_{a,3}$ is held at its true value;
- **projected**: the Schur complement $F_{22} - F_{23}^2/F_{33}$, the information left about
  $E_{a,2}$ when $E_{a,3}$ is fitted jointly. It removes the part of the R2 sensitivity that an
  R3 change could mimic.

To keep the comparison at equal measurement count, each of the ten front loadings is dropped in
turn and the remaining nine are compared with the nine conventional ones.

Two noise models are evaluated. The **campaign GC law**, $\\sigma_i=\\max(0.01|\\hat y_i|,10^{-4})$
at the generating values, is the one the synthetic data use. A **common** $\\sigma=0.005$ on
every gas reading is the model that reproduces the archived numbers (rebuild log §1).
""")

nb.code("""
c5 = front["common_sigma_0.005"]
summary = pd.DataFrame({
    "GC law max(0.01|y|, 1e-4)": [front["diag_ratio_full"], *front["diag_9v9_range"],
                                  front["proj_ratio_full"], front["proj_9v9_min"]],
    "common sigma = 0.005": [c5["diag_ratio_full"], *c5["diag_9v9_range"],
                             c5["proj_ratio_full"], c5["proj_9v9_min"]],
}, index=["diagonal, 10 front vs 9 conv", "diagonal, 9 v 9 min", "diagonal, 9 v 9 max",
          "projected, 10 front vs 9 conv", "projected, 9 v 9 min"])
summary.round(2)
""")

nb.md("""
Under either noise model, every nine-point front subset carries more R2 information than the
nine conventional loadings, by a factor of at least 3.5. Fitting $E_{a,3}$ jointly makes the
advantage *larger* (projected gains of 11–75): the conventional design's small R2 signal is
mostly a direction R3 can also produce, so little survives the projection.

### Live check: recompute the sensitivities

The pipeline script writes its output when imported, so the notebook repeats its few lines
here instead: central differences ($h = 10^{-5}$ eV) of the 550 K outlet compositions, with
Eyring prefactors at the generating kinetics. The raw derivatives are computed once and
divided by each noise model.
""")

nb.code("""
T, H = 550.0, 1e-5
W_CONV = [1., 2., 5., 10., 20., 30., 50., 70., 100.]
W_FRONT = [0.25, 0.5, 0.75, 1., 1.5, 2., 2.5, 3., 3.5, 4.]
lA = np.full(3, C.eyring(T))

def raw_sens(W):
    y0 = C.pfr(lA, C.EA_TRUE, T, W)
    D = []
    for j in (1, 2):
        e = np.zeros(3); e[j] = H
        D.append((C.pfr(lA, C.EA_TRUE + e, T, W) - C.pfr(lA, C.EA_TRUE - e, T, W)) / (2 * H))
    return y0, np.stack(D, -1)                       # (n_W, 3 gases), (n_W, 3 gases, 2 params)

def info(S):
    J = S.reshape(-1, 2); F = J.T @ J
    return F[0, 0], F[0, 0] - F[0, 1] ** 2 / F[1, 1]

def ratios(Sc, Sf):
    (dc, pc), (df, pf) = info(Sc), info(Sf)
    sub = [info(np.delete(Sf, i, axis=0)) for i in range(len(W_FRONT))]
    return {"diag_full": df / dc, "diag_9v9": np.array([s[0] for s in sub]) / dc,
            "proj_full": pf / pc, "proj_9v9": np.array([s[1] for s in sub]) / pc}

t = time.time()
yc, Dc = raw_sens(W_CONV)
yf, Df = raw_sens(W_FRONT)
law = lambda y: np.maximum(0.01 * np.abs(y), 1e-4)[..., None]
live = ratios(Dc / law(yc), Df / law(yf))
live5 = ratios(Dc / 0.005, Df / 0.005)
print(f"ten PFR solves in {time.time() - t:.0f} s")
np.testing.assert_allclose(live["diag_9v9"], front["diag_ratio_9v9"], rtol=1e-4)
np.testing.assert_allclose(live["proj_9v9"], front["proj_ratio_9v9"], rtol=1e-4)
np.testing.assert_allclose([live["diag_full"], live["proj_full"]],
                           [front["diag_ratio_full"], front["proj_ratio_full"]], rtol=1e-4)
np.testing.assert_allclose([live5["diag_full"], live5["diag_9v9"].min(), live5["diag_9v9"].max(),
                            live5["proj_full"], live5["proj_9v9"].min()],
                           [c5["diag_ratio_full"], *c5["diag_9v9_range"], c5["proj_ratio_full"],
                            c5["proj_9v9_min"]], rtol=1e-4)
print("live ratios match the stored results under both noise models (to 1e-4; Linux x86 differs by ~2e-5)")
""")

nb.md("""
### Where the information sits

Summing the squared standardised R2 sensitivities over the three gases gives each loading's
share of $F_{22}$. Under both noise models, the readings that are still changing carry the
information; loadings where CO is exhausted carry almost none.
""")

nb.code("""
def per_loading(D, y, sig):
    S = D[..., 0] / (sig(y) if callable(sig) else sig)
    return (S ** 2).sum(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
for ax, (lab, sig) in zip(axes, [("GC law", lambda y: law(y)[..., 0]), ("common σ = 0.005", 0.005)]):
    ax.semilogy(W_CONV, per_loading(Dc, yc, sig), "o-", label="conventional (9)")
    ax.semilogy(W_FRONT, per_loading(Df, yf, sig), "s-", label="front-focused (10)")
    ax.set_xscale("log"); ax.set(xlabel="catalyst loading (g)", ylabel="R2 information per loading (eV$^{-2}$)", title=lab)
    ax.legend()
plt.show()
print("front loadings:", W_FRONT)
print("CO mole fraction at the front loadings:", np.array2string(yf[:, 0], precision=3))
print("9-v-9 diagonal ratio when each front loading is dropped:", np.round(live["diag_9v9"], 2))
""")

nb.md("""
The regenerated front sits upstream of its archived position: CO is exhausted by 3.5 g, so
dropping 3.5 or 4 g costs nothing, while dropping 3.0 g, the last loading inside the front,
costs the most (the 9-v-9 minimum, 3.48 under the GC law). In the archived forward calculation
11% CO was still left at 3.5 g. The conclusion does not depend on that detail: every subset still beats the
conventional series.

**Which numbers does the paper print?** Sec. `res_netrates` (main.tex L552–L554) reports the
GC-law diagonal range first, the common-$\\sigma$ range second, and the GC-law projected gains.
All of these are registered below. The archived figures (14.55, 3.95–14.55, 73.02, ≥ 11.99) were
computed with the common $\\sigma$; TCAT reproduces them under that model as 14.56, 3.95–14.56,
75.18 and ≥ 12.70.
""")

nb.code("""
P.claim("conventional design: nine loadings", len(W_CONV), 9, 9)
P.claim("front-focused design: ten loadings", len(W_FRONT), 10, 10)
P.number("pnDesignFrontDiagLawMin", front["diag_9v9_range"][0], 3.475, 3.485, "{:.2f}",
         "9-v-9 R2 diagonal gain, GC law, minimum")
P.number("pnDesignFrontDiagLawMax", front["diag_9v9_range"][1], 6.765, 6.775, "{:.2f}",
         "9-v-9 R2 diagonal gain, GC law, maximum")
P.number("pnDesignFrontDiagCommonMin", c5["diag_9v9_range"][0], 3.945, 3.955, "{:.2f}",
         "9-v-9 R2 diagonal gain, common sigma 0.005, minimum")
P.number("pnDesignFrontDiagCommonMax", c5["diag_9v9_range"][1], 14.55, 14.65, "{:.1f}",
         "9-v-9 R2 diagonal gain, common sigma 0.005, maximum")
P.number("pnDesignFrontProjLawFull", front["proj_ratio_full"], 42.35, 42.45, "{:.1f}",
         "R3-projected R2 gain, all ten front loadings, GC law")
P.number("pnDesignFrontProjLawMin", front["proj_9v9_min"], 11.25, 11.35, "{:.1f}",
         "R3-projected R2 gain, nine-point subsets, GC law, minimum")
P.claim("every 9-point front subset beats the conventional nine (both noise models)",
        min(live["diag_9v9"].min(), live5["diag_9v9"].min()), 1.0, 1e9)
""")

nb.md("""
## Part B: transient responses in Fig. `design_obs`

Fig. `design_obs` shows four candidate transient observables for CO oxidation. They differ in
what they could add, and in whether the trace itself is trustworthy:

- **(a) E7, 450 K CSTR feed switch** (50% → 5% CO). The modeled CO\\* band falls far more than
  the noise, but the archived update returns zero CO coverage at the end of the trace, while the
  surface balance at that gas composition gives a nearly covered surface. The trace is therefore
  not a validated switch time.
- **(b) E9, feed-composition sweeps** at 450 and 500 K, up and down. The warm-started curves
  separate, but the prescribed-gas surface balance has a single physical root; the separation
  is numerical.
- **(c) E8, CO isotope switch** at 500 K. The physical surface label (circles) follows ideal gas
  washout ($\\tau = 12.5$ s) because CO\\* exchanges with the gas in about $10^{-11}$ s. The
  archived 76.9 s relaxation was a prescription, not a consequence of the mechanism.
- **(d) E8b, oxygen isotope switch** at 420 K, 5% CO, with a 251 s time constant.

Panel (c) is a campaign result (`results/e8_switch_v3.json`). Panels (a), (b) and (d) are CIRCX
replays that this campaign does not regenerate. `figures/build_design_obs_tcat.py` reads them
from a pinned copy of the Overleaf figure data (`figures/data/design_observables_circx.json`)
and takes panel (c) from the campaign, checking that the two agree.
""")

nb.code("""
import build_design_obs_tcat as FD

data = FD.read(ROOT)
out = ROOT / "results" / "figures"; out.mkdir(parents=True, exist_ok=True)
FD.draw(data, out / "design_observables_tcat.pdf", out / "design_observables_tcat.png")
from IPython.display import Image
Image(str(out / "design_observables_tcat.png"))
""")

nb.code("""
e8 = json.loads((ROOT / "results" / "e8_switch_v3.json").read_text())
gap = np.max(np.abs(np.subtract(e8["surface_COstar_label"], e8["gas_CO_label"])))
print(f"E8: max |surface label - gas label| at the ten sample times = {gap:.1e}")
print(f"E8: max |physical - ideal washout| absorbance = {e8['physical_vs_washout_max_absorbance_sigma']:.3f} sigma")
P.number("pnDesignWashoutTau", data["E8"]["washout_s"], 12.45, 12.55, "{:.1f}", "E8 CSTR gas residence time (s)")
P.number("pnDesignArchivedTau", data["E8"]["archive_s"], 76.85, 76.95, "{:.1f}",
         "archived prescribed CO* relaxation time (s), frozen/refit_v2_truth_preview.json")
a = data["E7"]
exc = np.max(np.abs(np.subtract(a["co"], a["co"][-1]))) / 0.01
print(f"E7 (CIRCX snapshot, not regenerated): band excursion {exc:.2f} sigma at sigma = 0.01")
print(f"E8b (CIRCX snapshot, not regenerated): oxygen exchange time constant {data['E8b']['tau_seconds']:.1f} s")
""")

nb.md("""
The E8 surface label equals the gas label to round-off at every sample time, which is why the
CO isotope switch measures the residence time and not $E_{a,2}$ or $E_{a,3}$. The washout time
and the archived prescription are registered. The E7 and E8b numbers printed above come from the
CIRCX snapshot and are shown only for orientation; the E7 floor time (51.04 s) and the
re-solved terminal coverage (0.9044) are not in this campaign at all.

## Part C: temperature, turnover and signal size in RWGS

For the RWGS mechanism on Rh(211), an isotope or transient measurement of the hydroxyl step R7
needs two things at once: R7 must exchange appreciably faster than the net turnover (otherwise
there is no exchange to see), and the product signal must stand clear of the GC noise.
`pipeline/timescale_ladder.py` evaluates both at the generating kinetics, with equal site
inventories, a stoichiometric feed, and the gas state at 0.5 g:

- **R7 gross/net**: the larger directional R7 flux divided by the net turnover;
- **1/|TOF|**: the turnover time;
- $x_\\mathrm{CO}$ and the GC signal-to-noise $x_\\mathrm{CO}/\\max(0.01x_\\mathrm{CO},10^{-4})$;
- per-pool turnover times $\\theta_i/J_i$, inventory over gross consumption.
""")

nb.code("""
lad = pd.DataFrame([{"T (K)": p["T_K"], "R7 gross/net": p["R7_gross_over_net"],
                     "1/|TOF| (s)": p["turnover_time_s"], "x_CO": p["x_CO"], "S/N (GC)": p["SN_GC"],
                     "tau O* (us)": 1e6 * p["pools"]["O*_s"]["tau_s"],
                     "tau OH* (us)": 1e6 * p["pools"]["OH*_s"]["tau_s"]} for p in ladder["points"]]).set_index("T (K)")
print("failures:", ladder["failures"])
lad.style.format({"R7 gross/net": "{:.1f}", "1/|TOF| (s)": "{:.0f}", "x_CO": "{:.2g}", "S/N (GC)": "{:.1f}",
                  "tau O* (us)": "{:.3g}", "tau OH* (us)": "{:.3g}"})
""")

nb.md("""
Cooling from 800 to 600 K slows turnover 30-fold and brings R7 closer to a one-way step (gross/net
28 → 1.2), which is what makes exchange informative. It also shrinks the CO signal from S/N ≈ 97
to ≈ 3.6. Exchange and signal pull in opposite directions; no temperature in this window has both.
All six temperatures converge, including 600 and 625 K, where the archived calculation found no
active branch.

The surface pools turn over in microseconds (O\\* 1.36 µs and OH\\* 51.1 µs at 700 K), far below
the 1–2 s sampling intervals of the archived isotope calculations.

### Live check: recompute the ladder

As with the front loading, the pipeline script runs on import, so its per-point lines are
repeated here.
""")

nb.code("""
mk = R.mechanism()
surf = mk["species"][mk["nobs"]:]
t = time.time()
for stored in ladder["points"]:
    T_ = stored["T_K"]
    y, th = R.pfr(mk["logA"], mk["Ea"], T_, [0.5], return_surface=True)
    y, th = y[0], th[0]
    lf, lr = R.logk(mk["logA"], mk["Ea"], T_)
    lnx = np.log(np.maximum(np.r_[y * mk["P_bar"], th], 1e-300))
    rf, rr = np.exp(lf + mk["REACT"].T @ lnx), np.exp(lr + mk["PROD"].T @ lnx)
    net = rf[4] - rr[4]
    iO = mk["nobs"] + surf.index("OH*_s")
    tau_OH = th[surf.index("OH*_s")] / (mk["REACT"][iO] @ rf + mk["PROD"][iO] @ rr)
    got = [max(rf[6], rr[6]) / abs(net), 1 / abs(net), y[2], tau_OH]
    want = [stored["R7_gross_over_net"], stored["turnover_time_s"], stored["x_CO"], stored["pools"]["OH*_s"]["tau_s"]]
    np.testing.assert_allclose(got, want, rtol=1e-4)
print(f"six ladder points recomputed in {time.time() - t:.1f} s; all match the store to 1e-4")
""")

nb.md("""
Every entry of Table `timescale_ladder`, and the two 700 K pool turnover times, is registered
with a band from the precision the table prints. Macro names spell the temperature out
(`EightHundred`, `SixTwentyFive`, ...).
""")

nb.code("""
NAMES = {800.0: "EightHundred", 750.0: "SevenFifty", 700.0: "SevenHundred",
         650.0: "SixFifty", 625.0: "SixTwentyFive", 600.0: "SixHundred"}
# (T, column, printed text, lo, hi), literal from main.tex Table timescale_ladder (c3b6d05, L665-L670)
TABLE = [
    (800, "RSeven", "28.0", 27.95, 28.05), (800, "Tof", "87", 86.5, 87.5), (800, "XCO", "0.0097", 0.00965, 0.00975), (800, "SN", "97", 96.5, 97.5),
    (750, "RSeven", "9.9", 9.85, 9.95), (750, "Tof", "162", 161.5, 162.5), (750, "XCO", "0.0052", 0.00515, 0.00525), (750, "SN", "52", 51.5, 52.5),
    (700, "RSeven", "3.6", 3.55, 3.65), (700, "Tof", "338", 337.5, 338.5), (700, "XCO", "0.0025", 0.00245, 0.00255), (700, "SN", "25", 24.5, 25.5),
    (650, "RSeven", "1.7", 1.65, 1.75), (650, "Tof", "829", 828.5, 829.5), (650, "XCO", "0.0011", 0.00105, 0.00115), (650, "SN", "11", 10.5, 11.5),
    (625, "RSeven", "1.4", 1.35, 1.45), (625, "Tof", "1425", 1424.5, 1425.5), (625, "XCO", "0.00065", 0.000645, 0.000655), (625, "SN", "6.5", 6.45, 6.55),
    (600, "RSeven", "1.2", 1.15, 1.25), (600, "Tof", "2691", 2690.5, 2691.5), (600, "XCO", "0.00036", 0.000355, 0.000365), (600, "SN", "3.6", 3.55, 3.65),
]
KEY = {"RSeven": "R7_gross_over_net", "Tof": "turnover_time_s", "XCO": "x_CO", "SN": "SN_GC"}
WHAT = {"RSeven": "R7 gross/net", "Tof": "1/|TOF| (s)", "XCO": "outlet x_CO at 0.5 g", "SN": "GC S/N"}
by_T = {p["T_K"]: p for p in ladder["points"]}
for T_, col, text, lo, hi in TABLE:
    decimals = len(text.split(".")[1]) if "." in text else 0
    P.number(f"pnDesignLadder{NAMES[T_]}{col}", by_T[T_][KEY[col]], lo, hi, f"{{:.{decimals}f}}",
             f"Table timescale_ladder, {T_} K: {WHAT[col]}")
p700 = by_T[700.0]["pools"]
P.number("pnDesignTauOStarSevenHundred", 1e6 * p700["O*_s"]["tau_s"], 1.355, 1.365, "{:.2f}", "O* turnover time at 700 K, 0.5 g (us)")
P.number("pnDesignTauOHStarSevenHundred", 1e6 * p700["OH*_s"]["tau_s"], 51.05, 51.15, "{:.1f}", "OH* turnover time at 700 K, 0.5 g (us)")
P.claim("all six ladder temperatures converge", len(ladder["points"]), 6, 6)
""")

nb.md("""
### The $D_s$ design calculation for R7: not regenerated

Sec. `disc_timescales` (main.tex L641) compares candidate RWGS measurements by the $D_s$
criterion for $E_{a,7}$: with $\\mathbf F$ the Fisher matrix of $(E_{a,5},E_{a,6},E_{a,7})$,
$D_s = 1/(\\mathbf F^{-1})_{77}$, the information about $E_{a,7}$ that survives after $E_{a,5}$
and $E_{a,6}$ are fitted. The ratio of augmented to baseline $D_s$ is the gain from adding one
candidate measurement.

**This campaign has not regenerated that calculation** (rebuild log §1, "MBDoE Ea7: not started").
The only source is the archived rxnlab output `frozen/results_mbdoe_ea7.json`, computed with the
inlet-inferred site capacities rather than the equal split used everywhere else here. We read it
below to show what the criterion is and what the paper quotes, and we register nothing from it.
""")

nb.code("""
raw = (ROOT / "frozen" / "results_mbdoe_ea7.json").read_bytes()
sums = {name.strip(): digest for digest, name in
        (line.split(maxsplit=1) for line in (ROOT / "frozen" / "SHA256SUMS").read_text().splitlines() if line.strip())}
assert sums["results_mbdoe_ea7.json"] == hashlib.sha256(raw).hexdigest()
mb = json.loads(raw)
F0 = np.asarray(mb["fim"]["F0"])
Ds = 1 / np.linalg.inv(F0)[2, 2]
print(f"archived baseline D_s(Ea7) = {Ds:.4f} (stored {mb['fim']['Ds_Ea7']:.4f}); "
      f"local scale of Ea7 = {1 / np.sqrt(Ds):.3f} eV")
pd.DataFrame([{"candidate": r["name"], "readings": r["n_obs"], "D_s gain (Ea7)": round(r["Ds_gain_Ea7"], 3)}
              for r in mb["cand"]["ranking"]]).set_index("candidate")
""")

nb.md("""
The archived numbers match the text: each single SSITKA time constant (700, 750, 800 K) gives a
gain of 1.000, and two steady coverages at 700 K give 3.34. The SSITKA sensitivities are
$\\sim10^{-11}$, consistent with Part C: the surface pools relax in microseconds, so a seconds-scale
exchange time constant carries no barrier information. Until the calculation is rerun with the
TCAT forward and the equal-capacity convention, these remain archived values. The same applies to
the "31–57 meV" R6 errors from the archived 700 K coverage fits (Sec. `res_coverages`).

## Claims

Every number above that the paper prints and this campaign regenerates is registered here and
written to `results/paper_numbers/06_design.json`. Then `pipeline/export_paper_numbers.py` turns
it into `\\newcommand`s in `paper/paper_numbers.tex`.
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
