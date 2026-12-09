"""Author `01_synthetic.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_01_synthetic.py               # author, guard, execute (~15 s cold)
    python examples/build_01_synthetic.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "01_synthetic.ipynb", min_cells=27, min_markdown=13)

nb.md("""
# 1. Synthetic data: regenerated signals, archived noise

Paper: Fig. `synthetic_v2`, Fig. `rwgs_reconciled`, Tab. `noise_models` (with
Sec. `instruments` and Sec. `pfr_data`), and the sampling designs of the CO-oxidation
(E1, E2, E4, E9) and RWGS gas campaigns.

The paper's synthetic data were first produced by an archived forward code (rxnlab
`7ea461c`). The campaign keeps everything about those data that is a *choice* and
recomputes everything that is a *calculation*:

* **kept:** the generating parameters (notebook 00), the sampling designs, the noise laws,
  and the standardized noise draws $z$ themselves;
* **recomputed:** every clean signal $\\hat y$, with the current, validated TCAT forward
  model, and therefore every noise scale $\\sigma(\\hat y)$.

Each reading is then $y = \\max(\\hat y + \\sigma(\\hat y)\\,z,\\ 0)$ for CO oxidation (clipped,
as archived) and $y = \\hat y + \\sigma(\\hat y)\\,z$ for RWGS (not clipped, as archived). Reusing
$z$ means any change in a reading is due to the forward model, not to a new random draw.

This notebook checks that the stored datasets obey that recipe exactly, regenerates three
of them live, and reports where the regenerated signals differ from the archive. The
largest change is the 550 K CO-oxidation front (E4); the RWGS data change because TCAT
fixes the site capacities.

Cold runtime: about 15 seconds. The datasets are read from `results/coox_data_v3.json`
and `results/rwgs_data_v3.json` (written by `pipeline/generate_coox.py` and
`pipeline/generate_rwgs.py`). Three datasets are recomputed live, 1–2 seconds each.
""")

nb.code("""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd().parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "figures")]
from tcat_ident import coox as C
from tcat_ident import rwgs as R
from tcat_ident.paper import PaperClaims

P = PaperClaims("01_synthetic")
load = lambda rel: json.loads((ROOT / rel).read_text())
co = load("results/coox_data_v3.json")
rw = load("results/rwgs_data_v3.json")
arch_e1 = load("frozen/all_synthetic_data_v2.json")["pfr_gc"]
arch_co = load("frozen/refit_v2_truth_preview.json")          # archived E2, E4, E8, E9
arch_rw = load("frozen/rwgs_reconciled_data_v2.json")
print(co["generator"], "|", co["forward"])
""")

nb.md("""
## The sampling designs

A design is where and when the instrument reads. In a packed-bed PFR each catalyst loading
$W$ is a separate steady run, so the "profile" is a set of runs, not an axial measurement.
E9 is a fixed-feed series in the Harrick cell: the gas is held at the feed and the CO\\* band
is read at each CO mole fraction. The RWGS campaign uses ten log-spaced loadings from 0.1 to
20 g at five temperatures between 700 and 800 K.
""")

nb.code("""
rows = []
for key in ("E1", "E2", "E4"):
    b = co[key]
    rows.append({"dataset": key, "kind": "PFR gas (CO, O2, CO2)", "T (K)": b["T"], "points": len(b["W"]),
                 "coordinate": f"W = {b['W'][0]:g} ... {b['W'][-1]:g} g", "readings": np.size(b["y_meas"])})
for T, b in co["E9"].items():
    rows.append({"dataset": f"E9 {T} K", "kind": "Harrick CO* band", "T (K)": float(T), "points": len(b["y_CO"]),
                 "coordinate": f"y_CO = {b['y_CO'][0]:g} ... {b['y_CO'][-1]:g}", "readings": len(b["A_meas"])})
for T, b in rw["per_T"].items():
    rows.append({"dataset": f"RWGS {T} K", "kind": "PFR gas (CO2, H2, CO, H2O)", "T (K)": float(T),
                 "points": len(rw["W"]), "coordinate": f"W = {rw['W'][0]:g} ... {rw['W'][-1]:g} g",
                 "readings": np.size(b["y_obs"])})
designs = pd.DataFrame(rows).set_index("dataset")
P.claim("RWGS loadings are geomspace(0.1, 20, 10)", float(np.max(np.abs(np.array(rw["W"]) / np.geomspace(0.1, 20, 10) - 1))), 0, 1e-14)
P.claim("RWGS temperatures 700-800 K (five)", int(list(rw["per_T"]) == ["700", "730", "750", "780", "800"]), 1, 1)
P.claim("RWGS readings in total", int(designs.filter(like="RWGS", axis=0).readings.sum()), 200, 200)
designs
""")

nb.md("""
## Noise models (Tab. `noise_models`)

The gas readings use $\\sigma_i = \\max(0.01|\\hat y_i|, 10^{-4})$ in mole fraction, evaluated at
the *regenerated* mean, and the E9 band amplitudes use $\\sigma = 0.01$ absorbance. The other
rows of the table (archived coverage example, archived SSITKA, RWGS tracer information)
describe calculations with no dataset in this campaign. We check the two laws on every
stored reading.
""")

nb.code("""
gas_blocks = [(k, co[k]["y_true"], co[k]["sigma"]) for k in ("E1", "E2", "E4")]
gas_blocks += [(f"RWGS {T}", b["y_true"], b["sigma"]) for T, b in rw["per_T"].items()]
worst = 0.0
for name, y, s in gas_blocks:
    y, s = np.asarray(y), np.asarray(s)
    worst = max(worst, float(np.max(np.abs(s - np.maximum(0.01 * np.abs(y), 1e-4)))))
band_sigmas = {co["E9"][T]["sigma"] for T in co["E9"]}
print(f"max |stored sigma - law| over {sum(np.size(b[1]) for b in gas_blocks)} gas readings: {worst:.1e}")
print("E9 band sigma(s):", band_sigmas)
P.claim("gas sigma = max(0.01|y|, 1e-4) at the regenerated mean", worst, 0, 1e-15)
P.claim("E9 band sigma is one value", len(band_sigmas), 1, 1)
_ = P.number("pnDataBandSigma", band_sigmas.pop(), 0.0095, 0.0105, "{:.2f}", "E9 band amplitude sigma (absorbance)")
""")

nb.md("""
## Reapplying the archived draws

For CO oxidation the archived draws come from recorded seeds: `default_rng(42)` for the E1
block, and one `default_rng(20260611)` stream consumed in the order E2, E4, E8, E9 (450 K),
E9 (500 K). E8 is not regenerated (rebuild log §2), but its block is still drawn so that the E9
draws stay identical. We replay both streams and rebuild every stored reading from the
stored clean signal.

The replayed draws must also be the archived ones. For E2, E4 and E9 we check that they
rebuild the archived readings from the archived clean signals. For E1, whose archived
readings were not clipped, we recover $z$ directly from the archive.
""")

nb.code("""
def gc(y, z):
    y = np.asarray(y)
    return np.maximum(y + np.maximum(0.01 * np.abs(y), 1e-4) * z, 0.0)

z = {"E1": np.random.default_rng(42).standard_normal((10, 3))}
rng = np.random.default_rng(20260611)
z["E2"], z["E4"] = rng.standard_normal((9, 3)), rng.standard_normal((10, 3))
rng.standard_normal((10, 18))                                   # E8 block, consumed only
z["E9_450"], z["E9_500"] = rng.standard_normal(12), rng.standard_normal(12)

check = {}
for k in ("E1", "E2", "E4"):
    check[f"{k} regenerated"] = np.abs(gc(co[k]["y_true"], z[k]) - co[k]["y_meas"]).max()
for T in ("450", "500"):
    b = co["E9"][T]
    check[f"E9 {T} regenerated"] = np.abs(np.maximum(np.asarray(b["A_true"]) + 0.01 * z[f"E9_{T}"], 0) - b["A_meas"]).max()
z_arch_e1 = (np.asarray(arch_e1["y_meas"]) - arch_e1["y_true"]) / np.asarray(arch_e1["sigma"])
check["E1 archived z"] = np.abs(z_arch_e1 - z["E1"]).max()
for k in ("E2", "E4"):
    check[f"{k} archived"] = np.abs(gc(arch_co[k]["y_true"], z[k]) - arch_co[k]["y_meas"]).max()
for T in ("450", "500"):
    b = arch_co["E9"][T]
    check[f"E9 {T} archived"] = np.abs(np.maximum(np.asarray(b["A_true"]) + 0.01 * z[f"E9_{T}"], 0) - b["A_meas"]).max()
P.claim("CO-ox: replayed draws rebuild regenerated and archived readings", max(check.values()), 0, 1e-13)
pd.Series(check, name="max abs difference").to_frame()
""")

nb.md("""
For RWGS the archive did not record its stream order, so `generate_rwgs.py` recovers the
draws as $z = (y_{\\mathrm{obs}} - \\hat y)/\\sigma$ from the archived readings and stores them.
None of the archived RWGS readings was clipped, so this recovery is exact.
""")

nb.code("""
worst_z = worst_obs = 0.0
for T, b in rw["per_T"].items():
    a = arch_rw["per_T"][T]
    z_arch = (np.asarray(a["y_obs"]) - a["y_true"]) / np.asarray(a["sigma"])
    worst_z = max(worst_z, float(np.abs(z_arch - b["z"]).max()))
    worst_obs = max(worst_obs, float(np.abs(np.asarray(b["y_true"]) + np.asarray(b["sigma"]) * b["z"] - b["y_obs"]).max()))
    assert b["archived_clipped"] == 0
print(f"stored z vs archived z: {worst_z:.1e};  y_obs vs y_true + sigma z: {worst_obs:.1e}")
P.claim("RWGS stored draws equal the archived standardized draws", worst_z, 0, 1e-12)
P.claim("RWGS readings = regenerated mean + sigma z", worst_obs, 0, 1e-15)
""")

nb.md("""
## A live regeneration check

The stored clean signals should be exactly what the campaign forward model returns at the
generating parameters. We recompute three datasets from scratch: E1 (500 K) and E4
(550 K) with the CO-oxidation PFR (singular-perturbation Radau on the `co-ox-3step-lh`
spec), and the 750 K RWGS profile with the two-site extent integration. Then we rebuild the
noisy readings from the live signals and the replayed draws.
""")

nb.code("""
import time

live = {}
for key in ("E1", "E4"):
    T = co[key]["T"]
    t0 = time.time()
    y = C.pfr(*C.truth_params(T), T, co[key]["W"])
    live[key] = {"seconds": time.time() - t0, "max |y - stored|": np.abs(y - co[key]["y_true"]).max(),
                 "max |y_meas - stored|": np.abs(gc(y, z[key]) - co[key]["y_meas"]).max()}
mk = R.mechanism()
t0 = time.time()
b = rw["per_T"]["750"]
y = R.pfr(mk["logA"], mk["Ea"], 750.0, np.array(rw["W"]))
s = np.maximum(0.01 * np.abs(y), 1e-4)
live["RWGS 750"] = {"seconds": time.time() - t0, "max |y - stored|": np.abs(y - b["y_true"]).max(),
                    "max |y_meas - stored|": np.abs(y + s * np.asarray(b["z"]) - b["y_obs"]).max()}
live_tab = pd.DataFrame(live).T
P.claim("live E1/E4 within 1e-9 of the stored signals", float(live_tab.loc[["E1", "E4"], "max |y - stored|"].max()), 0, 1e-9)
P.claim("live RWGS 750 K within 1e-9 of the stored signal", float(live_tab.loc["RWGS 750", "max |y - stored|"]), 0, 1e-9)
live_tab
""")

nb.md("""
The CO-oxidation signals match bit for bit on the machine that wrote them (Apple arm64);
on Linux x86-64, as in CI, they differ by a few $10^{-12}$, floating-point round-off of the
linear algebra on another CPU, eight orders below the smallest noise level ($10^{-4}$).
The claim's band is therefore $10^{-9}$, as for RWGS. The RWGS signal matches to about $10^{-11}$
relative: the extent ODE is integrated adaptively, and `rwgs.py` has changed since the data
were written (continuation and cached kernels for the profiles) without changing the
answer beyond solver round-off.

## Clipping

The paper says that several CO-oxidation readings are clipped at zero (Sec. `instruments`,
Tab. `noise_models` note). In the regenerated progressive datasets (E1, E2, E4, E9) no
reading is clipped. The clipped readings are in the separate profile dataset used by
notebook 05 (2 of 57 gas readings and 15 of 48 band amplitudes), which reapplies a
different archived draw.
""")

nb.code("""
prof = load("results/coox_profile_data_v3.json")
clip = {k: co[k]["n_clipped"] for k in ("E1", "E2", "E4")}
clip.update({f"E9 {T}": co["E9"][T]["n_clipped"] for T in co["E9"]})
P.claim("no clipped reading in the progressive CO-ox datasets", sum(clip.values()), 0, 0)
prof_gas = sum(int(np.sum(prof[k]["clipped"])) for k in ("E2", "E4"))
prof_band = sum(int(np.sum(prof[k]["clipped"])) for k in ("E9_450", "E9_500"))
print("progressive datasets, clipped readings:", clip)
print(f"profile dataset: {prof_gas} of {sum(np.size(prof[k]['clipped']) for k in ('E2', 'E4'))} gas, "
      f"{prof_band} of {sum(np.size(prof[k]['clipped']) for k in ('E9_450', 'E9_500'))} band readings clipped")
""")

nb.md("""
## What changed: the 550 K reaction front (E4)

Sample by sample, the regenerated clean signals agree with the archive to a fraction of a
standard deviation at 450 K (E2) and in the Harrick ladders (E9). E1 moves by up to about
4σ in CO at the high loadings. The largest change is at 550 K. With the validated forward
model the CO front arrives earlier, and CO is exhausted by 3.5 g: the regenerated CO mole
fraction there is $1.6\\times10^{-10}$, against 0.113 in the archived calculation.
The 2.5 and 3.0 g readings move by 1–4σ.

Per AJ's ruling, the regenerated value is the one that counts. The archived numbers are
diagnostics: the TCAT PFR reproduces the independent CIRCX 500 K reference exactly
(notebook 08), which the archive does not.
""")

nb.code("""
shift = {}
for key in ("E1", "E2", "E4"):
    d = np.abs(np.asarray(co[key]["delta_vs_v2_sigma"]))
    shift[key] = dict(zip(("CO", "O2", "CO2"), d.max(axis=0)))
for T in co["E9"]:
    shift[f"E9 {T}"] = {"CO* band": float(np.abs(co["E9"][T]["delta_vs_v2_sigma"]).max())}
print("max |regenerated - archived| clean signal, in units of the regenerated sigma")
pd.DataFrame(shift).T.map(lambda x: f"{x:.3g}" if pd.notna(x) else "")
""")

nb.code("""
e4, a4 = co["E4"], arch_co["E4"]
W4 = np.asarray(e4["W"])
front = pd.DataFrame({"W (g)": W4, "CO archived": np.asarray(a4["y_true"])[:, 0],
                      "CO regenerated": np.asarray(e4["y_true"])[:, 0],
                      "shift (sigma)": np.asarray(e4["delta_vs_v2_sigma"])[:, 0]}).set_index("W (g)")
i35 = int(np.where(W4 == 3.5)[0][0])
co_new, co_old = front["CO regenerated"].iloc[i35], front["CO archived"].iloc[i35]
P.number("pnDataEFourCORegen", co_new * 1e10, 1.625, 1.635, "{:.2f}", "E4 regenerated CO mole fraction at 3.5 g (x1e-10)")
P.number("pnDataEFourCOArchived", co_old, 0.1125, 0.1135, "{:.3f}", "E4 archived CO mole fraction at 3.5 g")
P.claim("E4 2.5-3.0 g CO shifts between 1 and 4 sigma",
        float(np.abs(front["shift (sigma)"].loc[[2.5, 3.0]]).min() >= 1 and np.abs(front["shift (sigma)"].loc[[2.5, 3.0]]).max() <= 4), 1, 1)
front.map(lambda x: f"{x:.4g}")
""")

nb.md("""
## Fig. `synthetic_v2`

`figures/build_synthetic_tcat.py` is the Overleaf `make_figure3.py` reading the working
store (same SHA-256 pin) instead of `git show 9d4581b`. Panel (c) draws the E4 means on a
dense loading grid computed live with the same forward model (about 1 s), refined near the
front, and checks it against the stored means at the sampled loadings.
""")

nb.code("""
import build_synthetic_tcat as FS

data = FS.read(ROOT)
dense = FS.e4_curve(ROOT, data["E4"])
wd, yd = dense
below = wd[np.argmax(yd[:, 0] < 1e-3 * 0.5)]
print(f"regenerated E4: CO falls below 0.1% of its feed value at W = {below:.3f} g")
out = ROOT / "results" / "figures"; out.mkdir(parents=True, exist_ok=True)
FS.draw(data, dense, out / "synthetic_data_panels_tcat.pdf", out / "synthetic_data_panels_tcat.png")
from IPython.display import Image
Image(str(out / "synthetic_data_panels_tcat.png"))
""")

nb.md("""
## RWGS: fixed, equal site capacities

The RWGS mechanism has two site types, and the forward model needs their capacities. The
archive never fixed them: each call to its inlet root re-normalised the per-site sums from
the gas state and temperature, so the archived truth has a state-dependent site inventory
(an inferred step-site fraction of 0.528 at 700 K rising to 0.713 at 800 K at the feed;
rebuild log §4). TCAT fixes them once: **total sites = ρ_a, split 0.5 / 0.5 between hollow and
step sites**. This is a modelling assumption for the comparison (the paper's Sec. `inverse`
says so), and it reproduces the archived 650 K timescale-ladder row exactly.

Because the capacities change, the regenerated RWGS signals differ from the archive by far
more than the noise, growing with temperature.
""")

nb.code("""
print("rwgs.SITE_CAPACITY =", R.SITE_CAPACITY)
P.claim("RWGS hollow capacity", R.SITE_CAPACITY["h"], 0.5, 0.5)
P.claim("RWGS step capacity", R.SITE_CAPACITY["s"], 0.5, 0.5)
dev = {T: float(np.abs(b["delta_vs_v2_sigma"]).max()) for T, b in rw["per_T"].items()}
pd.Series(dev, name="max |regenerated - archived| (sigma)").to_frame().round(1)
""")

nb.md("""
### CO$_2$ conversion at 20 g

The caption of Fig. `rwgs_reconciled` quotes the conversion at the last loading for both
site conventions. With an equimolar feed, conversion is $1 - y_{\\mathrm{CO_2}}/0.5$ at
20 g. The archived column is computed from `frozen/rwgs_reconciled_data_v2.json`, the
regenerated one from the store.
""")

nb.code("""
import build_rwgs_capacities_tcat as FR

archive, fixed = FR.load(ROOT)
FR.validate(archive, fixed)
X_arch, X_new = FR.conversions(archive), FR.conversions(fixed)
TW = ["SevenHundred", "SevenThirty", "SevenFifty", "SevenEighty", "EightHundred"]
ARCH_BANDS = [(11.5, 12.5), (21.5, 22.5), (27.5, 28.5), (33.5, 34.5), (35.5, 36.5)]
NEW_BANDS = [(10.5, 11.5), (17.5, 18.5), (23.5, 24.5), (30.5, 31.5), (33.5, 34.5)]
for w, xa, xn, ba, bn, T in zip(TW, X_arch, X_new, ARCH_BANDS, NEW_BANDS, FR.TEMPERATURES):
    P.number(f"pnDataConvArch{w}", xa, *ba, "{:.0f}", f"RWGS archived CO2 conversion at 20 g, {T} K (%)")
    P.number(f"pnDataConvRegen{w}", xn, *bn, "{:.0f}", f"RWGS regenerated CO2 conversion at 20 g, {T} K (%)")
pd.DataFrame({"archived (%)": X_arch, "regenerated (%)": X_new}, index=FR.TEMPERATURES).round(2)
""")

nb.md("""
## Fig. `rwgs_reconciled`

`figures/build_rwgs_capacities_tcat.py` is the Overleaf `plot_rwgs_capacities.py` with the
same input pins. `validate` (run above) checks the loadings, that CO and H$_2$O coincide (one
cycle, equimolar feed), and that the regenerated readings are the archived draws at the
regenerated noise scales.
""")

nb.code("""
FR.plot(archive, fixed, out / "rwgs_capacity_comparison_tcat.pdf", out / "rwgs_capacity_comparison_tcat.png")
Image(str(out / "rwgs_capacity_comparison_tcat.png"))
""")

nb.md("""
## SI Fig. S2 (RWGS data)

The paper's SI figure is the regenerated (equal-inventory) panel alone, drawn by the same
script with `single=True` (on the command line, `--single`).
""")

nb.code("""
FR.plot(archive, fixed, out / "rwgs_data_tcat.pdf", out / "rwgs_data_tcat.png", single=True)
Image(str(out / "rwgs_data_tcat.png"))
""")

nb.md("""
## Claims

Every number above that the paper prints is registered here and written to
`results/paper_numbers/01_synthetic.json`.

One methods sentence does not match the code: Sec. `inverse` says the RWGS forward
"integrates one net extent using DOP853 with relative tolerance $10^{-11}$". `rwgs.pfr`
integrates the extent with implicit Radau at rtol $10^{-11}$, because the extent ODE turns
stiff near equilibrium.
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
