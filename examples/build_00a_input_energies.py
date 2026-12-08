"""Author `00a_input_energies.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_00a_input_energies.py               # author, guard, execute (seconds)
    python examples/build_00a_input_energies.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "00a_input_energies.ipynb", min_cells=26, min_markdown=13)

nb.md("""
# 0a. Where the generating energies come from

Paper: Sec. `sec:mechanism` (L136 descriptor coordinates), Table `tab:coox_mechanism`,
Table `tab:rwgs_mechanism`, appendix `app:dft` (Tables `tbl:bep`, `tbl:dft_energies`).

Every synthetic dataset in this campaign is generated from two fixed parameter sets. This
notebook rebuilds both from their published or archived sources, using only NumPy and no
CatMAP or rxnlab code, and checks the result against the values the campaign uses:

| Mechanism | Chain rebuilt here | Inputs (`frozen/energies/`) |
|---|---|---|
| CO oxidation (Pt(111)) | literature adsorption and TS energies → TS scaling fits → gas free energies (NIST Shomate) → barriers and reaction energies | CatMAP tutorial 2 table (with references); archived generator constants |
| RWGS (Rh(211)) | DFT total energies → reaction energies → SVD formation energies (descriptor coordinates) → BEP → forward barriers | rxnlab `reac_sources.json`, `bep_classes.json` |

The RWGS energies are then thermodynamically reconciled to the gas-phase equilibrium, which is
covered in notebook 00. Cold runtime: a few seconds.
""")

nb.code("""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd().parent
EN = ROOT / "frozen" / "energies"
sums = dict(line.split()[::-1] for line in (EN / "SHA256SUMS").read_text().splitlines())
for name, digest in sums.items():
    assert hashlib.sha256((EN / name).read_bytes()).hexdigest() == digest, name
sys.path[:0] = [str(ROOT / "src")]
from tcat_ident import coox as C
from tcat_ident import rwgs as R
from tcat_ident.paper import PaperClaims
P = PaperClaims("00a_input_energies")
print("inputs verified:", ", ".join(sums))
""")

nb.md("""
## Part A: CO oxidation on Pt(111)

The three-step mechanism (CO adsorption, dissociative O$_2$ adsorption through an O–O
transition state, CO\\*+O\\* through an O–CO transition state) is the CatMAP CO-oxidation tutorial.
Its input table lists formation energies for O\\* and CO\\* on ten (111) surfaces, transition-state
energies on the metals where they were computed, and three gas molecules, each with a literature
reference.
""")

nb.code("""
cat = json.loads((EN / "catmap_tutorial2_energies.json").read_text())
tab = pd.DataFrame(cat["rows"])
E = {(r.surface, r.species): r.formation_energy_eV for r in tab.itertuples()}
print(cat["source"])
tab[tab.surface.isin(["Pt", "None"])][["surface", "species", "formation_energy_eV", "reference"]]
""")

nb.md("""
**Transition-state scaling.** CatMAP expresses each transition state as a line in its
neighbouring state, fitted by least squares over the surfaces in the model (`surface_names` in
the tutorial: Pt, Ag, Cu, Rh, Pd, Au, Ru, Ni):

- O–CO (`initial_state`): $E_\\mathrm{TS} = \\alpha (E_\\mathrm{O^*} + E_\\mathrm{CO^*}) + \\beta$
- O–O (`final_state`): $E_\\mathrm{TS} = \\alpha (2E_\\mathrm{O^*}) + \\beta$

The archived generator (`rxnlab_generate_medford_example.py`, "CatMAP barriers for Pt") hard-codes
the resulting coefficients. We refit them from the table.
""")

nb.code("""
mets = ["Pt", "Ag", "Cu", "Rh", "Pd", "Au", "Ru", "Ni"]
oco = [m for m in mets if (m, "O-CO") in E]
a_oco, b_oco = np.polyfit([E[m, "O"] + E[m, "CO"] for m in oco], [E[m, "O-CO"] for m in oco], 1)
oo = [m for m in mets if (m, "O-O") in E]
a_oo, b_oo = np.polyfit([2 * E[m, "O"] for m in oo], [E[m, "O-O"] for m in oo], 1)
ARCH_COEFF = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0],
                       [0.67384428, 0.67384428, 1.83304837], [1.43185233, 0.0, 3.1898893]])
coeff = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [a_oco, a_oco, b_oco], [2 * a_oo, 0.0, b_oo]])
print(f"O-CO: alpha {a_oco:.8f}, beta {b_oco:.8f}  ({len(oco)} surfaces)")
print(f"O-O : 2 alpha {2 * a_oo:.8f}, beta {b_oo:.8f}  ({len(oo)} surfaces)")
coeff_dev = float(np.max(np.abs(coeff - ARCH_COEFF)))
print(f"max |refit - archived COEFF| = {coeff_dev:.1e}")
""")

nb.md("""
**Gas free energies at 500 K.** CatMAP's `shomate_gas` mode adds the zero-point energy (from the
listed frequencies) and the NIST Shomate enthalpy and entropy to each gas formation energy:
$G = E_f + \\mathrm{ZPE} + \\Delta H(T) - T S(T)$, with no pressure term. We implement this directly.
NIST WebBook Shomate coefficients are used for CO (298–1300 K), O$_2$ (100–700 K) and CO$_2$ (298–1200 K):
P. J. Linstrom and W. G. Mallard (eds.), *NIST Chemistry WebBook, NIST Standard Reference Database
Number 69*, National Institute of Standards and Technology, doi:10.18434/T4D303. The 24 coefficients
below are reproduced from it with this citation.
""")

nb.code("""
SHOMATE = {  # A, B, C, D, E, F, G, H  (NIST Chemistry WebBook, SRD 69, doi:10.18434/T4D303)
    "CO":  [25.56759, 6.096130, 4.054656, -2.671201, 0.131021, -118.0089, 227.3665, -110.5271],
    "O2":  [31.32234, -20.23531, 57.8664, -36.50624, -0.007374, -8.903471, 246.7945, 0.0],
    "CO2": [24.99735, 55.18696, -33.69137, 7.948387, -0.136638, -403.6075, 228.2431, -393.5224]}
KJMOL_EV, CM1_EV, TREF = 0.01036427, 1.239842e-4, 298.15

def shomate_G(gas, T):
    A, B, Cc, D, Ee, F, G, H = SHOMATE[gas]
    h = lambda T: (lambda t: A*t + B/2*t**2 + Cc/3*t**3 + D/4*t**4 - Ee/t + F - H)(T / 1000)
    s = lambda T: (lambda t: A*np.log(t) + B*t + Cc/2*t**2 + D/3*t**3 - Ee/(2*t**2) + G)(T / 1000)
    cp = (lambda t: A + B*t + Cc*t**2 + D*t**3 + Ee/t**2)(TREF / 1000)
    dH = (TREF * cp / 1000 + h(T) - h(TREF)) * KJMOL_EV
    row = tab[(tab.surface == "None") & (tab.species == gas)].iloc[0]
    zpe = sum(row.frequencies_cm1) * CM1_EV / 2
    return row.formation_energy_eV + zpe + dH - T * s(T) * KJMOL_EV / 1e3

G_GAS = np.array([shomate_G(g, 500.0) for g in ("CO", "O2", "CO2")])
ARCH_G = np.array([1.9231, 4.5281, 1.7445])
gas_dev = float(np.max(np.abs(G_GAS - ARCH_G)))
print("G(500 K) CO, O2, CO2:", np.round(G_GAS, 5), " archived:", ARCH_G, f" max diff {gas_dev:.1e}")
""")

nb.md("""
**Barriers and reaction energies.** With $E_\\mathrm{O^*}=1.62$ and $E_\\mathrm{CO^*}=1.70$ eV,
the formation energies of CO\\*, O\\*, the O–CO TS and the O–O TS give each step's forward barrier,
reverse barrier and reaction energy (clipped at zero where a step is downhill without a barrier,
as in the generator). The archived generator rounded $G$ to four decimals. The campaign truth
(`coox.EA_TRUE`, `coox.DE`, from `tcat-campaign-synth-coox`) rounds the result to three.
""")

nb.code("""
def coox_energies(G):
    Ef = coeff @ np.array([E["Pt", "O"], E["Pt", "CO"], 1.0])   # CO*, O*, TS(O-CO), TS(O-O)
    Ea_f = np.array([max(Ef[0] - G[0], 0), max(Ef[3] - G[1], 0), max(Ef[2] - Ef[0] - Ef[1], 0)])
    dE = np.array([Ef[0] - G[0], 2 * Ef[1] - G[1], G[2] - Ef[0] - Ef[1]])
    return Ea_f, dE, Ea_f - dE
ea_f, dE, ea_r = coox_energies(G_GAS)
ea_f_arch, dE_arch, _ = coox_energies(ARCH_G)
pd.DataFrame({"Ea_f rebuilt": ea_f, "Ea_f (archived G)": ea_f_arch, "Ea_f campaign": C.EA_TRUE,
              "dE rebuilt": dE, "dE (archived G)": dE_arch, "dE campaign": C.DE, "Ea_r rebuilt": ea_r},
             index=["R1 CO ads", "R2 O2 diss", "R3 CO*+O*"]).round(5)
""")

nb.md("""
The rebuilt energies match the generator's (which used $G$ rounded to four decimals) to better
than $10^{-4}$ eV, and the campaign truth is those values rounded to three decimals. This settles the paper's statement that the CO-oxidation set's "original
absolute energy reference remains unresolved" (L136). The reference is CatMAP's: the tutorial's
formation energies with gas free energies from NIST Shomate data at 500 K. The O\\* and CO\\*
coordinates come from Falsig et al. (2012) and Angew. Chem. Int. Ed. 47, 4835 (2008).
""")

nb.code("""
rebuild_dev = max(np.max(np.abs(ea_f - ea_f_arch)), np.max(np.abs(dE - dE_arch)))
co_dev = max(np.max(np.abs(ea_f_arch - C.EA_TRUE)), np.max(np.abs(dE_arch - C.DE)))
print(f"rebuilt vs archived-G energies: {rebuild_dev:.1e} eV;  archived-G energies vs campaign truth: {co_dev:.1e} eV")
P.claim("CO-ox: refit TS scaling = archived COEFF", coeff_dev, 0, 1e-7)
P.claim("CO-ox: Shomate G(500 K) = archived G_GAS (4 dp)", gas_dev, 0, 5e-5)
P.claim("CO-ox: rebuilt = archived-G energies", rebuild_dev, 0, 1e-4)
P.claim("CO-ox: campaign truth = archived-G energies rounded to 3 dp", co_dev, 0, 5e-4)
P.number("pnEnergyPtO", E["Pt", "O"], 1.615, 1.625, "{:.2f}", "Pt(111) O* coordinate (eV)")
P.number("pnEnergyPtCO", E["Pt", "CO"], 1.695, 1.705, "{:.2f}", "Pt(111) CO* coordinate (eV)")
""")

nb.md("""
## Part B: RWGS on Rh(211)

The RWGS energies come from six (211) records (Cu, Pd, Pt, Rh, Ag, Au) in rxnlab's
`reac_sources.json`. Each record holds, per species, the raw DFT total energies (`e_dft`), the
SVD-reconciled formation energies (`ef_svd`, molecular references CO$_2$, CO, H$_2$ and vacant
sites at zero), and a list of reactions with BEP tags. Three checks follow.

1. Each reaction energy is the stoichiometric difference of the **raw DFT** energies, and the SVD
   formation energies reproduce it, because the SVD only fixes the reference gauge.
2. The records are genuinely per-metal DFT, not values generated from two descriptors. If they
   were, every species' energy would be an exact linear function of $(E_\\mathrm{C^*}, E_\\mathrm{O^*})$.
3. The forward barriers of R5–R7 follow from BEP, $E_a = \\alpha\\,\\Delta E + \\beta$.
""")

nb.code("""
src = json.loads((EN / "rxnlab_reac_sources.json").read_text())
METALS = ["Cu", "Pd", "Pt", "Rh", "Ag", "Au"]
recs = {m: next(iter(src[m]["211"].values())) for m in METALS}
labels = recs["Rh"]["sps"]["label"]
assert all(recs[m]["sps"]["label"] == labels for m in METALS)
idx = {s: i for i, s in enumerate(labels)}

def reaction_energy(rec, rid, key):
    rx = rec["reac"][rid]; ef = rec["sps"]["ef"][key]
    return sum(c * ef[idx[s]] for s, c in zip(rx["species"], rx["stoich"]))

RIDS = ["1", "2", "3", "4", "9", "14", "15"]   # campaign R1..R7 (rwgs_rh_data rxn_ids)
gauge = max(abs(reaction_energy(recs[m], r, k) - recs[m]["reac"][r]["dE"])
            for m in METALS for r in RIDS for k in ("e_dft", "ef_svd"))
print(f"reaction energies from e_dft and ef_svd vs stored dE: max diff {gauge:.1e} eV")
""")

nb.md("""
**Back to the calculations.** The raw energies are Gabriel's archived Quantum ESPRESSO runs
(his `DFT/` run tree). `pipeline/extract_cedar_211.py` pulls, for each metal, the clean
(211) slab, the six RWGS adsorbates and the four gas molecules, using his selection rule (lowest
final-stage energy over adsorption sites), into `frozen/energies/cedar_211_energies.json`, along with
the run paths and settings.
""")

nb.code("""
ced = json.loads((EN / "cedar_211_energies.json").read_text())
print("final-stage settings:", {k: ced["settings_example"]["2"][k] for k in ("xc", "pw", "kpts", "spinpol", "smearing", "sigma", "fmax")})
diff = {}
for m in METALS:
    e = recs[m]["sps"]["ef"]["e_dft"]
    for sp, v in list(ced["metals"][m].items()) + list(ced["gas"].items()):
        diff[(m, sp)] = abs(v["E_eV"] - e[idx["*_s" if sp == "*" else sp]])
dd = pd.Series(diff)
rh_dev = float(dd.xs("Rh").max())
print(f"Rh: max |CEDAR - e_dft| = {rh_dev:.1e} eV over {len(dd.xs('Rh'))} energies")
print(f"all metals: {int((dd < 1e-9).sum())}/{len(dd)} exact; others (eV):")
dd[dd >= 1e-9].round(4)
""")

nb.md("""
Every Rh energy behind R1–R7 is the CEDAR value to the last digit. For the other five metals, 63 of
66 entries are exact. Three (Cu O\\*, Cu H\\*, Au OH\\*) are lower in the archive by up to 5 meV. Gabriel
traced them to other site runs in the same `211_334/<species>/` directories (`O1_bridge_GG`, `H1_fourf_GG`
and `O1_fourf_GG`; G.S.G., 2026-12-06), which this extraction's rule does not select. They do not
enter the benchmark.
""")

nb.code("""
Ef = np.array([recs[m]["sps"]["ef"]["ef_svd"] for m in METALS])        # metals x species
X = np.c_[Ef[:, idx["C*_s"]], Ef[:, idx["O*_s"]], np.ones(len(METALS))]
resid = Ef - X @ np.linalg.lstsq(X, Ef, rcond=None)[0]
plane = float(np.abs(resid).max())
print(f"largest departure of any species from a plane in (E_C*, E_O*): {plane:.2f} eV")
print("E_C*:", dict(zip(METALS, np.round(Ef[:, idx['C*_s']], 6))))
print("E_O*:", dict(zip(METALS, np.round(Ef[:, idx['O*_s']], 6))))
""")

nb.md("""
Species depart from any two-descriptor plane by up to about 0.66 eV, so these are independent
per-metal energies and not a scaling-model extrapolation. (The `provenance` note inside
`frozen/rwgs_rh_data.json`, added in an automated review in June, calls them a "descriptor/BEP
extrapolation … NOT a published Rh(211) DFT mechanism". The data do not support that wording.)
The Rh coordinates $E_\\mathrm{C^*} = -2.664678$ and $E_\\mathrm{O^*} = 1.090237$ eV quoted in the
paper are entries of the Rh `ef_svd` vector.

Now the barriers. The four adsorption steps are tagged `eq`, so they are barrierless in the
adsorption direction. R5 uses the CO–O class, R6 HO–H and R7 O–H.
""")

nb.code("""
bep = json.loads((EN / "rxnlab_bep_classes.json").read_text())["classes"]
rh = recs["Rh"]
rows = []
for k, rid in enumerate(RIDS, start=1):
    rx = rh["reac"][rid]; cls = rx["bep"][0]
    a, b = bep[cls]["alpha"], bep[cls]["beta"]
    ea = 0.0 if cls == "eq" else max(a * rx["dE"] + b, 0.0)
    rows.append({"R": k, "reaction": rx["reac"], "BEP": cls, "alpha": a, "beta": b, "dE": rx["dE"],
                 "Ea BEP": ea, "Ea stored": rx["Ea"], "source": bep[cls]["source"]})
rw = pd.DataFrame(rows).set_index("R")
mk = R.mechanism()
rw["Ea campaign"] = mk["Ea"]; rw["dE campaign (pre-reconciliation)"] = mk["dE0"] if "dE0" in mk else np.nan
rw.round(6)
""")

nb.code("""
bep_dev = float(np.max(np.abs(rw["Ea BEP"] - rw["Ea campaign"])))
dE_dev = float(np.max(np.abs(rw["dE"] - np.asarray(json.loads((ROOT / "frozen" / "rwgs_rh_data.json").read_text())["mechanism"]["dE_eV"]))))
print(f"BEP barriers vs campaign Ea: {bep_dev:.1e} eV;  record dE vs rwgs_rh_data dE: {dE_dev:.1e} eV")
P.claim("RWGS: dE = differences of raw DFT energies (and of ef_svd)", gauge, 0, 1e-9)
P.claim("RWGS: Rh e_dft = CEDAR QE runs", rh_dev, 0, 1e-9)
P.claim("RWGS: other-metal e_dft within 5 meV of CEDAR", float(dd.max()), 0, 0.005)
P.claim("RWGS: (211) energies are not a two-descriptor plane (eV)", plane, 0.3, 2.0)
P.claim("RWGS: BEP reproduces campaign forward barriers", bep_dev, 0, 1e-12)
P.claim("RWGS: record dE = campaign rwgs_rh_data dE", dE_dev, 0, 1e-12)
P.number("pnEnergyRhECStar", Ef[METALS.index("Rh"), idx["C*_s"]], -2.6646785, -2.6646775, "{:.6f}", "Rh(211) E_C* (eV)")
P.number("pnEnergyRhEOStar", Ef[METALS.index("Rh"), idx["O*_s"]], 1.0902365, 1.0902375, "{:.6f}", "Rh(211) E_O* (eV)")
""")

nb.md("""
## The appendix tables

Table `tbl:dft_energies` lists unreconciled reaction energies for all six metals in its own step
order: R4 is CO desorption, R5 is O\\*+H\\*→OH\\*, R6 is OH\\*+H\\*→H$_2$O\\*, and R7 is H$_2$O desorption.
Those steps are the reverses of campaign steps 3, 7, 6 and 4. We regenerate the table from the
records and register every entry.
""")

nb.code("""
TABLE = [("HTwoDiss", "2", +1), ("COTwoAds", "1", +1), ("COTwoSplit", "9", +1), ("CODes", "3", -1),
         ("OHForm", "15", -1), ("WaterForm", "14", -1), ("WaterDes", "4", -1)]
# Printed in main.tex c3b6d05, tbl:dft_energies (rows R1..R7, columns Cu Pd Pt Rh Ag Au)
PAPER = [[-0.54, -1.17, -1.21, -1.13, +0.38, +0.02], [-0.03, -0.04, -0.01, -0.31, -0.03, -0.02],
         [+0.50, +0.17, -0.27, -0.69, +2.29, +2.45], [+0.96, +1.97, +2.05, +2.08, +0.36, +0.67],
         [-0.75, -0.60, -0.32, -0.14, -1.73, -1.72], [+0.23, +0.12, +0.10, +0.49, -0.72, -0.83],
         [+0.38, +0.30, +0.42, +0.44, +0.19, +0.19]]
dft = pd.DataFrame({m: [s * recs[m]["reac"][rid]["dE"] for _, rid, s in TABLE] for m in METALS},
                   index=[n for n, _, _ in TABLE])
for j, m in enumerate(METALS):
    for i, (name, rid, s) in enumerate(TABLE):
        printed = PAPER[i][j]
        P.number(f"pnEnergyDft{m}{name}", s * recs[m]["reac"][rid]["dE"], round(printed - 0.005, 3),
                 round(printed + 0.005, 3), "{:+.2f}", f"tbl:dft_energies {m} {name} (eV)")
dft.round(2)
""")

nb.md("""
Each entry is registered with a band of ±0.005 eV around the value printed in `c3b6d05`, so a
recomputed value that does not round to the printed one fails the notebook.

Table `tbl:bep` prints the coefficients to two decimals. Only CO–O, HO–H and O–H enter the
benchmark (R5–R7).
""")

nb.code("""
BEP_ROWS = [("Hydrogenation", "H"), ("Dehydrogenation", "noH"), ("O--H", "O-H"), ("HO--H", "HO-H"),
            ("H--H", "H-H"), ("CO--O", "CO-O"), ("CO--OH", "CO-OH"), ("O--O", "O-O")]
bt = pd.DataFrame([{"paper row": p, "class": c, "alpha": bep[c]["alpha"], "beta": bep[c]["beta"],
                    "rxnlab source": bep[c]["source"], "rxnlab description": bep[c]["description"]}
                   for p, c in BEP_ROWS])
bt
""")

nb.md("""
Three provenance points from this table go to the issue report:

- **O–H and HO–H (R7, R6).** rxnlab attributes both to 10.1007/s10562-010-0477-y (Wang et al.
  2011, *Universal BEP relations for C–C, C–O, C–N, N–O, N–N and O–O dissociation*), which does not
  treat O–H bonds. The paper's table gives no source. The likely source is Wang et al. 2011, *(de)hydrogenation*
  (c1cp20547a), which rxnlab cites for H–H.
- **"Dehydrogenation" (0.73, 1.04)** is rxnlab's generic *no-H* class from Ulissi et al. 2017.
  The label and source in the paper should say so. It does not enter R5–R7.
- **CO–O (R5)** is recorded as `medford-data`, which the paper cites as Medford et al. 2014.

The (211) slabs were computed by Gabriel Gusmão (above). The paper's PBE / 500 eV / 4×4×1 statement
matches the runs, which are also spin-polarized with a dipole correction.
""")

nb.md("""
## All six metals: inputs for a synthetic benchmark on another (211) surface

The benchmark uses Rh, but the records hold the same seven steps on Cu, Pd, Pt, Ag and Au, so the
synthetic data generation can be extended to those metals without new calculations. Below we apply
the Rh rule to every metal: R1–R4 are barrierless in the adsorption direction, and R5–R7 take
$E_a = \\max(\\alpha\\,\\Delta E + \\beta, 0)$ from the same BEP classes. The descriptor coordinates
$E_\\mathrm{C^*}$ and $E_\\mathrm{O^*}$ place each metal on the usual activity map. The full set is
written to `results/rwgs_211_all_metals.json` in campaign step order.

Two caveats for anyone who extends the benchmark. First, these are energies **before** the
thermodynamic adjustment, which was done for Rh only (SI Section S1); the same adjustment would
have to be repeated per metal. Second, on Ag and Au the CO–O line gives a CO$_2^*$ dissociation
barrier *below* its reaction energy (the step is strongly endothermic there), which no physical
barrier can be. A generator should use $\\max(E_a, \\Delta E)$ for those steps.
""")

nb.code("""
BARRIERS = [("COTwoSplit", "9"), ("WaterSplit", "14"), ("OHSplit", "15")]   # campaign R5, R6, R7
# Values printed in si.tex (2 dp): Ea R5, R6, R7, then E_C*, E_O*
PRINTED = {"Cu": [1.26, 0.88, 1.51, -0.63, 1.43], "Pd": [1.17, 0.95, 1.41, -2.62, 2.10],
           "Pt": [1.06, 0.96, 1.23, -1.58, 1.77], "Rh": [0.95, 0.73, 1.11, -2.66, 1.09],
           "Ag": [1.73, 1.45, 2.14, 1.22, 2.63], "Au": [1.77, 1.51, 2.14, 0.71, 3.09]}
allm, stored_dev, clipped, below_dE = {}, 0.0, 0, []
for j, m in enumerate(METALS):
    rec = recs[m]; ea = {}
    for name, rid in BARRIERS:
        rx = rec["reac"][rid]; cls = rx["bep"][0]
        assert cls == rh["reac"][rid]["bep"][0]
        raw = bep[cls]["alpha"] * rx["dE"] + bep[cls]["beta"]
        clipped += raw < 0; ea[name] = max(raw, 0.0)
        stored_dev = max(stored_dev, abs(ea[name] - rx["Ea"]))
        if ea[name] < rx["dE"]:
            below_dE.append(f"{m} {name}")
    desc = {"E_C*": float(Ef[j, idx["C*_s"]]), "E_O*": float(Ef[j, idx["O*_s"]])}
    vals = [ea[n] for n, _ in BARRIERS] + [desc["E_C*"], desc["E_O*"]]
    tags = [f"pnEnergyBep{m}{n}" for n, _ in BARRIERS] + [f"pnEnergyDesc{m}C", f"pnEnergyDesc{m}O"]
    for tag, v, pr, what in zip(tags, vals, PRINTED[m], ["Ea R5", "Ea R6", "Ea R7", "E_C*", "E_O*"]):
        P.number(tag, v, round(pr - 0.005, 3), round(pr + 0.005, 3), "{:.2f}", f"{m}(211) {what} (eV)")
    allm[m] = {"steps": [rec["reac"][r]["reac"] for r in RIDS],
               "dE_eV": [rec["reac"][r]["dE"] for r in RIDS],
               "Ea_eV": [0.0] * 4 + [ea[n] for n, _ in BARRIERS],
               "bep_class": [rec["reac"][r]["bep"][0] for r in RIDS], **desc}
(ROOT / "results" / "rwgs_211_all_metals.json").write_text(json.dumps(
    {"note": "Unadjusted (211) energetics in campaign step order R1-R7; R1-R4 barrierless in the "
             "adsorption direction; R5-R7 from the BEP classes in frozen/energies/rxnlab_bep_classes.json. "
             "Thermodynamic adjustment was applied to Rh only. Where Ea < dE (see below), use max(Ea, dE).",
     "Ea_below_dE": below_dE, "metals": allm}, indent=1))
P.claim("all metals: BEP barriers = stored record Ea", stored_dev, 0, 1e-9)
P.claim("all metals: no BEP barrier clipped at zero", clipped, 0, 0)
P.claim("all metals: steps with Ea < dE are Ag and Au CO2* dissociation", below_dE == ["Ag COTwoSplit", "Au COTwoSplit"], 1, 1)
pd.DataFrame({m: allm[m]["Ea_eV"][4:] + [allm[m]["E_C*"], allm[m]["E_O*"]] for m in METALS},
             index=["Ea R5 CO2* diss.", "Ea R6 H2O* diss.", "Ea R7 OH* diss.", "E_C*", "E_O*"]).round(3)
""")

nb.code("""
P.claim("BEP classes used by R5-R7", sum(c in ("CO-O", "HO-H", "O-H") for c in rw.BEP), 3, 3)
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
