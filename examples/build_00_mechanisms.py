"""Author `00_mechanisms.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_00_mechanisms.py               # author, guard, execute (~10 s cold)
    python examples/build_00_mechanisms.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "00_mechanisms.ipynb", min_cells=30, min_markdown=15)

nb.md("""
# 0. The mechanisms: model-specs, Eyring rate constants and detailed balance

Paper: Tab. `coox_mechanism`, Tab. `rwgs_mechanism`, Fig. `pes`, Sec. `rwgs_thermo` with
Tab. `keq_match`, and the rank statement in the appendix on reference energies
(rank(**M**) = 7).

Every later notebook fits kinetic parameters to synthetic data. Those data come from two
fixed mechanisms, and this notebook pins them down. It teaches three things:

1. **The mechanism as a `model-spec`.** TCAT stores a mechanism as a JSON document: gas
   species, adsorbates, sites and reversible steps. `tcat_kinetics` compiles that document
   into mass-action rate laws. Nothing about rates is hand-coded in the campaign.
2. **Rate constants from transition-state theory.** The generating constants use the Eyring
   prefactor $k_BT/h$ and a forward barrier $E_a$.
3. **Detailed balance.** Each reverse constant follows from the forward constant and the
   step's reaction energy (and, for RWGS, its entropy). So the rate constants cannot
   disagree with the thermochemistry.

Every number the paper prints in the two mechanism tables, the energy diagram and the
equilibrium table is recomputed here from the campaign code and registered as a claim.

Cold runtime: about 10 seconds. Nothing is read from `results/`; everything is computed
from `specs/`, `frozen/` and `src/tcat_ident/`.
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

P = PaperClaims("00_mechanisms")
KB, H = C.KB_EV, C.H_EV_S
spec = json.loads((ROOT / "specs" / "model-spec-co-ox-3step-lh.json").read_text())
print(spec["spec_id"], "-", spec["name"])
""")

nb.md("""
## Part A: CO oxidation as a model-spec

The CO-oxidation spec lists three gases, two adsorbates on one site type, and three
reversible steps. Each step has a forward and a reverse rate constant, so the spec has six
free parameters, stored as $\\log_{10} k$ with bounds. The bounds belong to the campaign: they
are what a kineticist could defend without knowing the answer.
""")

nb.code("""
mech, dtheta_dt, rates, coeff, order = C._model()
print("gas:", mech.gas, " adsorbates:", mech.adsorbates, " activity basis:", mech.activity_basis)
pd.DataFrame([{"step": s["name"], "equation": s["equation"], "reversible": s["reversible"],
               "forward k": mech.constant_names[s["forward_index"]],
               "reverse k": mech.constant_names[s["reverse_index"]]} for s in mech.steps])
""")

nb.md("""
`tcat_kinetics.integrate.compile_rhs` turns the document into two functions: the net rate
of each step, and $d\\theta/dt$ for the adsorbates. As a check, we compare the compiled rates
with mass action written out by hand at an arbitrary state. The gas enters through its
activity, which is the mole fraction on this spec's basis (the reactor runs at 1 bar).
""")

nb.code("""
import jax.numpy as jnp

rng = np.random.default_rng(0)
th = np.array([0.31, 0.27]); y = np.array([0.2, 0.3, 0.1]); k = 10 ** rng.uniform(-2, 2, 6)
vac = 1 - th.sum()
o = order
by_hand = np.array([k[o["k1"]] * y[0] * vac - k[o["k_1"]] * th[0],
                    k[o["k2"]] * y[1] * vac ** 2 - k[o["k_2"]] * th[1] ** 2,
                    k[o["k3"]] * th[0] * th[1] - k[o["k_3"]] * y[2] * vac ** 2])
compiled = np.asarray(rates(jnp.asarray(th), jnp.asarray(y), jnp.asarray(k)))
print("compiled:", compiled); print("by hand: ", by_hand)
assert np.allclose(compiled, by_hand, rtol=1e-13, atol=0)
P.claim("compile_rhs reproduces hand-written mass action", float(np.max(np.abs(compiled / by_hand - 1))), 0, 1e-13)
""")

nb.md("""
## Eyring rate constants and detailed balance

The generating constants use transition-state theory with a fixed prefactor,

$$k_f = \\frac{k_BT}{h}\\,e^{-E_{a,f}/k_BT}, \\qquad
k_r = k_f\\,e^{\\Delta E/k_BT},$$

so that $k_f/k_r = e^{-\\Delta E/k_BT}$ for every step. The second relation is detailed
balance: the reverse barrier is $E_{a,r} = E_{a,f} - \\Delta E$ and is never set
independently. `coox.rate_constants` implements this; below we check it against the formula
and confirm that the generating constants fall inside the spec's bounds at all three campaign
temperatures.
""")

nb.code("""
bounds = {p["name"]: p["bounds"] for p in spec["free_parameters"]}
rows = []
for T in (450.0, 500.0, 550.0):
    logA, Ea = C.truth_params(T)
    k = np.asarray(C.rate_constants(logA, Ea, T))
    kf = KB * T / H * np.exp(-C.EA_TRUE / (KB * T))
    kr = kf * np.exp(C.DE / (KB * T))
    expect = {"k1": kf[0], "k_1": kr[0], "k2": kf[1], "k_2": kr[1], "k3": kf[2], "k_3": kr[2]}
    for name, i in order.items():
        assert np.isclose(k[i], expect[name], rtol=1e-12)
        lo, hi = bounds[name]
        rows.append({"T (K)": T, "constant": name, "log10 k": np.log10(k[i]), "spec bounds": (lo, hi),
                     "inside": lo <= np.log10(k[i]) <= hi})
table = pd.DataFrame(rows)
P.claim("generating log10 k inside the spec bounds at 450/500/550 K", int(table.inside.all()), 1, 1)
table.pivot(index="constant", columns="T (K)", values="log10 k").round(2)
""")

nb.md("""
### Tab. `coox_mechanism`

The table prints forward barriers, reverse barriers and $\\Delta E = E_{a,f} - E_{a,r}$ to two
decimals. The campaign stores $E_{a,f}$ = (0, 0.981, 0.750) eV and $\\Delta E$ =
($-0.223$, $-1.288$, $-1.576$) eV. The text (Sec. `mechanism`) repeats three of them: R2 and
R3 forward barriers of 0.98 and 0.75 eV, reverse barriers for R2 and R3 of "at least
2.27 eV", and a CO desorption barrier of 0.22 eV.
""")

nb.code("""
Ear = C.EA_TRUE - C.DE
tab = pd.DataFrame({"Ea,f (eV)": C.EA_TRUE, "Ea,r (eV)": Ear, "dE (eV)": C.DE},
                   index=["R1 CO ads.", "R2 O2 diss. ads.", "R3 CO*+O*"])
P.number("pnMechCoEafTwo", C.EA_TRUE[1], 0.975, 0.985, "{:.2f}", "CO-ox R2 forward barrier (eV)")
P.number("pnMechCoEafThree", C.EA_TRUE[2], 0.745, 0.755, "{:.2f}", "CO-ox R3 forward barrier (eV)")
P.number("pnMechCoEarOne", Ear[0], 0.215, 0.225, "{:.2f}", "CO-ox R1 reverse (CO desorption) barrier (eV)")
P.number("pnMechCoEarTwo", Ear[1], 2.265, 2.275, "{:.2f}", "CO-ox R2 reverse barrier (eV)")
P.number("pnMechCoEarThree", Ear[2], 2.325, 2.335, "{:.2f}", "CO-ox R3 reverse barrier (eV)")
P.number("pnMechCoDEOne", C.DE[0], -0.225, -0.215, "{:.2f}", "CO-ox R1 Delta E (eV)")
P.number("pnMechCoDETwo", C.DE[1], -1.295, -1.285, "{:.2f}", "CO-ox R2 Delta E (eV)")
P.number("pnMechCoDEThree", C.DE[2], -1.585, -1.575, "{:.2f}", "CO-ox R3 Delta E (eV)")
P.claim("CO-ox reverse barriers of R2 and R3 are at least 2.27 eV", float(min(Ear[1:])), 2.265, 10)
tab.round(3)
""")

nb.md("""
One property of this mechanism is worth stating plainly. The CO-oxidation energies are the
original descriptor values, not reconciled to gas thermochemistry. Summed over the overall
reaction CO + ½O$_2$ → CO$_2$ they give the value below, whereas the tabulated standard
enthalpy is about $-2.93$ eV ($-283$ kJ mol$^{-1}$). The paper runs this benchmark far from
equilibrium (Sec. `mechanism`), so the overall equilibrium constant never enters the data.
The rate constants are still consistent with *their own* energies by construction.
""")

nb.code("""
overall = C.DE @ np.array([1.0, 0.5, 1.0])
print(f"sum of step energies for CO + 1/2 O2 -> CO2: {overall:+.3f} eV")
""")

nb.md("""
## Part B: RWGS on Rh, a two-site mechanism

The RWGS mechanism has seven steps on two site types: hollow sites $^*_h$ for H, and step
sites $^*_s$ for everything else. Its model-spec is `specs/model-spec-rwgs-two-site-rh211.json`
(two site types, split evenly, with random-mixing pair fractions), and `src/tcat_ident/rwgs.py`
takes every step rate from `tcat_kinetics` on it; barriers and energies come from `frozen/`.
With random mixing every rate is plain mass action on coverages per total site, as in the
archived calculation (rebuild log §5).

The rate constants follow the same pattern, with a reaction entropy carried per step:

$$\\ln k_f = \\ln A - \\frac{E_a}{k_BT}, \\qquad
\\ln k_r = \\ln k_f + \\frac{\\Delta E_j - T\\Delta S_j}{k_BT},$$

with $\\ln A = \\ln(k_B\\cdot 750\\,\\mathrm{K}/h)$ for every step (a temperature-independent
prefactor, unlike CO oxidation).
""")

nb.code("""
mk = R.mechanism()
species = mk["species"]
pd.DataFrame(mk["M"].astype(int), index=species, columns=[f"R{j}" for j in (1, 2, 3, 4, 5, 6, 7)])
""")

nb.md("""
### Rank of the stoichiometric matrix

The appendix states: 12 species (4 gas, 6 adsorbates, 2 vacant-site types), 7 reactions,
3 elements and 2 site types, so $\\dim\\ker(\\mathbf{M}^\\intercal) = 5$, $\\dim\\ker\\mathbf{M}
= 0$ and $\\operatorname{rank}\\mathbf{M} = 7 = m$. We check the rank numerically, and we
check that the five conservation laws (C, O, H, hollow sites, step sites) span the left null
space. We also check the referencing claim: deleting the rows of the five reference species
(CO$_2$, CO, H$_2$, $^*_h$, $^*_s$) leaves a square, full-rank matrix.
""")

nb.code("""
M = mk["M"]
comp = {"CO2_g": (1, 2, 0, 0, 0), "H2_g": (0, 0, 2, 0, 0), "CO_g": (1, 1, 0, 0, 0), "H2O_g": (0, 1, 2, 0, 0),
        "*_h": (0, 0, 0, 1, 0), "H*_h": (0, 0, 1, 1, 0), "*_s": (0, 0, 0, 0, 1), "CO2*_s": (1, 2, 0, 0, 1),
        "CO*_s": (1, 1, 0, 0, 1), "O*_s": (0, 1, 0, 0, 1), "OH*_s": (0, 1, 1, 0, 1), "H2O*_s": (0, 1, 2, 0, 1)}
A = np.array([comp[s] for s in species], float)       # species x (C, O, H, *_h, *_s)
rank = np.linalg.matrix_rank(M)
left_null = M.shape[0] - rank
refs = ["CO2_g", "CO_g", "H2_g", "*_h", "*_s"]
Mbar = M[[i for i, s in enumerate(species) if s not in refs]]
print(f"n = {M.shape[0]}, m = {M.shape[1]}, rank M = {rank}, dim ker M^T = {left_null}, dim ker M = {M.shape[1] - rank}")
print("conservation laws annihilate M:", np.abs(A.T @ M).max() == 0, "; rank of the law matrix:", np.linalg.matrix_rank(A))
print("reduced matrix:", Mbar.shape, "rank", np.linalg.matrix_rank(Mbar))
assert np.abs(A.T @ M).max() == 0
P.number("pnMechRwgsRankM", rank, 6.5, 7.5, "{:.0f}", "RWGS rank(M)")
P.number("pnMechRwgsLeftNull", left_null, 4.5, 5.5, "{:.0f}", "RWGS dim ker(M^T) = n_a + n_s")
P.claim("RWGS n species", M.shape[0], 12, 12)
P.claim("RWGS m reactions", M.shape[1], 7, 7)
P.claim("RWGS dim ker M", M.shape[1] - rank, 0, 0)
P.claim("conservation-law matrix has rank 5", np.linalg.matrix_rank(A), 5, 5)
P.claim("reference-reduced matrix is square and full rank", int(Mbar.shape == (7, 7) and np.linalg.matrix_rank(Mbar) == 7), 1, 1)
""")

nb.md("""
### Tab. `rwgs_mechanism`

The table prints the **archived** Rh energetics (before reconciliation): forward barriers,
reverse barriers $E_{a,r} = E_{a,f} - \\Delta E$, and $\\Delta E$. Its note gives the three
values that the reconciliation changes: $\\Delta E_3$, $\\Delta E_5$ and $E_{a,r,5}$.
""")

nb.code("""
Ea, dE0, dE = mk["Ea"] + 0.0, mk["dE0"], mk["dE"]
tab = pd.DataFrame({"Ea,f": Ea, "Ea,r (archived)": Ea - dE0, "dE (archived)": dE0,
                    "dE (reconciled)": dE, "Ea,r (reconciled)": Ea - dE, "dS (eV/K)": mk["dS"]},
                   index=[f"R{j}" for j in range(1, 8)])
tab.round(4)
""")

nb.md("""
The registration below uses literal bands at the table's two-decimal precision. One entry
differs from the paper: the archived $\\Delta E_3 = -2.0846$ eV rounds to $-2.08$ (and
$E_{a,r,3}$ to 2.08), where the table prints $-2.09$ and 2.09. The TCAT value is registered.
""")

nb.code("""
P.number("pnMechRwgsEafFive", Ea[4], 0.945, 0.955, "{:.2f}", "RWGS R5 forward barrier (eV)")
P.number("pnMechRwgsEafSix", Ea[5], 0.725, 0.735, "{:.2f}", "RWGS R6 forward barrier (eV)")
P.number("pnMechRwgsEafSeven", Ea[6], 1.105, 1.115, "{:.2f}", "RWGS R7 forward barrier (eV)")
EAR_BANDS = [(0.305, 0.315), (1.125, 1.135), (2.075, 2.085), (0.435, 0.445),
             (1.635, 1.645), (1.215, 1.225), (0.965, 0.975)]
DE_BANDS = [(-0.315, -0.305), (-1.135, -1.125), (-2.085, -2.075), (-0.445, -0.435),
            (-0.695, -0.685), (-0.495, -0.485), (0.135, 0.145)]
words = ["One", "Two", "Three", "Four", "Five", "Six", "Seven"]
for j, w in enumerate(words):
    P.number(f"pnMechRwgsEar{w}", Ea[j] - dE0[j], *EAR_BANDS[j], "{:.2f}", f"RWGS R{j + 1} archived reverse barrier (eV)")
    P.number(f"pnMechRwgsDE{w}", dE0[j], *DE_BANDS[j], "{:+.2f}", f"RWGS R{j + 1} archived Delta E (eV)")
P.number("pnMechRwgsRecDEThree", dE[2], -1.435, -1.425, "{:.2f}", "RWGS reconciled Delta E_3 (eV)")
P.number("pnMechRwgsRecDEFive", dE[4], -0.365, -0.355, "{:.2f}", "RWGS reconciled Delta E_5 (eV)")
P.number("pnMechRwgsRecEarFive", Ea[4] - dE[4], 1.305, 1.315, "{:.2f}", "RWGS reconciled reverse barrier of R5 (eV)")
P.claim("R1-R4 barrierless in the adsorption direction", float(np.abs(Ea[:4]).max()), 0, 0)
""")

nb.md("""
## Thermodynamic reconciliation (Sec. `rwgs_thermo`)

The archived step energies sum to +0.749 eV for CO$_2$ + H$_2$ → CO + H$_2$O, far from the
gas-phase value. The reconciliation (i) gives each adsorption step the full gas-phase
standard entropy (immobile adsorbate), (ii) moves the net reaction energy to the 298 K
target $\\Delta H^\\circ = 0.427$ eV through R5, and (iii) adds +0.65 eV to both R3 and R5,
which destabilises CO\\* and cancels around the cycle.

The cycle vector $\\boldsymbol{\\nu}$ (one turnover, signs relative to the table directions)
is the null vector of the surface block of $\\mathbf{M}$. We decompose the change in each
step's energy and check that it is exactly that recipe.
""")

nb.code("""
v = mk["v"]
print("cycle vector:", np.rint(v).astype(int), " gas change per turnover:", np.rint(mk["gas_stoich"]).astype(int))
shift = dE - dE0
net_raw, net_rec, net_dS = v @ dE0, v @ dE, v @ mk["dS"]
print(f"net dE archived {net_raw:+.4f} eV -> reconciled {net_rec:+.4f} eV; net dS {net_dS:.4e} eV/K")
print("per-step shift (eV):", np.round(shift, 4))
delta = json.loads((ROOT / "frozen" / "rwgs_thermo_correction_v2.json").read_text())["depoison_delta_eV"]
assert np.allclose(shift[[0, 1, 3, 5, 6]], 0) and np.isclose(shift[2], delta)
assert np.isclose(shift[4], delta + (net_rec - net_raw))         # R5 carries the de-poisoning AND the net fix
assert np.isclose(v[2] * delta + v[4] * delta, 0)                 # the +0.65 pair cancels around the cycle
P.number("pnMechRwgsDeltaH", net_rec, 0.4265, 0.4275, "{:.3f}", "RWGS reconciled net Delta H (eV)")
P.number("pnMechRwgsDeltaS", net_dS * 1e4, 4.35295, 4.35305, "{:.4f}", "RWGS net Delta S, x1e-4 eV/K (Sec. rwgs_thermo)")
P.number("pnMechRwgsDeltaSShort", net_dS * 1e4, 4.345, 4.355, "{:.2f}", "RWGS net Delta S, x1e-4 eV/K (Sec. mechanism)")
_ = P.number("pnMechRwgsDepoison", delta, 0.645, 0.655, "{:.2f}", "CO* de-poisoning redistribution (eV)")
""")

nb.md("""
### Detailed balance across the cycle

Because every reverse constant is built from $\\Delta E_j - T\\Delta S_j$, the product of the
step equilibrium constants around the cycle must equal the overall
$K_{\\mathrm{RWGS}}(T) = \\exp[-\\Delta G^\\circ_{\\mathrm{net}}(T)/k_BT]$ for any prefactors and
barriers. We check that with the constants `rwgs.logk` actually hands the forward model, at
the five campaign temperatures and with random barriers.

The paper also prints $K_{\\mathrm{RWGS}} = 0.211109$ at 750 K and compares it with the NIST
value 0.162947; that NIST number is an external input here, used only to recompute the
16.74 meV free-energy gap.
""")

nb.code("""
rng = np.random.default_rng(1)
worst = 0.0
for T in (700.0, 730.0, 750.0, 780.0, 800.0):
    dG = v @ (dE - T * mk["dS"])
    for logA, Ea_try in ((mk["logA"], mk["Ea"]), (rng.uniform(20, 35, 7), rng.uniform(0, 1.5, 7))):
        lf, lr = R.logk(logA, Ea_try, T)
        worst = max(worst, abs(v @ (lf - lr) + dG / (R.KB * T)))
print(f"largest |ln prod K_j^nu_j - ln K_RWGS| over T and parameter draws: {worst:.1e}")
P.claim("cycle product of step K equals K_RWGS (ln units)", worst, 0, 1e-10)
K750 = np.exp(-(v @ (dE - 750 * mk["dS"])) / (R.KB * 750))
K_NIST_750 = 0.162947                       # paper's NIST WebBook value (external input)
gap = R.KB * 750 * np.log(K750 / K_NIST_750) * 1e3
P.number("pnMechKRwgsSevenFifty", K750, 0.2111085, 0.2111095, "{:.6f}", "model K_RWGS at 750 K")
P.number("pnMechNistGapMeV", gap, 16.735, 16.745, "{:.2f}", "NIST minus model reaction free energy at 750 K (meV)")
print(f"K_RWGS(750 K) = {K750:.6f}; NIST gap = {gap:.2f} meV")
""")

nb.md("""
### Tab. `keq_match`

For each temperature the table lists $\\Delta G_{\\mathrm{net}}$, the model $K$, the empirical
correlation $K^{\\mathrm{corr}} = \\exp(-4577.8/T + 4.33)$ used by the original benchmark, the
equilibrium conversions $X_{\\mathrm{eq}} = \\sqrt K/(1+\\sqrt K)$ for an equimolar feed, and
$K$ for the unreconciled energies (bare $\\Delta E$, zero entropy).

Two columns differ from the printed table at its own precision, and the TCAT values are
registered:

* $\\Delta G_{\\mathrm{net}}$ at 780 K is 0.08747 eV, which rounds to 0.087; the table prints
  0.088 (what one gets with $\\Delta S$ rounded to $4.35\\times10^{-4}$).
* The unreconciled column at 700, 730 and 750 K. The archived net energy is 0.7490 eV;
  the printed values (4.0, 6.6, 9.1 $\\times10^{-6}$) are reproduced only with 0.75 eV.
""")

nb.code("""
TWORDS = {700: "SevenHundred", 730: "SevenThirty", 750: "SevenFifty", 780: "SevenEighty", 800: "EightHundred"}
BANDS = {   # literal bands at the printed precision: dG, K_model, K_corr, X_model, X_corr, K_unrec mantissa
    700: [(0.1215, 0.1225), (0.1315, 0.1325), (0.1095, 0.1105), (26.55, 26.65), (24.85, 24.95), (4.05, 4.15)],
    730: [(0.1085, 0.1095), (0.1755, 0.1765), (0.1435, 0.1445), (29.55, 29.65), (27.45, 27.55), (6.65, 6.75)],
    750: [(0.1005, 0.1015), (0.2105, 0.2115), (0.1695, 0.1705), (31.45, 31.55), (29.15, 29.25), (9.25, 9.35)],
    780: [(0.0865, 0.0875), (0.2715, 0.2725), (0.2145, 0.2155), (34.25, 34.35), (31.65, 31.75), (1.35, 1.45)],
    800: [(0.0785, 0.0795), (0.3185, 0.3195), (0.2485, 0.2495), (36.05, 36.15), (33.25, 33.35), (1.85, 1.95)],
}
X = lambda K: 100 * np.sqrt(K) / (1 + np.sqrt(K))
rows = []
for T, w in TWORDS.items():
    dG = v @ (dE - T * mk["dS"])
    K, Kc, Ku = np.exp(-dG / (R.KB * T)), np.exp(-4577.8 / T + 4.33), np.exp(-net_raw / (R.KB * T))
    expo = -6 if Ku < 1e-5 else -5
    vals = [dG, K, Kc, X(K), X(Kc), Ku / 10.0 ** expo]
    names = ["DeltaG", "Kmodel", "Kcorr", "Xmodel", "Xcorr", "Kunrec"]
    fmts = ["{:.3f}", "{:.3f}", "{:.3f}", "{:.1f}", "{:.1f}", "{:.1f}"]
    for val, name, fmt, band in zip(vals, names, fmts, BANDS[T]):
        what = f"keq_match {name} at {T} K" + (f" (mantissa, x1e{expo})" if name == "Kunrec" else "")
        P.number(f"pnMechKeq{name}{w}", val, *band, fmt, what)
    rows.append({"T (K)": T, "dG_net (eV)": dG, "K model": K, "K corr": Kc, "X model (%)": X(K),
                 "X corr (%)": X(Kc), "K unrec.": Ku, "K unrec. at 0.75 eV": np.exp(-0.75 / (R.KB * T))})
pd.DataFrame(rows).set_index("T (K)").map(lambda x: f"{x:.4g}")
""")

nb.md("""
## Fig. `pes`: the cycle on an energy diagram

`figures/build_pes_tcat.py` (adapted from the Overleaf `plot_rwgs_energy.py`) walks one
feasible sequence, R1 → R2 → R5 → R7 ← R6 ← R4 ← R3 ←, summing archived step energies for
panel (a) and reconciled $\\Delta H_j - T\\Delta S_j$ at 723 K for panel (b). It recomputes
every level from `rwgs.mechanism()` and checks it against the values in the Overleaf data
file to $10^{-12}$ eV. Transition states are drawn for the three activated steps only.
""")

nb.code("""
import build_pes_tcat as F

raw, ts, free = F.levels()
F.check_against_archive(raw, ts, free)
P.number("pnMechPesRawNet", raw[-1], 0.7485, 0.7495, "{:+.3f}", "Fig. pes (a) net electronic energy (eV)")
P.number("pnMechPesFreeNet", free[-1], 0.1115, 0.1125, "{:+.3f}", "Fig. pes (b) net standard free energy at 723 K (eV)")
out = ROOT / "results" / "figures"; out.mkdir(parents=True, exist_ok=True)
F.draw(raw, ts, free, out / "rwgs_seven_step_cycle_tcat.pdf", out / "rwgs_seven_step_cycle_tcat.png")
from IPython.display import Image
Image(str(out / "rwgs_seven_step_cycle_tcat.png"))
""")

nb.md("""
## What is not checked here

* The descriptor coordinates in Sec. `mechanism` ($E_{\\mathrm{C}^*} = -2.664678$ eV,
  $E_{\\mathrm{O}^*} = 1.090237$ eV for Rh; 1.62 and 1.70 eV for the CO-oxidation O\\*/CO\\*)
  are not in any campaign input; the campaign starts from the step energies.
* The NIST value $K_{\\mathrm{RWGS}} = 0.162947$ at 750 K is taken from the paper, not
  recomputed from NIST data.
* Site capacities, which matter for the RWGS forward model but not for the mechanism, are
  discussed in notebook 01.

## Claims

Every number above that the paper prints is registered here and written to
`results/paper_numbers/00_mechanisms.json`.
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
