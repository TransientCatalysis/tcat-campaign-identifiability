"""Author `08_verification.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_08_verification.py               # author, guard, execute (~1 min cold)
    python examples/build_08_verification.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "08_verification.ipynb", min_cells=13, min_markdown=6)

nb.md("""
# 8. Two engines, one answer: verifying the forward models

Every number in this campaign comes from forward solves: a clean synthetic signal, then a
fit. If the forward is wrong, the "truth" is wrong, and so is every recovery statement
built on it. The archived study is a warning here. Its fixed-step 550 K solve put the
CO-oxidation reaction front in the wrong place (notebook 01).

So the TCAT forwards used here (`src/tcat_ident/coox.py`, `src/tcat_ident/rwgs.py`, both built on
`tcat-kinetics`) are checked against **independent** references produced by the second
engine, CIRCX (Gabriel Gusmão):

| Case | Reference | What is compared |
|---|---|---|
| CO oxidation, 500 K PFR (E1) | CIRCX Radau reference `frozen/tcat_500K_truth.json` (hash recorded in circx v0.1.0 `examples/validation/e1_500k/`), 401 loadings to 100 g | outlet gas |
| Rh(211) RWGS, 750 K, two site pools | circx v0.1.0 `examples/validation/rwgs_750k/`, 80-digit arithmetic, 10 loadings | rate constants, inlet coverages, gas, 8 coverages, net R5 |

Cold runtime: about 1 minute. Both references are pinned by SHA-256 in `frozen/`; circx is
v0.1.0 (doi:10.5281/zenodo.24916796).
""")

nb.code("""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd().parent
sys.path[:0] = [str(ROOT / "src")]
from tcat_ident import coox as C
from tcat_ident import rwgs as R
from tcat_ident.paper import PaperClaims

P = PaperClaims("08_verification")

def pinned(path, digest):
    raw = (ROOT / path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest, f"{path} is not the pinned reference"
    return json.loads(raw)
""")

nb.md("""
## CO oxidation at 500 K

The reference is the singular-perturbation Radau solve of the three-step Langmuir–Hinshelwood
mechanism (Eyring prefactors, $E_a$ = 0, 0.981, 0.75 eV), integrated with its own
$\\varepsilon$-convergence check. TCAT runs the same mechanism through `C.pfr` on the
reference's 401 catalyst loadings. Differences are reported in units of the campaign GC noise,
$\\sigma=\\max(0.01|y|, 10^{-4})$.
""")

nb.code("""
ref = json.loads((ROOT / "frozen" / "tcat_500K_truth.json").read_text())
W = np.array([r["W"] for r in ref["rows"]])
gas_ref = np.array([r["gas"] for r in ref["rows"]])
gas = C.pfr(np.full(3, C.eyring(500.0)), C.EA_TRUE, 500.0, W)
sigma = np.maximum(0.01 * np.abs(gas_ref), 1e-4)
e1_sigma = float(np.max(np.abs(gas - gas_ref) / sigma))
print(f"{len(W)} loadings, 0 to {W[-1]:.0f} g")
print(f"max |TCAT - CIRCX| = {np.max(np.abs(gas - gas_ref)):.3e} (mole fraction), {e1_sigma:.2e} sigma")
print(f"trace CO at {W[-1]:.0f} g: TCAT {gas[-1, 0]:.6e}, reference {gas_ref[-1, 0]:.6e}")
""")

nb.md("""
The two agree to the last bit, including the trace CO left at 100 g (about $2.4\\times10^{-18}$),
far below any GC floor. This is the forward that regenerated E1 and moved the archived
100 g point by $-4.1\\sigma$. That move was the archived solver's error, not noise.
""")

nb.code("""
P.claim("E1 500 K: max deviation from CIRCX reference (sigma)", e1_sigma, 0, 1e-6)
P.claim("E1 500 K: trace CO at 100 g relative difference",
        abs(gas[-1, 0] - gas_ref[-1, 0]) / gas_ref[-1, 0], 0, 1e-6)
""")

nb.md("""
## RWGS at 750 K: two site pools, an 80-digit reference

The RWGS bed is the hard case. It has seven steps on two site types (`*_h`, `*_s`), and its
pseudo-steady-state surface has gross-to-net flux ratios near $10^{15}$, at the float64 limit.
Gabriel's reference solves the same bed in 80-digit arithmetic at 750 K and 10 bar, with the
archived inlet site capacities (0.36404 / 0.63596) held along the bed.

TCAT normally uses an equal 0.5 / 0.5 split (rebuild log §4). For this comparison we set the
reference's capacities, which is the **only** change, and solve the bed in float64.
""")

nb.code("""
ref = pinned("frozen/circx/rwgs_750k_mp80.json",
             "00bceb276c9c7294857dcf92540d4ee4ad6424c808b29e5d056f39292cff05af")
mk = R.mechanism()
lf, lr = (np.asarray(a) for a in R.logk(mk["logA"], mk["Ea"], 750.0, 1.0))
dlogk = max(np.max(np.abs(lf - ref["forward_log_k"])), np.max(np.abs(lr - ref["reverse_log_k"])))
default_caps = dict(mk["targets"])
mk["targets"] = {"h": ref["site_capacity"][0], "s": ref["site_capacity"][1]}
try:
    Wr = [p["W_g"] for p in ref["points"]]
    y, th = R.pfr(mk["logA"], mk["Ea"], 750.0, Wr, y_feed=tuple(ref["inlet"]["gas"]), return_surface=True)
    th_in = np.asarray(R.feed_root(mk["logA"], mk["Ea"], 750.0, np.array(ref["inlet"]["gas"])))
    r5 = np.array([float(np.asarray(R.surface_root(lf, lr, yi * mk["P_bar"], ti)[2])[4]) for yi, ti in zip(y, th)])
finally:
    mk["targets"] = default_caps
print("TCAT default capacities restored:", mk["targets"])
""")

nb.code("""
g_ref = np.array([p["gas"] for p in ref["points"]])
t_ref = np.array([p["theta"] for p in ref["points"]])
r5_ref = np.array([p["net_R5_per_s"] for p in ref["points"]])
rel = lambda a, b, floor: float(np.max(np.abs(a - b) / np.maximum(np.abs(b), floor)))
rw = {"ln k (fwd and rev), max |diff|": dlogk,
      "inlet coverages, max |diff|": float(np.max(np.abs(th_in - ref["inlet"]["theta"]))),
      "gas, max relative diff": rel(y, g_ref, 1e-12),
      "gas, max diff in GC sigma": float(np.max(np.abs(y - g_ref) / np.maximum(0.01 * np.abs(g_ref), 1e-4))),
      "coverages, max |diff|": float(np.max(np.abs(th - t_ref))),
      "net R5, max relative diff": rel(r5, r5_ref, 1e-300)}
pd.Series(rw, name="TCAT vs CIRCX 80-digit").to_frame()
""")

nb.md("""
Float64 TCAT agrees with the 80-digit reference to about $10^{-11}$ in gas composition and
coverages, and to about $10^{-10}$ in the net R5 rate, the quantity the RWGS identifiability
results are about. That is roughly nine orders of magnitude below the GC noise. Any
difference between the regenerated and archived RWGS results therefore comes from the
**site-capacity convention**, which is a modelling choice, and not from the solver.
""")

nb.code("""
P.claim("RWGS ln k identical to reference", rw["ln k (fwd and rev), max |diff|"], 0, 1e-12)
P.claim("RWGS inlet coverages", rw["inlet coverages, max |diff|"], 0, 1e-12)
P.claim("RWGS gas, relative", rw["gas, max relative diff"], 0, 1e-9)
P.claim("RWGS gas, in sigma", rw["gas, max diff in GC sigma"], 0, 1e-6)
P.claim("RWGS coverages", rw["coverages, max |diff|"], 0, 1e-9)
P.claim("RWGS net R5, relative", rw["net R5, max relative diff"], 0, 1e-8)
stored = json.loads((ROOT / "results" / "validate_circx_rwgs750_v3.json").read_text())
P.claim("live run reproduces stored validation (gas rel)", abs(rw["gas, max relative diff"] - stored["gas_max_rel"]), 0, 1e-12)
""")

nb.md("""
## What is not verified here

- The **E8** CSTR and isotope switch are compared with CIRCX in circx v0.1.0
  (`examples/validation/e8_500k/`). The independent TCAT fit is `pipeline/fit_e1_e8.py`; see notebook 03.
- The **Harrick isotope-switch** forward is checked against the CIRCX fixtures in notebook 07.
  The appendix's repeated-noise fits wait on Gabriel's generator.
- The paper's **adjoint vs finite-difference** gradient statement refers to archived rxnlab code.
  The fits here use finite-difference Jacobians in bounded TRF, so that statement needs rewriting
  against the new forward.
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
