"""Fig. identifiability: local Fisher information for (Ea2, Ea3) of CO oxidation.

Designs are the paper's gas experiments (Table experiments), with the paper's noise law:
  E1  500 K PFR, W = 0 (inlet), 1, 2, 5, 10, 20, 30, 50, 70, 100 g
  E2  450 K PFR, W = 1, 2, 5, 10, 20, 30, 50, 70, 100 g
  E4  550 K PFR, W = 0.25 ... 4 g (ten loadings near the CO depletion front)
  gas readings: outlet CO, O2, CO2, sigma = max(0.01 |y|, 1e-4) at the noise-free values;
  equimolar feed, Eyring prefactor at each T, Ea1 frozen, parameters (Ea2, Ea3) at C.EA_TRUE.
Coverage readings at the gas-experiment conditions (same loadings): band amplitudes
1.0 theta_CO* and 0.8 theta_O* at each outlet, sigma 0.01, reported separately so that the
paper can state how much they change the weak direction. FIM_sum is the gas-only sum.
Jacobian by central differences (H = 1e-5 eV) on a converged Radau solve; the step check
repeats the sums at 1e-4 and 1e-6 eV.

Until 2026-12-09 this script used the eight archived designs of scripts/fisher_information.py
(50:50 at 450/500/700 K, 3% CO feed, constant sigma); see docs/rebuild-log.md.
Cold runtime: about 1 minute.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import coox as C  # noqa: E402

EXPERIMENTS = {
    "E1": (500.0, [0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0]),
    "E2": (450.0, [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0]),
    "E4": (550.0, [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]),
}
BANDS = np.array([1.0, 0.8])
SIG_BAND = 0.01
H = 1e-5
STEPS = (1e-4, 1e-5, 1e-6)


def x_true():
    return np.array(C.EA_TRUE[1:3], float)


def forward(ea_free, T, W):
    """Gas readings (flattened [CO, O2, CO2] per loading) and band amplitudes at each outlet."""
    y, th = C.pfr(np.full(3, C.eyring(T)), np.r_[0.0, ea_free], T, W, return_surface=True)
    return y.ravel(), (th[:, 1:] * BANDS).ravel()


def sigma_gas(y):
    return np.maximum(0.01 * np.abs(y), 1e-4)


def jacobians(label, h=None):
    """Noise-standardised Jacobians (gas, bands) of one experiment, central differences."""
    h = H if h is None else h
    T, W = EXPERIMENTS[label]
    x0 = x_true()
    y0, _ = forward(x0, T, W)
    s = sigma_gas(y0)
    jg, jb = [], []
    for j in range(2):
        e = np.zeros(2); e[j] = h
        gp, bp = forward(x0 + e, T, W)
        gm, bm = forward(x0 - e, T, W)
        jg.append((gp - gm) / (2 * h)); jb.append((bp - bm) / (2 * h))
    return np.column_stack(jg) / s[:, None], np.column_stack(jb) / SIG_BAND


def fims(h=None):
    gas, cov = {}, {}
    for lab in EXPERIMENTS:
        Jg, Jb = jacobians(lab, h)
        gas[lab], cov[lab] = Jg.T @ Jg, Jb.T @ Jb
    return gas, cov


def main():
    gas, cov = fims()
    F_sum = sum(gas.values())
    F_cov = F_sum + sum(cov.values())
    ev, V = np.linalg.eigh(F_sum)
    evc, Vc = np.linalg.eigh(F_cov)
    inv = np.linalg.inv(F_sum)
    steps = {}
    for h in STEPS:
        g = gas if h == H else fims(h)[0]
        steps[f"{h:.0e}"] = np.linalg.eigvalsh(sum(g.values())).tolist()
    out = {"protocol": __doc__, "H": H,
           "designs": {k: {"FIM": v.tolist(), "eig": np.linalg.eigvalsh(v).tolist(),
                           "readings": 3 * len(EXPERIMENTS[k][1])} for k, v in gas.items()},
           "coverage": {k: {"FIM": v.tolist(), "eig": np.linalg.eigvalsh(v).tolist()} for k, v in cov.items()},
           "FIM_sum": F_sum.tolist(), "eig_sum": ev.tolist(), "eigvec_sum": V.tolist(),
           "cond_sum": float(ev[-1] / ev[0]), "sd_from_inverse": np.sqrt(np.diag(inv)).tolist(),
           "FIM_with_coverage": F_cov.tolist(), "eig_with_coverage": evc.tolist(),
           "eigvec_with_coverage": Vc.tolist(), "step_check": steps}
    json.dump(out, open(ROOT / "results" / "fim_coox_v3.json", "w"), indent=1)
    for k, v in gas.items():
        print(k, "gas", np.linalg.eigvalsh(v), "bands", np.linalg.eigvalsh(cov[k]))
    print("sum eig", ev, "cond", ev[-1] / ev[0], "sd", np.sqrt(np.diag(inv)), "|V|", np.abs(V))
    print("with coverage", evc, "steps", steps)


if __name__ == "__main__":
    main()
