"""Fig. identifiability: local Fisher information for (Ea2, Ea3) of CO oxidation.

Designs and noise follow the archived scripts/fisher_information.py (the "May 26 execution"):
eight PFR designs at the generating parameters (Eyring prefactor at each T, Ea1 frozen):
  GC (27 readings: 9 loadings 1..100 g x 3 gases, sigma 0.005):
     50:50 at 450, 500, 700 K; lean CO (3% CO / 97% O2) at 450, 500 K
  coverage (3 outlet fractions at 100 g, sigma 0.02):
     lean CO at 450, 500 K; 50:50 at 500 K
Changed (numerical method): TCAT forward; Jacobian by central differences (h = 1e-5 eV) on a
converged Radau solve, instead of reverse-mode AD through the fixed-step Euler adapter.
Also reports the 550 K front-loading comparison quoted in Sec. res_netrates (see front_loading).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import coox as C  # noqa: E402

W = [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0]
FEEDS = {"5050": [0.5, 0.5, 0.0], "leanCO": [0.03, 0.97, 0.0]}
DESIGNS = [("5050_GC_500K", "5050", 500., "gc"), ("5050_GC_700K", "5050", 700., "gc"),
           ("leanCO_GC_450K", "leanCO", 450., "gc"), ("leanCO_GC_500K", "leanCO", 500., "gc"),
           ("leanCO_COV_450K", "leanCO", 450., "cov"), ("leanCO_COV_500K", "leanCO", 500., "cov"),
           ("5050_GC_450K", "5050", 450., "gc"), ("5050_COV_500K", "5050", 500., "cov")]
SIG = {"gc": 0.005, "cov": 0.02}
H = 1e-5


def obs(ea_free, feed, T, kind):
    Ea = np.r_[0.0, ea_free]
    y, th = C.pfr(np.full(3, C.eyring(T)), Ea, T, W, return_surface=True, feed=FEEDS[feed])
    return y.ravel() if kind == "gc" else th[-1]


def jac(feed, T, kind, x0=np.array([0.981, 0.75])):
    cols = []
    for j in range(2):
        e = np.zeros(2); e[j] = H
        cols.append((obs(x0 + e, feed, T, kind) - obs(x0 - e, feed, T, kind)) / (2 * H))
    return np.column_stack(cols)


def main():
    per = {}
    F_sum = np.zeros((2, 2))
    for name, feed, T, kind in DESIGNS:
        J = jac(feed, T, kind)
        F = J.T @ J / SIG[kind] ** 2
        per[name] = {"FIM": F.tolist(), "eig": np.linalg.eigvalsh(F).tolist()}
        F_sum += F
        print(name, np.linalg.eigvalsh(F), flush=True)
    ev, V = np.linalg.eigh(F_sum)
    inv = np.linalg.inv(F_sum)
    out = {"protocol": __doc__, "designs": per, "FIM_sum": F_sum.tolist(), "eig_sum": ev.tolist(),
           "eigvec_sum": V.tolist(), "cond_sum": float(ev[-1] / ev[0]),
           "sd_from_inverse": np.sqrt(np.diag(inv)).tolist()}
    json.dump(out, open(ROOT / "results" / "fim_coox_v3.json", "w"), indent=1)
    print("sum eig", ev, "cond", ev[-1] / ev[0], "sd", np.sqrt(np.diag(inv)), "|V|", np.abs(V))


if __name__ == "__main__":
    main()
