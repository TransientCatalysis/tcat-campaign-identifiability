"""Sec. res_netrates "Catalyst loading near the ignition front" (550 K, 50:50 feed).

Conventional design: nine loadings 1..100 g; front-focused: ten loadings 0.25..4 g (E4 grid).
Fixed variances sigma = max(0.01|y_true|, 1e-4) on all three gases (the campaign GC law at truth),
and, under "common_sigma_0.005", a common gas sigma of 0.005 (the noise model that reproduces the
archived 14.55 / 3.95-14.55 / 73.02 / 11.99).
Reports: ratio of R2 Fisher diagonals (others fixed); the ten nine-vs-nine ratios (omit one front
loading); and the R3-projected (Schur complement) R2 information ratio, full and nine-point subsets.
Sensitivities by central differences (h = 1e-5 eV) at the generating parameters (Eyring prefactors).
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import coox as C  # noqa: E402

T, H = 550.0, 1e-5
W_CONV = [1., 2., 5., 10., 20., 30., 50., 70., 100.]
W_FRONT = [0.25, 0.5, 0.75, 1., 1.5, 2., 2.5, 3., 3.5, 4.]
lA = np.full(3, C.eyring(T))


def sens(W, common=None):
    y0 = C.pfr(lA, C.EA_TRUE, T, W)
    sig = np.maximum(0.01 * np.abs(y0), 1e-4) if common is None else common
    S = []
    for j in (1, 2):
        e = np.zeros(3); e[j] = H
        S.append(((C.pfr(lA, C.EA_TRUE + e, T, W) - C.pfr(lA, C.EA_TRUE - e, T, W)) / (2 * H) / sig))
    return np.stack(S, -1)          # (n_W, 3 gases, 2 params) standardized


def info(S):
    J = S.reshape(-1, 2)
    F = J.T @ J
    return F[0, 0], F[0, 0] - F[0, 1] ** 2 / F[1, 1]


Sc, Sf = sens(W_CONV), sens(W_FRONT)
d_c, p_c = info(Sc)
d_f, p_f = info(Sf)
sub = [info(np.delete(Sf, i, axis=0)) for i in range(len(W_FRONT))]
res = {"diag_ratio_full": d_f / d_c, "diag_ratio_9v9": [s[0] / d_c for s in sub],
       "proj_ratio_full": p_f / p_c, "proj_ratio_9v9": [s[1] / p_c for s in sub]}
res.update({"diag_9v9_range": [min(res["diag_ratio_9v9"]), max(res["diag_ratio_9v9"])],
            "proj_9v9_min": min(res["proj_ratio_9v9"])})
Sc5, Sf5 = sens(W_CONV, 0.005), sens(W_FRONT, 0.005)
d5, p5 = info(Sc5); f5, q5 = info(Sf5)
sub5 = [info(np.delete(Sf5, i, axis=0)) for i in range(len(W_FRONT))]
res["common_sigma_0.005"] = {"diag_ratio_full": f5 / d5, "diag_9v9_range": [min(s[0] for s in sub5) / d5, max(s[0] for s in sub5) / d5],
                              "proj_ratio_full": q5 / p5, "proj_9v9_min": min(s[1] for s in sub5) / p5}
json.dump(res, open(ROOT / "results" / "front_loading_v3.json", "w"), indent=1)
print({k: v for k, v in res.items() if not isinstance(v, list) or len(v) == 2}, "proj subsets", np.round(res["proj_ratio_9v9"], 2))
