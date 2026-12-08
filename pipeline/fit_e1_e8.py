"""Independent TCAT inverse fit of E1 + physical E8 (test of the two calibrated solutions in circx v0.1.0 examples/validation/e8_500k).

Data: regenerated E1 (results/coox_data_v3.json; seed-42 draws) and the physical E8 absorbances
(results/e8_switch_v3.json; archived standardized draws, clipped at zero, 46 clipped readings).
Parameters: ln A (3, T-independent) and Ea (3) with the seed-0 priors of refit_coox_v2.py
(ln A ~ N(ln(kB 500/h), 1); Ea1 ~ N(0, 1e-3); Ea2, Ea3 ~ N(0.99169, 0.5), N(0.80192, 0.5)).
Penalized NLL = 0.5 sum r_gas^2 + 0.5 sum r_E8,unclipped^2 - sum log Phi(-S_clipped/sigma)
               + 0.5 sum prior^2   (constants dropped)
written as a residual vector (the censored terms as sqrt(-2 log Phi)) so bounded TRF applies.

Method: profile over Ea3 (the CO2-formation barrier) on a grid, the other five parameters re-optimized
at each point (bounded TRF, FD Jacobian, warm-started along the grid from the low end and again from
the high end; the better of the two is kept), for E1 alone, E1 + E8 with known gain, and E1 + E8
with a free log gain. Each local minimum of a profile is then polished with all parameters free.
Writes results/fit_e1_e8_v3.json.
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))

EA_INIT0 = np.array([0.0, 0.9916928689875313, 0.8019209235031648])
GRID = np.round(np.arange(0.50, 1.3001, 0.05), 3)
FAIL = 1e3


def residuals(x, mode, C, E, d1, d8):
    from scipy.stats import norm
    lA, Ea = x[:3], x[3:6]
    y1 = C.pfr(lA, Ea, 500.0, d1["W"])
    parts = [((y1 - np.array(d1["y_meas"])) / np.array(d1["sigma"])).ravel()]
    if mode != "E1":
        g = np.exp(x[6]) if mode == "free_gain" else 1.0
        S = g * E.switch(lA, Ea)["S"]
        m = np.array(d8["y_meas_physical"])
        clip = m <= 0
        parts.append(((S - m) / E.SIG)[~clip])
        parts.append(np.sqrt(-2.0 * norm.logcdf(-S[clip] / E.SIG)))
    mu = np.r_[np.full(3, C.eyring(500.0)), EA_INIT0]
    sd = np.r_[np.ones(3), 1e-3, 0.5, 0.5]
    parts.append((x[:6] - mu) / sd)
    return np.concatenate(parts)


def _ctx():
    from tcat_ident import coox as C
    import e8_switch as E
    return C, E, json.load(open(ROOT / "results" / "coox_data_v3.json"))["E1"], \
        json.load(open(ROOT / "results" / "e8_switch_v3.json"))


def _solve(x0, free_idx, mode, ctx):
    from scipy.optimize import least_squares
    C, E, d1, d8 = ctx
    n = len(residuals(x0, mode, *ctx))
    lo_all = np.r_[np.full(3, C.eyring(500.0) - 15), -0.05, 0.0, 0.0, -1.0]
    hi_all = np.r_[np.full(3, C.eyring(500.0) + 15), 0.05, 3.0, 3.0, 1.0]

    def f(z):
        x = x0.copy(); x[free_idx] = z
        try:
            return residuals(x, mode, *ctx)
        except Exception:
            return np.full(n, FAIL)
    z0 = np.clip(x0[free_idx], lo_all[free_idx] + 1e-9, hi_all[free_idx] - 1e-9)
    r = least_squares(f, z0, bounds=(lo_all[free_idx], hi_all[free_idx]), method="trf", diff_step=1e-6,
                      x_scale="jac", ftol=1e-13, xtol=1e-12, gtol=1e-12, max_nfev=300)
    x = x0.copy(); x[free_idx] = r.x
    return x, float(np.sum(r.fun ** 2) / 2.0), int(r.status)


def profile(mode):
    ctx = _ctx()
    C = ctx[0]
    nx = 7 if mode == "free_gain" else 6
    free = [i for i in range(nx) if i != 5]
    best = {}
    for order in (GRID, GRID[::-1]):
        x = np.r_[np.full(3, C.eyring(500.0)), EA_INIT0][:nx] if nx == 6 else np.r_[np.full(3, C.eyring(500.0)), EA_INIT0, 0.0]
        for ea3 in order:
            x = x.copy(); x[5] = ea3
            t0 = time.time()
            x, v, st = _solve(x, free, mode, ctx)
            if ea3 not in best or v < best[ea3]["pen_nll"]:
                best[float(ea3)] = {"Ea3": float(ea3), "pen_nll": v, "x": x.tolist(), "status": st}
            print(json.dumps({"mode": mode, "Ea3": float(ea3), "pen_nll": v, "Ea2": float(x[4]), "wall_s": round(time.time() - t0)}), flush=True)
    rows = [best[float(g)] for g in GRID]
    # polish every interior local minimum with all parameters free
    v = np.array([r["pen_nll"] for r in rows])
    mins = []
    for i in range(len(rows)):
        if (i == 0 or v[i] <= v[i - 1]) and (i == len(rows) - 1 or v[i] <= v[i + 1]):
            x, val, st = _solve(np.array(rows[i]["x"]), list(range(nx)), mode, ctx)
            k3 = np.exp(x[2] - x[5] / (C.KB_EV * 500.0))
            mins.append({"grid_start": rows[i]["Ea3"], "Ea": x[3:6].tolist(), "lnA": x[:3].tolist(),
                         "log_gain": float(x[6]) if nx == 7 else 0.0, "ln_k3_fwd": float(np.log(k3)),
                         "pen_nll": val, "status": st})
    return {"mode": mode, "profile": rows, "minima": mins}


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    with get_context("spawn").Pool(procs) as pool:
        out = pool.map(profile, ["E1", "known_gain", "free_gain"], chunksize=1)
    json.dump({"protocol": __doc__, "grid": GRID.tolist(), "results": out},
              open(ROOT / "results" / "fit_e1_e8_v3.json", "w"), indent=1)
    for o in out:
        print(o["mode"], [(round(m["Ea"][2], 4), round(m["pen_nll"], 4), round(m["ln_k3_fwd"], 3)) for m in o["minima"]])


if __name__ == "__main__":
    main()
