"""CO-oxidation Ea3 profile likelihood (Fig. profile_v2 a; Sec. res_coverages crossings).

Protocol kept from the archived pl_v2.py (Part 1):
  data       E2 (450 K PFR GC, W 1..100 g), E4 (550 K PFR GC, W 0.25..4 g),
             E9 (Harrick ladder, y_CO = linspace(0.01, 0.5, 12) at 450 and 500 K,
             two bands: 1.0 theta_CO* and 0.8 theta_O*), noise from one
             np.random.default_rng(42) stream in the order E2, E4, E9_450, E9_500;
             GC sigma max(0.01|y|, 1e-4), bands 0.01; clipped at zero.
  model      prefactors pinned at ln(kB T/h) of each experiment; Ea1 = 0; Ea3 on a
             15-point grid in [0.55, 0.95] eV; Ea2 profiled out.
  levels     L3 = E2 + E4; L4 = L3 + E9.
Changed (numerical method): clean signals from the TCAT forward; Ea2 profiled by bounded
Brent minimisation to 1e-7 eV instead of a staged grid search to 1e-5 eV. Both the squared
residual objective (as archived) and a censored (Tobit) likelihood for the zero-clipped
readings are reported, with 95% crossings at Delta = 3.84 on each.
"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

W_E2 = [1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0, 70.0, 100.0]
W_E4 = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
YCO = np.linspace(0.01, 0.5, 12).tolist()
BANDS = np.array([1.0, 0.8])
GRID = np.linspace(0.55, 0.95, 15)
THR = 3.84


def predict(Ea2, Ea3, C):
    Ea = np.array([0.0, Ea2, Ea3])
    out = {}
    for lab, T, W in (("E2", 450., W_E2), ("E4", 550., W_E4)):
        out[lab] = C.pfr(np.full(3, C.eyring(T)), Ea, T, W)
    for T in (450., 500.):
        th, _ = C.harrick(np.full(3, C.eyring(T)), Ea, T, YCO)
        out[f"E9_{T:.0f}"] = th[:, 1:] * BANDS
    return out


def make_data():
    from tcat_ident import coox as C
    truth = predict(C.EA_TRUE[1], C.EA_TRUE[2], C)
    rng = np.random.default_rng(42)
    data = {}
    for lab in ("E2", "E4", "E9_450", "E9_500"):
        y = truth[lab]
        sig = np.maximum(0.01 * np.abs(y), 1e-4) if lab in ("E2", "E4") else np.full(y.shape, 0.01)
        raw = y + sig * rng.standard_normal(y.shape)
        data[lab] = {"y_true": y.tolist(), "sigma": sig.tolist(), "y_meas": np.maximum(raw, 0).tolist(),
                     "clipped": (raw < 0).tolist()}
    return data


def objectives(pred, data, labels):
    from scipy.stats import norm
    sq, cens = 0.0, 0.0
    for lab in labels:
        p, d = pred[lab], data[lab]
        y, s, c = np.array(d["y_meas"]), np.array(d["sigma"]), np.array(d["clipped"])
        r = (p - y) / s
        sq += float(np.sum(r ** 2))
        cens += float(np.sum(r[~c] ** 2)) - 2.0 * float(np.sum(norm.logcdf(-p[c] / s[c])))
    return sq, cens


LEVELS = {"L3": ("E2", "E4"), "L4": ("E2", "E4", "E9_450", "E9_500")}


def profile_point(job):
    level, kind, ea3 = job
    from scipy.optimize import minimize_scalar
    from tcat_ident import coox as C
    data = json.load(open(ROOT / "results" / "coox_profile_data_v3.json"))
    idx = 0 if kind == "squared" else 1

    def f(ea2):
        try:
            return objectives(predict(ea2, ea3, C), data, LEVELS[level])[idx]
        except C.ForwardFailure:
            return 1e12

    # bracket the sharp Ea2 basin on a coarse grid first, then Brent to 1e-7 eV
    cand = np.arange(0.85, 1.12, 0.01)
    vals = [f(c) for c in cand]
    i = int(np.argmin(vals))
    lo, hi = cand[max(i - 1, 0)], cand[min(i + 1, len(cand) - 1)]
    r = minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-7})
    rec = {"level": level, "kind": kind, "Ea3": float(ea3), "Ea2_hat": float(r.x), "obj": float(r.fun)}
    print(json.dumps(rec), flush=True)
    return rec


def crossings(grid, obj):
    d = np.asarray(obj) - np.min(obj)
    i0 = int(np.argmin(d))
    lo = hi = None
    for k in range(i0, 0, -1):
        if d[k - 1] > THR >= d[k]:
            lo = grid[k] + (THR - d[k]) / (d[k - 1] - d[k]) * (grid[k - 1] - grid[k])
            break
    for k in range(i0, len(grid) - 1):
        if d[k + 1] > THR >= d[k]:
            hi = grid[k] + (THR - d[k]) / (d[k + 1] - d[k]) * (grid[k + 1] - grid[k])
            break
    return {"argmin": float(grid[i0]), "lo": lo, "hi": hi}


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    from tcat_ident import coox as C  # noqa: F401
    data = make_data()
    json.dump(data, open(ROOT / "results" / "coox_profile_data_v3.json", "w"), indent=1)
    n_clip = {k: int(np.sum(v["clipped"])) for k, v in data.items()}
    print("clipped readings:", n_clip, flush=True)
    jobs = [(lv, kind, g) for lv in LEVELS for kind in ("squared", "censored") for g in GRID]
    with get_context("spawn").Pool(procs) as pool:
        recs = pool.map(profile_point, jobs, chunksize=1)
    out = {"protocol": __doc__, "grid_Ea3": GRID.tolist(), "clipped": n_clip, "profiles": {}}
    for lv in LEVELS:
        for kind in ("squared", "censored"):
            rows = sorted([r for r in recs if r["level"] == lv and r["kind"] == kind], key=lambda r: r["Ea3"])
            obj = [r["obj"] for r in rows]
            out["profiles"][f"{lv}_{kind}"] = {"obj": obj, "Ea2_hat": [r["Ea2_hat"] for r in rows],
                                              "ci95": crossings(GRID, obj)}
            print(lv, kind, out["profiles"][f"{lv}_{kind}"]["ci95"], flush=True)
    json.dump(out, open(ROOT / "results" / "coox_profile_v3.json", "w"), indent=1)


if __name__ == "__main__":
    main()
