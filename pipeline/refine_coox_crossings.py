"""Refine the CO-oxidation Ea3 profile minimum and 95% crossings (Sec. res_ir upper limit).

Reads results/coox_profile_v3.json (pipeline/profile_coox.py, 15-point grid, unchanged) and,
for the L4 profiles that cross, recomputes the profile with the same protocol (prefactors at
kB T/h, Ea2 refitted by profile_coox.profile_point) on a 0.001 eV grid around the grid minimum
and across the grid interval that brackets each crossing. The crossing is then interpolated
between points 0.001 eV apart instead of 0.029 eV, which matters because the profile curves
upward there. Writes results/coox_profile_refined_v3.json.
The crossing is interpolated only from points inside the bracketing grid interval, which must rise
monotonically. Points near the minimum whose R2 refit failed (misfit far above both neighbours;
such a refit can only overestimate the profile) are listed under `failed_refits` and do not set
the minimum.
Cost: about 170 profile points; ~80 min on 8 cores (CPU time ~5 min per point).
Usage: python pipeline/refine_coox_crossings.py [procs]
       python pipeline/refine_coox_crossings.py --summarize   (recompute crossings from stored points)
"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import profile_coox as PC  # noqa: E402

STEP = 1e-3


def interval_points(a, b):
    n = int(round((b - a) / STEP))
    return [round(a + k * STEP, 6) for k in range(n + 1)]


def summarize(co, raw):
    grid = np.asarray(co["grid_Ea3"])
    out = {"protocol": __doc__, "step_eV": STEP, "source": "results/coox_profile_v3.json", "profiles": {}}
    for name, pts in raw.items():
        x = np.asarray(pts["Ea3"]); y = np.asarray(pts["obj"])
        coarse = np.asarray(co["profiles"][name]["obj"])
        i0 = int(np.argmin(coarse)); dc = coarse - coarse[i0]
        k = next(j for j in range(i0, len(grid) - 1) if dc[j + 1] > PC.THR >= dc[j])
        near = x < grid[k] - STEP / 2
        failed = near & (y > coarse.min() + 10 * PC.THR)
        ymin = float(min(y[~failed].min(), coarse.min()))
        sel = (x >= grid[k] - STEP / 2) & (x <= grid[k + 1] + STEP / 2)
        xs, ds = x[sel], y[sel] - ymin
        assert np.all(np.diff(ds) > 0), f"{name}: bracket points not monotone"
        j = int(np.argmax(ds > PC.THR))
        assert j > 0
        hi = float(xs[j - 1] + (PC.THR - ds[j - 1]) / (ds[j] - ds[j - 1]) * (xs[j] - xs[j - 1]))
        out["profiles"][name] = {"Ea3": x.tolist(), "obj": y.tolist(), "min_obj": ymin,
                                 "argmin": float(x[~failed][np.argmin(y[~failed])]) if y[~failed].min() < coarse.min() else float(grid[i0]),
                                 "coarse_hi": co["profiles"][name]["ci95"]["hi"], "hi": hi,
                                 "failed_refits": x[failed].tolist()}
        print(name, {"coarse_hi": out["profiles"][name]["coarse_hi"], "refined_hi": hi,
                     "failed_refits": out["profiles"][name]["failed_refits"]}, flush=True)
    return out


def main():
    co = json.loads((ROOT / "results" / "coox_profile_v3.json").read_text())
    target = ROOT / "results" / "coox_profile_refined_v3.json"
    if "--summarize" in sys.argv:
        prev = json.loads(target.read_text())
        raw = {n: {"Ea3": p["Ea3"], "obj": p["obj"]} for n, p in prev["profiles"].items()}
    else:
        procs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        grid = np.asarray(co["grid_Ea3"])
        plan = {}
        for name in ("L4_squared", "L4_censored"):
            obj = np.asarray(co["profiles"][name]["obj"])
            i0 = int(np.argmin(obj)); d = obj - obj[i0]
            k = next(j for j in range(i0, len(grid) - 1) if d[j + 1] > PC.THR >= d[j])
            pts = interval_points(grid[max(i0 - 1, 0)], grid[min(i0 + 1, len(grid) - 1)])
            pts += interval_points(grid[k], grid[k + 1])
            plan[name] = sorted(set(pts))
        jobs = [(n.split("_")[0], n.split("_")[1], g) for n, pts in plan.items() for g in pts]
        with get_context("spawn").Pool(procs) as pool:
            recs = pool.map(PC.profile_point, jobs, chunksize=1)
        raw = {}
        for name in plan:
            lv, kind = name.split("_")
            rows = sorted((r for r in recs if r["level"] == lv and r["kind"] == kind), key=lambda r: r["Ea3"])
            raw[name] = {"Ea3": [r["Ea3"] for r in rows], "obj": [r["obj"] for r in rows]}
    target.write_text(json.dumps(summarize(co, raw), indent=1))


if __name__ == "__main__":
    main()
