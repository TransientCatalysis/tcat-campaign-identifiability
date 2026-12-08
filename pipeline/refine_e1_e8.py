"""Refine the E1 / E1+E8 Ea3 profile minima on a 0.01 eV grid (warm-started from results/fit_e1_e8_v3.json),
then locate each minimum by a quadratic through the three lowest points. Writes results/fit_e1_e8_refined_v3.json."""
import json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "src"))
import fit_e1_e8 as F  # noqa: E402


def chain(arg):
    mode, centre, grid = arg
    ctx = F._ctx(); C = ctx[0]
    coarse = json.load(open(ROOT / "results" / "fit_e1_e8_v3.json"))
    prof = next(o for o in coarse["results"] if o["mode"] == mode)["profile"]
    x = np.array(min(prof, key=lambda r: abs(r["Ea3"] - centre))["x"])
    nx = len(x); free = [i for i in range(nx) if i != 5]
    rows = []
    for ea3 in grid:
        x = x.copy(); x[5] = ea3
        x, v, st = F._solve(x, free, mode, ctx)
        rows.append({"Ea3": float(ea3), "pen_nll": v, "x": x.tolist(), "status": st,
                     "ln_k3_fwd": float(x[2] - ea3 / (C.KB_EV * 500.0))})
        print(json.dumps({"mode": mode, "centre": centre, "Ea3": float(ea3), "pen_nll": v}), flush=True)
    v = np.array([r["pen_nll"] for r in rows]); g = np.array(grid)
    i = int(np.clip(np.argmin(v), 1, len(v) - 2))
    a, b, c = np.polyfit(g[i - 1:i + 2], v[i - 1:i + 2], 2)
    e_min = -b / (2 * a); v_min = c - b * b / (4 * a)
    lnk = np.interp(e_min, g, [r["ln_k3_fwd"] for r in rows])
    return {"mode": mode, "centre": centre, "rows": rows, "Ea3_min": float(e_min), "pen_nll_min": float(v_min),
            "ln_k3_at_min": float(lnk), "curvature_per_eV2": float(2 * a)}


def main():
    jobs = [("E1", 0.80, np.round(np.arange(0.74, 0.8601, 0.01), 3)),
            ("known_gain", 0.85, np.round(np.arange(0.76, 0.9401, 0.01), 3)),
            ("known_gain", 1.10, np.round(np.arange(1.05, 1.1501, 0.01), 3)),
            ("free_gain", 0.80, np.round(np.arange(0.74, 0.8601, 0.01), 3))]
    with get_context("spawn").Pool(4) as pool:
        out = pool.map(chain, jobs, chunksize=1)
    json.dump({"doc": __doc__, "results": out}, open(ROOT / "results" / "fit_e1_e8_refined_v3.json", "w"), indent=1)
    for o in out:
        print(o["mode"], o["centre"], "Ea3_min %.4f  pen_nll %.4f  ln k3 %.3f" % (o["Ea3_min"], o["pen_nll_min"], o["ln_k3_at_min"]))


if __name__ == "__main__":
    main()
