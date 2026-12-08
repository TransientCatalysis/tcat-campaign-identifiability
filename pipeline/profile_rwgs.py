"""RWGS Ea_R5 profile likelihood (Fig. profile_v2 b; Sec. res_netrates interval statements).

Protocol kept from the archived pl_v2.py Part 2 + pl_v2_refine.py:
  data      rwgs_data_reconciled_preview.json (same truth grid as Fig. rwgs_reconciled, its own noise
            draw); the standardized draws are recovered and reapplied to the regenerated truth.
  profile   Ea_R5 fixed on a grid; nuisance = ln A of all 7 steps + Ea of the other 6 (13 parameters),
            started from the generating values at every grid point.
  objective chi2 over 5 temperatures; with the Eyring penalty sum(((ln A - ln(kB 750/h))/2.0)^2)
            and without.
Changed: converged nuisance (bounded TRF, FD Jacobian) at every grid point instead of a fixed Adam
budget, by continuation outward from 0.95 eV with k5(750 K)-preserving ln A5 starts; a grid dense enough (0.005 eV near the minimum) to resolve the 3.84 crossings directly, so
no three-point quadratic interpolation is needed. Bounds: ln A within +-10 of Eyring(750 K),
Ea in [-0.5, 2.5] eV.
"""
import json, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
KB, H_EV = 8.617333262e-5, 4.135667696e-15
EY750 = float(np.log(KB * 750.0 / H_EV))
GRID = np.r_[[0.3, 0.6, 0.8, 0.88, 0.91], np.round(np.arange(0.925, 0.98001, 0.005), 4), [1.0, 1.05, 1.15, 1.3, 1.6]]
THR = 3.84


def make_data():
    from tcat_ident import rwgs as R
    mk = R.mechanism()
    p = json.load(open(ROOT / "frozen" / "rwgs_data_reconciled_preview.json"))
    out = {}
    for Tk in p:
        xt, ym, sg = (np.array(p[Tk][k]) for k in ("x_true", "y_meas", "sigma"))
        z = (ym - xt) / sg
        y = R.pfr(mk["logA"], mk["Ea"], float(Tk), p[Tk]["W"])
        s = np.maximum(0.01 * np.abs(y), 1e-4)
        out[Tk] = {"W": p[Tk]["W"], "y_true": y.tolist(), "sigma": s.tolist(), "y_meas": (y + s * z).tolist()}
    return out


def chain(arg):
    """Walk one direction of the grid from the centre; each point starts from its neighbour's optimum with
    ln A5 shifted so k5(750 K) is unchanged (the data pin k5; shifting Ea5 alone moves it by ~e per 0.06 eV)."""
    grid_dir, use_prior = arg[:2]
    x0 = arg[2] if len(arg) > 2 else None        # warm start (polish mode)
    max_nfev = arg[3] if len(arg) > 3 else 60
    from scipy.optimize import least_squares
    from tcat_ident import rwgs as R
    mk = R.mechanism()
    data = json.load(open(ROOT / "results" / "rwgs_profile_data_v3.json"))
    free_ea = [0, 1, 2, 3, 5, 6]
    n = sum(np.array(d["y_meas"]).size for d in data.values())
    lo = np.r_[np.full(7, EY750 - 10), np.full(6, -0.5)]
    hi = np.r_[np.full(7, EY750 + 10), np.full(6, 2.5)]
    x = np.r_[mk["logA"], mk["Ea"][free_ea]] if x0 is None else np.array(x0, float)
    ea_prev = mk["Ea"][4] if x0 is None else grid_dir[0]
    recs = []
    for ea5 in grid_dir:
        x = x.copy(); x[4] += (ea5 - ea_prev) / (KB * 750.0); ea_prev = ea5
        x = np.clip(x, lo + 1e-9, hi - 1e-9)

        def res(z):
            lA = z[:7]; Ea = np.empty(7); Ea[free_ea] = z[7:]; Ea[4] = ea5
            parts = []
            for Tk, d in data.items():
                try:
                    y = R.pfr(lA, Ea, float(Tk), d["W"])
                except R.ForwardFailure:
                    return np.full(n + (7 if use_prior else 0), 1e4)
                parts.append(((y - np.array(d["y_meas"])) / np.array(d["sigma"])).ravel())
            if use_prior:
                parts.append((lA - EY750) / 2.0)
            return np.concatenate(parts)

        t0 = time.time()
        if np.all(res(x) >= 1e4 - 1e-9):   # neighbour's optimum is not a valid start here: restart from truth
            x = np.clip(np.r_[mk["logA"], mk["Ea"][free_ea]], lo + 1e-9, hi - 1e-9)
            x[4] += (ea5 - mk["Ea"][4]) / (KB * 750.0)
        r = least_squares(res, x, bounds=(lo, hi), method="trf", diff_step=1e-5, x_scale=1.0,
                          ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=max_nfev)   # objective to ~1e-6 of ~300
        x = r.x
        rr = r.fun
        rec = {"Ea_R5": float(ea5), "prior": use_prior, "obj": float(np.sum(rr ** 2)),
               "chi2": float(np.sum(rr[:n] ** 2)), "x": x.tolist(), "status": int(r.status), "nfev": int(r.nfev),
               "optimality": float(r.optimality), "wall_s": time.time() - t0}
        print(json.dumps({k: rec[k] for k in ("Ea_R5", "prior", "obj", "status", "nfev", "wall_s")}), flush=True)
        recs.append(rec)
    return recs


def crossings(g, o):
    g, d = np.asarray(g), np.asarray(o) - np.min(o)
    i0 = int(np.argmin(d)); lo = hi = None
    for k in range(i0, 0, -1):
        if d[k - 1] > THR >= d[k]:
            lo = g[k] + (THR - d[k]) / (d[k - 1] - d[k]) * (g[k - 1] - g[k]); break
    for k in range(i0, len(g) - 1):
        if d[k + 1] > THR >= d[k]:
            hi = g[k] + (THR - d[k]) / (d[k + 1] - d[k]) * (g[k + 1] - g[k]); break
    return {"argmin": float(g[i0]), "lo": lo, "hi": hi}


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    if len(sys.argv) > 2 and sys.argv[2] == "resume":   # finish the grid around points already done
        done = json.load(open(ROOT / "results" / "rwgs_profile_done_partial.json"))
        have = {(round(r["Ea_R5"], 4), r["prior"]) for r in done}
        up = [g for g in GRID if g >= 0.95]; down = [g for g in GRID[::-1] if g < 0.95]
        chains = [([g for g in c if (round(g, 4), pr) not in have], pr) for c in (up, down) for pr in (True, False)]
        with get_context("spawn").Pool(procs) as pool:
            recs = sum(pool.map(chain, [c for c in chains if c[0]], chunksize=1), [])
        recs = done + recs
        out = {"protocol": __doc__, "grid": GRID.tolist(), "runs": recs, "ci95": {}}
        for pr, key in ((True, "with_prior"), (False, "no_prior")):
            rows = sorted([r for r in recs if r["prior"] == pr], key=lambda r: r["Ea_R5"])
            out["ci95"][key] = crossings([r["Ea_R5"] for r in rows], [r["obj"] for r in rows])
        json.dump(out, open(ROOT / "results" / "rwgs_profile_v3.json", "w"), indent=1)
        print(json.dumps(out["ci95"], indent=1))
        return
    if len(sys.argv) > 2 and sys.argv[2] == "polish":   # re-run budget-limited points (status 0), warm-started
        out = json.load(open(ROOT / "results" / "rwgs_profile_v3.json"))
        lo_e, hi_e = (float(v) for v in sys.argv[3:5]) if len(sys.argv) > 4 else (0.87, 0.945)
        todo = [r for r in out["runs"] if r.get("status") == 0 and "x" in r and lo_e <= r["Ea_R5"] <= hi_e]
        print("polishing", [(r["Ea_R5"], r["prior"]) for r in todo], flush=True)
        with get_context("spawn").Pool(procs) as pool:
            new = sum(pool.map(chain, [([r["Ea_R5"]], r["prior"], r["x"], 400) for r in todo], chunksize=1), [])
        keep = {}
        for r in out["runs"] + new:          # best objective per (grid point, prior)
            k = (round(r["Ea_R5"], 4), r["prior"])
            if r["obj"] < 1e9 and (k not in keep or r["obj"] < keep[k]["obj"]):
                keep[k] = r
        out["runs_superseded"] = [r for r in out["runs"] if keep.get((round(r["Ea_R5"], 4), r["prior"])) is not r]
        out["runs"] = sorted(keep.values(), key=lambda r: (r["prior"], r["Ea_R5"]))
        for pr, key in ((True, "with_prior"), (False, "no_prior")):
            rows = [r for r in out["runs"] if r["prior"] == pr]
            out["ci95"][key] = crossings([r["Ea_R5"] for r in rows], [r["obj"] for r in rows])
        json.dump(out, open(ROOT / "results" / "rwgs_profile_v3.json", "w"), indent=1)
        print(json.dumps(out["ci95"], indent=1))
        return
    if len(sys.argv) > 2 and sys.argv[2] == "noprior-up":   # supplementary chain, appended to the jsonl
        recs = chain(([g for g in GRID if g >= 0.95], False))
        with open(ROOT / "results" / "rwgs_profile_noprior_up.json", "w") as fh:
            json.dump(recs, fh, indent=1)
        return
    data = make_data()
    json.dump(data, open(ROOT / "results" / "rwgs_profile_data_v3.json", "w"), indent=1)
    centre = 0.95
    up = [g for g in GRID if g >= centre]
    down = [g for g in GRID[::-1] if g < centre]
    with get_context("spawn").Pool(procs) as pool:
        recs = sum(pool.map(chain, [(up, pr) for pr in (True, False)] + [(down, pr) for pr in (True, False)],
                            chunksize=1), [])
    out = {"protocol": __doc__, "grid": GRID.tolist(), "runs": recs, "ci95": {}}
    for pr, key in ((True, "with_prior"), (False, "no_prior")):
        rows = sorted([r for r in recs if r["prior"] == pr], key=lambda r: r["Ea_R5"])
        out["ci95"][key] = crossings([r["Ea_R5"] for r in rows], [r["obj"] for r in rows])
    json.dump(out, open(ROOT / "results" / "rwgs_profile_v3.json", "w"), indent=1)
    print(json.dumps(out["ci95"], indent=1))


if __name__ == "__main__":
    main()
