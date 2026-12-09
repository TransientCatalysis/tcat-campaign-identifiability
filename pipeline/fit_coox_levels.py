"""CO-oxidation progressive levels (Table 6 / Fig. 4a) on the regenerated data.

Protocol kept from the archived refit_coox_v2.py:
  parameters  ln A (3, Arrhenius mode, T-independent) and Ea (3); dE fixed
  priors      ln A ~ N(ln(kB 500/h), 1.0); Ea1 ~ N(0, 1e-3); Ea2, Ea3 ~ N(Ea_init, 0.5)
  starts      5 seeds, Ea_init = truth + U(-0.25, 0.25) on Ea2/Ea3 from default_rng(1000 + seed)
  residuals   sigma-normalised (GC per point; E9 band 0.01)
Changed (numerical method): the archived run used a fixed Adam budget (40 x 50, lr 1e-3);
here each start is driven to a converged MAP by scipy least_squares (trust-region reflective,
finite-difference Jacobian), with the convergence status recorded.

Levels: L1 = E1; L3 = E2 + E4; L4 = L3 + E9 (450, 500 K). L2 (E1 + E8) is held: see E8 note.
Usage: python fit_coox_levels.py [--levels L1,L3,L4] [--seeds 5] [--procs 8] [--out PATH] [--fresh]
Cost: about 60-70 min on 4 cores for all 15 fits (3 levels x 5 starts).
Resume: fits already in the checkpoint (PATH with suffix .jsonl, committed for the default
PATH) are reused, not rerun. To rerun from scratch, pass a new --out path or --fresh.
Success: a fit counts ("ok") only if scipy reports a positive status AND it left its start
(more than MIN_NFEV evaluations) AND it fits the data (chi2/N below MAX_CHI2_PER_N). The stop
criterion is recorded in "stop" (gtol = gradient test met; ftol/xtol = stopped on step or
objective change, which on a flat direction need not be a minimum).
"""
import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MIN_NFEV = 20          # a start that stops within this many evaluations never left its start
MAX_CHI2_PER_N = 10.0  # the noise level gives chi2/N ~ 1; anything above 10 is not a fit
STOPS = {1: "gtol", 2: "ftol", 3: "xtol", 4: "ftol+xtol"}

LEVELS = {"L1": ["E1"], "L3": ["E2", "E4"], "L4": ["E2", "E4", "E9_450", "E9_500"]}


def _setup():
    from tcat_ident import coox as C
    data = json.load(open(ROOT / "results" / "coox_data_v3.json"))
    return C, data


def residuals(x, exps, prior_mu, prior_sd, C, data):
    logA, Ea = x[:3], x[3:]
    out = []
    for e in exps:
        if e.startswith("E9"):
            T = e.split("_")[1]
            d = data["E9"][T]
            th, _ = C.harrick(logA, Ea, float(T), d["y_CO"])
            out.append((th[:, 1] - np.array(d["A_meas"])) / d["sigma"])
        else:
            d = data[e]
            y = C.pfr(logA, Ea, d["T"], d["W"])
            out.append(((y - np.array(d["y_meas"])) / np.array(d["sigma"])).ravel())
    r_data = np.concatenate(out)
    return np.concatenate([r_data, (x - prior_mu) / prior_sd]), r_data.size


def fit_one(job):
    level, seed = job
    from scipy.optimize import least_squares
    C, data = _setup()
    rng = np.random.default_rng(1000 + seed)
    pert = rng.uniform(-0.25, 0.25, size=2)
    Ea_init = np.array([0.0, max(C.EA_TRUE[1] + pert[0], 0.0), max(C.EA_TRUE[2] + pert[1], 0.0)])
    lA0 = np.full(3, C.eyring(500.))
    mu = np.r_[lA0, Ea_init]
    sd = np.r_[np.ones(3), 1e-3, 0.5, 0.5]
    exps = LEVELS[level]
    t0 = time.time()
    n_data = residuals(mu, exps, mu, sd, C, data)[1]
    n_fail = [0]

    def fun(x):
        try:
            return residuals(x, exps, mu, sd, C, data)[0]
        except C.ForwardFailure:   # reject the trial point: a large residual makes the trust region shrink
            n_fail[0] += 1
            return np.full(n_data + 6, 1e4)
    lo = np.r_[lA0 - 15, -0.05, 0.0, 0.0]
    hi = np.r_[lA0 + 15, 0.05, 3.0, 3.0]
    try:
        r = least_squares(fun, mu.copy(), bounds=(lo, hi), method="trf", diff_step=1e-6,
                          x_scale=np.r_[np.ones(3), 0.01, 0.1, 0.1], xtol=1e-10, ftol=1e-12, gtol=1e-10, max_nfev=400)
        res, n = residuals(r.x, exps, mu, sd, C, data)
        chi2 = float(np.sum(res[:n] ** 2))
        rec = {"level": level, "seed": seed, "Ea_init": Ea_init.tolist(), "Ea_fit": r.x[3:].tolist(),
               "logA_fit": r.x[:3].tolist(), "abs_dEa": np.abs(r.x[3:] - C.EA_TRUE).tolist(),
               "chi2": chi2, "n_points": n, "chi2_per_N": chi2 / n, "objective": float(np.sum(res ** 2)),
               "status": int(r.status), "message": r.message, "nfev": int(r.nfev),
               "optimality": float(r.optimality), "forward_failures": n_fail[0], "wall_s": time.time() - t0,
               "stop": STOPS.get(int(r.status), "other"),
               "ok": bool(r.status > 0 and r.nfev > MIN_NFEV and chi2 / n < MAX_CHI2_PER_N)}
    except Exception as exc:  # recorded, never silently dropped
        rec = {"level": level, "seed": seed, "Ea_init": Ea_init.tolist(), "ok": False, "error": repr(exc),
               "wall_s": time.time() - t0}
    print(json.dumps({k: rec.get(k) for k in ("level", "seed", "Ea_fit", "chi2_per_N", "status", "wall_s")}), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="L1,L3,L4")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "coox_levels_v3.json"))
    ap.add_argument("--fresh", action="store_true", help="ignore and overwrite the checkpoint")
    a = ap.parse_args()
    jsonl = Path(a.out).with_suffix(".jsonl")
    done = [json.loads(l) for l in open(jsonl)] if jsonl.exists() and not a.fresh else []
    have = {(r["level"], r["seed"]) for r in done}
    jobs = [(lv, s) for lv in a.levels.split(",") for s in range(a.seeds) if (lv, s) not in have]
    if done:
        print(f"resuming from {jsonl}: {len(done)} fit(s) reused, {len(jobs)} to run. "
              "Pass --fresh or a new --out to rerun them.", file=sys.stderr, flush=True)
    recs = list(done)
    with get_context("spawn").Pool(a.procs) as pool, open(jsonl, "w" if a.fresh else "a") as fh:
        for rec in pool.imap_unordered(fit_one, jobs, chunksize=1):
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            recs.append(rec)
    summary = {}
    for lv in a.levels.split(","):
        rows = [r for r in recs if r["level"] == lv and r.get("ok")]
        arr = np.array([r["abs_dEa"] for r in rows]) if rows else np.zeros((0, 3))
        summary[lv] = {"n_ok": len(rows), "mean_abs_dEa": arr.mean(0).tolist() if rows else None,
                       "std_abs_dEa": arr.std(0).tolist() if rows else None,
                       "mean_chi2_per_N": float(np.mean([r["chi2_per_N"] for r in rows])) if rows else None}
    json.dump({"protocol": __doc__, "runs": recs, "summary": summary}, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
