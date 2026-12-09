"""RWGS fits (Table rwgs_v2, Fig. progressive_v2 b) on the regenerated five-temperature data.

Protocol kept from the archived refit_rwgs_v2.py:
  fit1  per-temperature fits of ln k_f for R5-R7 (R1-R4 frozen at truth), 5 seeds,
        init = truth shifted by U(-0.3, 0.3) eV-equivalent from default_rng(1000 + seed),
        box init +- 0.4 eV-equivalent; bounded TRF, FD Jacobian
  fit2  per-seed Arrhenius regression of the fit1 ln k_f(T) -> (ln A, Ea)
  fit3  joint (ln A, Ea) of R5-R7 from each seed's fit2 point, box ln A +- 5, Ea +- 0.6 eV;
        data block scaled to the mean chi2 per point; with the Eyring prior
        (w = 1e-2 on mean(((ln A - ln A_true)/0.3)^2)) and without.
Changed: the forward (campaign RWGS forward, fixed site capacities, adaptive extent integration).
Usage: python fit_rwgs.py [--procs 8] [--out PATH] [--fresh]
Cost: about 1-2 h on 8 processes.
Resume: fits already in the checkpoint (PATH with suffix .jsonl, committed for the default
PATH) are reused, not rerun. To rerun from scratch, pass a new --out path or --fresh.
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
KB = 8.617333262e-5
FIT = [4, 5, 6]
N_SEEDS, PERT, BOX1, BOX_LA, BOX_EA, PW, PS = 5, 0.3, 0.4, 5.0, 0.6, 1e-2, 0.3
FAIL = 1e6


def _ctx():
    from tcat_ident import rwgs as R
    data = json.load(open(ROOT / "results" / "rwgs_data_v3.json"))
    return R, R.mechanism(), data


def lf_true(mk, T):
    return mk["logA"] - mk["Ea"] / (KB * T)


def pred_lf(R, mk, lf, T, W):
    """Forward at arbitrary forward ln k (Arrhenius split irrelevant at one T): logA = lf, Ea = 0."""
    return R.pfr(lf, np.zeros(7), T, W)


def fit1_job(job):
    T, s = job
    from scipy.optimize import least_squares
    R, mk, data = _ctx()
    d = data["per_T"][T]
    yo, sg, W, Tf = np.array(d["y_obs"]), np.array(d["sigma"]), data["W"], float(T)
    lf0 = lf_true(mk, Tf)

    def res(q):
        lf = lf0.copy(); lf[FIT] = q
        try:
            return ((pred_lf(R, mk, lf, Tf, W) - yo) / sg).ravel()
        except R.ForwardFailure:
            return np.full(yo.size, FAIL)

    rng = np.random.default_rng(1000 + s)
    dEa = rng.uniform(-PERT, PERT, 3)
    q0 = lf0[FIT] - dEa / (KB * Tf)
    bw = BOX1 / (KB * Tf)
    t0 = time.time()
    r = least_squares(res, q0, bounds=(q0 - bw, q0 + bw), method="trf", diff_step=1e-3,
                      ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=250)
    lf = lf0.copy(); lf[FIT] = r.x
    rec = {"T": T, "seed": s, "lf_fit": lf.tolist(), "dEa_equiv_err_R567": (-(r.x - lf0[FIT]) * KB * Tf).tolist(),
           "cost_final": float(r.cost), "cost_truth": 0.5 * float(np.sum(res(lf0[FIT]) ** 2)),
           "status": int(r.status), "nfev": int(r.nfev), "wall_s": time.time() - t0}
    print(json.dumps({k: rec[k] for k in ("T", "seed", "dEa_equiv_err_R567", "cost_final", "cost_truth")}), flush=True)
    return rec


def fit3_job(job):
    s, p0, use_prior = job
    from scipy.optimize import least_squares
    R, mk, data = _ctx()
    temps = list(data["per_T"])
    obs = {T: (np.array(data["per_T"][T]["y_obs"]), np.array(data["per_T"][T]["sigma"])) for T in temps}
    n = sum(o[0].size for o in obs.values())
    ds = 1.0 / np.sqrt(n)
    psc = np.sqrt(PW / 3) / PS if use_prior else 0.0

    def res(p):
        lA, Ea = mk["logA"].copy(), mk["Ea"].copy()
        lA[FIT], Ea[FIT] = p[:3], p[3:]
        parts = []
        for T in temps:
            try:
                y = R.pfr(lA, Ea, float(T), data["W"])
            except R.ForwardFailure:
                return np.full(n + (3 if use_prior else 0), FAIL)
            parts.append(((y - obs[T][0]) / obs[T][1]).ravel() * ds)
        if use_prior:
            parts.append(psc * (lA[FIT] - mk["logA"][FIT]))
        return np.concatenate(parts)

    lo = np.r_[mk["logA"][FIT] - BOX_LA, mk["Ea"][FIT] - BOX_EA]
    hi = np.r_[mk["logA"][FIT] + BOX_LA, mk["Ea"][FIT] + BOX_EA]
    p0 = np.clip(np.asarray(p0), lo + 1e-9, hi - 1e-9)
    t0 = time.time()
    r = least_squares(res, p0, bounds=(lo, hi), method="trf", diff_step=1e-3,
                      ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=150)
    lA, Ea = mk["logA"].copy(), mk["Ea"].copy()
    lA[FIT], Ea[FIT] = r.x[:3], r.x[3:]
    at_b = bool(np.any(np.isclose(r.x, lo, atol=1e-9)) or np.any(np.isclose(r.x, hi, atol=1e-9)))
    rec = {"seed": s, "prior": use_prior, "logA": lA.tolist(), "Ea": Ea.tolist(),
           "dlogA": (lA - mk["logA"]).tolist(), "dEa": (Ea - mk["Ea"]).tolist(),
           "cost_final": float(r.cost), "at_bound": at_b, "status": int(r.status), "nfev": int(r.nfev),
           "wall_s": time.time() - t0}
    print(json.dumps({k: rec[k] for k in ("seed", "prior", "dEa", "cost_final", "at_bound")}), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "rwgs_fits_v3.json"))
    ap.add_argument("--fresh", action="store_true", help="ignore and overwrite the checkpoint")
    a = ap.parse_args()
    R, mk, data = _ctx()
    temps = list(data["per_T"])
    ck = Path(a.out).with_suffix(".jsonl")
    done = [json.loads(l) for l in open(ck)] if ck.exists() and not a.fresh else []
    if a.fresh and ck.exists():
        ck.unlink()
    if done:
        print(f"resuming from {ck}: {len(done)} fit(s) reused. Pass --fresh or a new --out to rerun them.",
              file=sys.stderr, flush=True)

    def run(pool, fn, jobs, key):
        have = [r for r in done if r.get("stage") == key]
        seen = {json.dumps(r["job"]) for r in have}
        todo = [j for j in jobs if json.dumps(j) not in seen]
        out = [r["rec"] for r in have]
        with open(ck, "a") as fh:
            for j, rec in zip(todo, pool.imap(fn, todo, chunksize=1)):
                fh.write(json.dumps({"stage": key, "job": j, "rec": rec}) + "\n"); fh.flush()
                out.append(rec)
        return out

    with get_context("spawn").Pool(a.procs) as pool:
        f1 = run(pool, fit1_job, [[T, s] for T in temps for s in range(N_SEEDS)], "fit1")
        Ts = np.array([float(T) for T in temps])
        X = np.column_stack([np.ones_like(Ts), -1.0 / (KB * Ts)])
        f2 = []
        for s in range(N_SEEDS):
            lf = np.array([next(r["lf_fit"] for r in f1 if r["T"] == T and r["seed"] == s) for T in temps])
            beta = np.linalg.lstsq(X, lf, rcond=1e-14)[0]
            f2.append({"seed": s, "logA": beta[0].tolist(), "Ea": beta[1].tolist()})
        jobs = [[s, np.r_[np.array(f2[s]["logA"])[FIT], np.array(f2[s]["Ea"])[FIT]].tolist(), pr]
                for pr in (True, False) for s in range(N_SEEDS)]
        f3 = run(pool, fit3_job, jobs, "fit3")
    summ = {}
    for pr in (True, False):
        rows = [r for r in f3 if r["prior"] == pr]
        dEa = np.array([r["dEa"] for r in rows])[:, FIT]
        dlA = np.array([r["dlogA"] for r in rows])[:, FIT]
        summ["with_prior" if pr else "no_prior"] = {
            "Ea_err_mean": dEa.mean(0).tolist(), "Ea_err_std": dEa.std(0).tolist(),
            "dlogA_mean": dlA.mean(0).tolist(), "dlogA_max_abs": np.abs(dlA).max(0).tolist(),
            "n_at_bound": int(sum(r["at_bound"] for r in rows))}
    f1_err = np.array([r["dEa_equiv_err_R567"] for r in f1])
    lnk_err = np.abs(np.array([np.array(r["lf_fit"])[FIT] - lf_true(mk, float(r["T"]))[FIT] for r in f1]))
    summ["fit1"] = {"max_abs_dlnk": lnk_err.max(0).tolist(), "mean_abs_dEa_equiv": np.abs(f1_err).mean(0).tolist()}
    json.dump({"protocol": __doc__, "fit1": f1, "fit2": f2, "fit3": f3, "summary": summ},
              open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
