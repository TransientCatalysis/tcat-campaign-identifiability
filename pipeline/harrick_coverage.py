"""Repeated-noise accuracy and interval coverage for the Harrick isotope switch (app:harrick_switch).

Independent of CIRCX: uses tcat_ident.harrick. Protocol as stated in the appendix (and in the coverage_check.py of
Gabriel's pre-release drivers (circx development repository @ 9af4572; not shipped in circx v0.1.0)):
  - noise-free readings at the generating parameters + N(0, sigma) draws, numpy default_rng(seed),
    one (count x 242) block; every design sees the same realization where schedules overlap;
  - designs GC+MS, GC+IR, GC+MS+IR (full schedules) and GC+IR with four post-switch spectra early
    (5, 13, 24, 39 s) or late (115, 152, 195, 240 s), both keeping the pre-switch spectrum;
  - per realization: best of two starts; likelihood-ratio membership of the generating rate from a
    nuisance-reoptimized fit at ln k_des = truth (Delta chi2 <= 3.84); Wald membership from the
    marginal log-rate variance of the inverse observed Hessian and of J^T J (skipped at a bound or
    when the curvature is not positive definite).
Writes results/harrick_coverage_v3.json.  `python pipeline/harrick_coverage.py [procs]`
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import harrick as H  # noqa: E402

SEEDS = (11911, 11912)
COUNT = 256
SCHEDULES = {"early": [-1, 5, 13, 24, 39], "late": [-1, 115, 152, 195, 240]}


def designs(d):
    out = [(m, d.mask(m)) for m in H.MODES if m != "GC"]
    out += [("GC+IR " + k, d.mask("GC+IR", t)) for k, t in SCHEDULES.items()]
    return out


def one(args):
    seed, rep, y = args
    d = H.Design()
    F = H.Fit(d, y)
    rows = []
    for name, mk in designs(d):
        cost, p, spread = F.best(mk)
        fixed = min(F.optimize(mk, s, {0: H.TRUE[0]})[0] for s in (p, H.ALT))
        delta = fixed - cost
        assert delta > -1e-6, (seed, rep, name, delta)
        boundary = bool(np.min(np.minimum(p - H.BOUNDS[:, 0], H.BOUNDS[:, 1] - p)) < 1e-6)
        row = dict(seed=seed, design=name, replicate=rep, k_des=float(np.exp(p[0])), boundary=boundary,
                   multistart_chi2_spread=spread, delta_chi2_truth=delta, profile_hit=int(delta <= H.LIMIT),
                   hessian_hit=None, jtj_hit=None)
        if not boundary:
            J = F.jac(p, mk)
            for label, C in (("hessian", F.hessian(p, mk)), ("jtj", J.T @ J)):
                try:
                    L = np.linalg.cholesky(C)
                except np.linalg.LinAlgError:
                    continue
                se = np.linalg.norm(np.linalg.solve(L, np.eye(6)[0]))
                row[label + "_hit"] = int(abs(p[0] - H.TRUE[0]) <= np.sqrt(H.LIMIT) * se)
        rows.append(row)
    return rows


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    d = H.Design()
    clean = d.predict(H.TRUE)
    jobs = []
    for seed in SEEDS:
        Y = clean + np.random.default_rng(seed).normal(size=(COUNT, len(clean))) * d.sigma
        jobs += [(seed, i, Y[i]) for i in range(COUNT)]
    t0 = time.time()
    with get_context("spawn").Pool(procs) as pool:
        rows = [r for rs in pool.map(one, jobs, chunksize=8) for r in rs]
    summary = {}
    for seed in SEEDS:
        for name, _ in designs(d):
            rs = [r for r in rows if r["seed"] == seed and r["design"] == name]
            item = dict(replicates=len(rs), boundary_count=sum(r["boundary"] for r in rs),
                        max_multistart_chi2_spread=max(r["multistart_chi2_spread"] for r in rs),
                        k_rmse=float(np.sqrt(np.mean([(r["k_des"] - np.exp(H.TRUE[0])) ** 2 for r in rs]))))
            for lab in ("hessian", "jtj", "profile"):
                v = [r[lab + "_hit"] for r in rs if r[lab + "_hit"] is not None]
                item[lab] = dict(covered=int(sum(v)), valid=len(v))
            summary[f"{seed}:{name}"] = item
            print(seed, name, item, flush=True)
    json.dump({"protocol": __doc__, "seeds": SEEDS, "count": COUNT, "wall_s": time.time() - t0,
               "summary": summary, "rows": rows},
              open(ROOT / "results" / "harrick_coverage_v3.json", "w"), indent=1)


if __name__ == "__main__":
    main()
