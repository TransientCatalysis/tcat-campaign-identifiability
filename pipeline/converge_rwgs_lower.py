"""Converge the two unpenalized RWGS Ea_R5 profile points that bracket the lower 95% crossing
(0.93 and 0.935 eV), to meet CIRCX's acceptance rule: a numerical lower limit needs two
nuisance-optimized points on opposite sides of the cutoff (the acceptance rule used for the CIRCX profiles).

Each point is restarted twice with max_nfev 2000 (same objective, bounds and TRF settings as
profile_rwgs.py): (a) from its own best stored nuisance vector, (b) from the converged 0.945 eV
optimum with ln A5 shifted to keep k5(750 K). Writes results/rwgs_lower_converge_v3.json; the
best result per point is merged into results/rwgs_profile_v3.json only if it converged (status > 0)
and lowers the objective.

`python pipeline/converge_rwgs_lower.py own` runs only the own-start restarts (a). Run history:
the first full run (2026-12-02/03) finished three of four jobs -- 0.93 own 220.721 (status 3),
0.935 own 218.277 (status 3), 0.93 from_0.945 225.058 (status 3, worse) -- and was stopped after
~19 h with 0.935 from_0.945 still running, because results were only written at the end. Each
record is now appended to the output file as soon as its job finishes.
The own-start rerun of 2026-12-03 ran 23 h without finishing a step: a trial point made the bed ODE
crawl. rwgs.pfr now caps rhs calls (PFR_MAX_RHS), so such a point fails as ForwardFailure (residual 1e4,
which least_squares rejects) and the run of 2026-12-04 stores each converged point with its parameter vector.
"""
import json, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "src"))
import profile_rwgs as P  # noqa: E402

NFEV = 2000
import subprocess  # noqa: E402
from tcat_ident import rwgs as P_R  # noqa: E402
COMMIT = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def _run(item):
    i, job = item
    return i, P.chain(job)


def main():
    out = json.load(open(ROOT / "results" / "rwgs_profile_v3.json"))
    best = {round(r["Ea_R5"], 4): r for r in out["runs"] if not r["prior"]}
    ref = best[0.945]
    own_only = "own" in sys.argv[1:]
    jobs, labels = [], []
    for ea in (0.93, 0.935):
        jobs.append(([ea], False, best[ea]["x"], NFEV)); labels.append("own")
        if not own_only:
            x = np.array(ref["x"]); x[4] += (ea - 0.945) / (P.KB * 750.0)
            jobs.append(([ea], False, x.tolist(), NFEV)); labels.append("from_0.945")
    recs = []
    dest = ROOT / "results" / "rwgs_lower_converge_v3.json"
    with get_context("spawn").Pool(len(jobs)) as pool:
        for i, r in pool.imap_unordered(_run, list(enumerate(jobs))):
            recs.append(dict(r[0], start=labels[i], commit=COMMIT, pfr_max_rhs=P_R.PFR_MAX_RHS))
            json.dump(recs, open(dest, "w"), indent=1)
    changed = False
    for r in recs:
        k = round(r["Ea_R5"], 4)
        if r["status"] > 0 and r["obj"] < best[k]["obj"] + 1e-9:
            out.setdefault("runs_superseded", []).append(best[k]); best[k] = r; changed = True
    if changed:
        out["runs"] = [r for r in out["runs"] if r["prior"]] + sorted(best.values(), key=lambda r: r["Ea_R5"])
        rows = sorted(best.values(), key=lambda r: r["Ea_R5"])
        out["ci95"]["no_prior"] = P.crossings([r["Ea_R5"] for r in rows], [r["obj"] for r in rows])
        json.dump(out, open(ROOT / "results" / "rwgs_profile_v3.json", "w"), indent=1)
    print(json.dumps([{k: r[k] for k in ("Ea_R5", "start", "obj", "status", "nfev")} for r in recs]))
    print(json.dumps(out["ci95"]))


if __name__ == "__main__":
    main()
