"""Polish RWGS Ea_R5 profile points that are not at their minimum, and refit points stored without
their parameter vector.

A profile point is the minimum over the nuisance parameters at fixed Ea_R5, so any parameter vector
with a lower objective shows the stored point is not converged. Two checks found such points
(2026-12-04):
  * Ea_R5 >= 0.965 eV: the penalized fit's vector gives a lower unpenalized chi2 than the stored
    unpenalized fit (by up to 7.5e3 at 1.6 eV), so notebook 05's high-side agreement check failed;
  * 0.95 eV: 217.30, above both neighbours (215.56 at 0.945, 215.64 at 0.955).

For each target, the candidate starts are its own vector, the penalized vector at the same Ea_R5,
and the neighbours' unpenalized vectors (ln A5 shifted to keep k5(750 K)). The start with the
lowest objective is refined with the same least-squares settings as profile_rwgs.py and max_nfev 300.
Six centre points (unpenalized 0.95 and 0.955; penalized 0.94-0.955 eV) were stored from logs
without their vectors; they are refitted too, from their neighbours and from the generating values.
A result replaces the stored point if it converged (status > 0) and lowers the objective, or, for a
point stored without a vector, if it converged and lies within TOL_NOVEC of the stored objective
(the difference is reported). Replaced records go to runs_superseded and both ci95 are recomputed.

    python pipeline/polish_rwgs_profile.py            # writes results/rwgs_polish_v3.json, merges
    python pipeline/polish_rwgs_profile.py --merge    # re-merge the saved records only (no fitting)
    python pipeline/polish_rwgs_profile.py --targets p0.93,p0.945,n0.94 --out rwgs_polish2_v3.json
        # p = penalized, n = unpenalized; a second pass after the first one merged
"""
import json, subprocess, sys
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline")); sys.path.insert(0, str(ROOT / "src"))
import profile_rwgs as P  # noqa: E402
from tcat_ident import rwgs as R  # noqa: E402

TARGETS = [(e, False) for e in (0.95, 0.955, 0.965, 0.97, 0.975, 0.98, 1.0, 1.05, 1.15, 1.3, 1.6)] + \
          [(e, True) for e in (0.94, 0.945, 0.95, 0.955)]
TOL_NOVEC = 0.05
NFEV = 300
WORKERS = 6
FREE = [0, 1, 2, 3, 5, 6]
COMMIT = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                        capture_output=True, text=True).stdout.strip()


def objective(x, ea5, prior=False):
    data = json.load(open(ROOT / "results" / "rwgs_profile_data_v3.json"))
    lA = np.asarray(x[:7]); Ea = np.empty(7); Ea[FREE] = x[7:]; Ea[4] = ea5
    tot = 0.0
    for Tk, d in data.items():
        try:
            y = R.pfr(lA, Ea, float(Tk), d["W"])
        except R.ForwardFailure:
            return np.inf
        tot += float(np.sum(((y - np.array(d["y_meas"])) / np.array(d["sigma"])) ** 2))
    if prior:
        tot += float(np.sum(((lA - P.EY750) / 2.0) ** 2))
    return tot


def _run(item):
    ea5, prior, starts = item
    scored = sorted(((objective(x, ea5, prior), label, x) for label, x in starts), key=lambda t: t[0])
    obj0, label, x0 = scored[0]
    rec = P.chain(([ea5], prior, x0, NFEV))[0]
    return dict(rec, start=label, start_obj=obj0, starts_scored={l: o for o, l, _ in scored},
                commit=COMMIT, pfr_max_rhs=R.PFR_MAX_RHS)


def _arg(flag):
    a = sys.argv[1:]
    return a[a.index(flag) + 1] if flag in a else None


def main():
    global TARGETS
    path = ROOT / "results" / "rwgs_profile_v3.json"
    dest = ROOT / "results" / (_arg("--out") or "rwgs_polish_v3.json")
    if _arg("--targets"):
        TARGETS = [(float(t[1:]), t[0] == "p") for t in _arg("--targets").split(",")]
    if "--merge" in sys.argv[1:]:
        return merge(json.load(open(dest)))
    out = json.load(open(path))
    mk = R.mechanism()
    truth = np.r_[mk["logA"], mk["Ea"][FREE]]
    items = []
    for ea, prior in TARGETS:
        same = {round(r["Ea_R5"], 4): r for r in out["runs"] if r["prior"] == prior}
        other = {round(r["Ea_R5"], 4): r for r in out["runs"] if r["prior"] != prior}
        grid = sorted(same)
        starts = []
        if "x" in same[ea]:
            starts.append(("own", same[ea]["x"]))
        if "x" in other.get(ea, {}):
            starts.append(("other profile", other[ea]["x"]))
        i = grid.index(ea)
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < len(grid) and "x" in same[grid[j]]:
                x = np.array(same[grid[j]]["x"]); x[4] += (ea - grid[j]) / (P.KB * 750.0)
                starts.append((f"neighbour {grid[j]}", x.tolist()))
        x = truth.copy(); x[4] += (ea - mk["Ea"][4]) / (P.KB * 750.0)
        starts.append(("generating", x.tolist()))
        items.append((ea, prior, starts))
    if "--all-starts" in sys.argv[1:]:
        # Descend from EVERY candidate start, not only the best-scoring one: a point
        # stuck on its own vector (status 3, xtol) scores best at the outset and is
        # otherwise always chosen. merge() keeps a refit only if it lowers the objective.
        items = [(ea, prior, [st]) for ea, prior, sts in items for st in sts]
    recs = []
    with get_context("spawn").Pool(WORKERS) as pool:
        for r in pool.imap_unordered(_run, items):
            recs.append(r)
            json.dump(recs, open(dest, "w"), indent=1)
            print(json.dumps({k: r[k] for k in ("Ea_R5", "prior", "start", "start_obj", "obj", "status", "nfev")}), flush=True)
    merge(recs)


def merge(recs):
    path = ROOT / "results" / "rwgs_profile_v3.json"
    out = json.load(open(path))   # re-read: the lower-crossing driver may have merged meanwhile
    key = lambda r: (round(r["Ea_R5"], 4), bool(r["prior"]))
    best = {key(r): r for r in out["runs"]}
    changed = False
    for r in recs:
        old = best[key(r)]
        novec = "x" not in old
        if r["status"] > 0 and (r["obj"] < old["obj"] - 1e-9 or (novec and r["obj"] < old["obj"] + TOL_NOVEC)):
            print(f"replace {key(r)}: {old['obj']:.4f} -> {r['obj']:.4f}" + (" (stored without vector)" if novec else ""))
            out.setdefault("runs_superseded", []).append(old); best[key(r)] = r; changed = True
        else:
            print(f"keep    {key(r)}: stored {old['obj']:.4f}, refit {r['obj']:.4f} status {r['status']}"
                  + (" -- STILL NO VECTOR" if novec else ""))
    if changed:
        out["runs"] = sorted(best.values(), key=lambda r: (r["prior"], r["Ea_R5"]))
        for prior, name in ((True, "with_prior"), (False, "no_prior")):
            rows = [r for r in out["runs"] if r["prior"] == prior]
            out["ci95"][name] = P.crossings([r["Ea_R5"] for r in rows], [r["obj"] for r in rows])
        json.dump(out, open(path, "w"), indent=1)
        print("merged; ci95:", out["ci95"])


if __name__ == "__main__":
    main()
