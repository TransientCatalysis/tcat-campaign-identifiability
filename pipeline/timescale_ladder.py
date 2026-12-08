"""Table timescale_ladder: RWGS at the generating parameters, mid-bed state W = 0.5 g, stoichiometric feed.

As archived (scripts/timescale_ladder.py): gross forward/reverse rates at the PSSH root of the
W = 0.5 g gas state; R7 gross/net = max(r7f, r7r)/|net|; 1/TOF = 1/|net R5|; x_CO and
GC S/N = x_CO / max(0.01 x_CO, 1e-4); per-pool coverage, gross consumption and theta/J.
Temperatures 650-800 K, plus 600 and 625 K (the archive found no converged active branch there).
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import rwgs as R  # noqa: E402

mk = R.mechanism()
surf = mk["species"][mk["nobs"]:]
out = {"points": [], "failures": []}
for T in (800.0, 750.0, 700.0, 650.0, 625.0, 600.0):
    try:
        y, th = R.pfr(mk["logA"], mk["Ea"], T, [0.5], return_surface=True)
    except R.ForwardFailure as e:
        out["failures"].append({"T": T, "error": str(e)}); print(T, "FAIL", e); continue
    y, th = y[0], th[0]
    lf, lr = R.logk(mk["logA"], mk["Ea"], T)
    lnx = np.log(np.maximum(np.r_[y * mk["P_bar"], th], 1e-300))
    rf, rr = np.exp(lf + mk["REACT"].T @ lnx), np.exp(lr + mk["PROD"].T @ lnx)
    net = rf[4] - rr[4]
    pools = {}
    for i, s in enumerate(surf):
        J = mk["REACT"][mk["nobs"] + i] @ rf + mk["PROD"][mk["nobs"] + i] @ rr
        pools[s] = {"theta": float(th[i]), "J_gross_per_s": float(J), "tau_s": float(th[i] / J)}
    x_co = float(y[2])
    pt = {"T_K": T, "net_per_site_s": float(net), "turnover_time_s": float(1 / abs(net)),
          "R7_gross_over_net": float(max(rf[6], rr[6]) / abs(net)), "R6_gross_over_net": float(max(rf[5], rr[5]) / abs(net)),
          "x_CO": x_co, "SN_GC": x_co / max(0.01 * x_co, 1e-4), "pools": pools}
    out["points"].append(pt)
    print(f"{T:.0f} K: R7 gross/net {pt['R7_gross_over_net']:.1f}  1/TOF {pt['turnover_time_s']:.0f} s  x_CO {x_co:.4f}  S/N {pt['SN_GC']:.0f}  tau_O* {pools['O*_s']['tau_s']:.2e}  tau_OH* {pools['OH*_s']['tau_s']:.2e}")
json.dump(out, open(ROOT / "results" / "timescale_ladder_v3.json", "w"), indent=1)
