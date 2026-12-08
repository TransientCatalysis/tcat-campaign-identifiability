"""Regenerate the RWGS five-temperature PFR GC data (Fig. rwgs_reconciled) with the campaign forward.

Generating parameters unchanged (rwgs_L4_definitive truth, reconciled v2 thermochemistry).
Noise: sigma = max(0.01|y|, 1e-4), unclipped as archived; the archived standardized draws are recovered from the archive
as z = (y_obs - y_true)/sigma (the data seed 0 stream order is not recorded) and reapplied.
Writes results/rwgs_data_v3.json with deltas vs the archived truth in sigma.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import rwgs as R  # noqa: E402

a = json.load(open(ROOT / "frozen" / "rwgs_reconciled_data_v2.json"))
mk = R.mechanism()
W = np.array(a["W"])
out = {"W": W.tolist(), "species_gas": a["species_gas"], "per_T": {}}
for T in a["per_T"]:
    ya, sa, oa = (np.array(a["per_T"][T][k]) for k in ("y_true", "sigma", "y_obs"))
    z = (oa - ya) / sa
    clipped = int(np.sum(oa <= 0))
    y = R.pfr(mk["logA"], mk["Ea"], float(T), W)
    s = np.maximum(0.01 * np.abs(y), 1e-4)
    out["per_T"][T] = {"y_true": y.tolist(), "sigma": s.tolist(), "y_obs": (y + s * z).tolist(),   # archived RWGS data are not clipped
                       "z": z.tolist(), "archived_clipped": clipped,
                       "delta_vs_v2_sigma": ((y - ya) / s).tolist()}
    print(T, "max |new - archived| =", np.abs((y - ya) / s).max().round(3), "sigma; outlet y", y[-1].round(5))
json.dump(out, open(ROOT / "results" / "rwgs_data_v3.json", "w"), indent=1)
