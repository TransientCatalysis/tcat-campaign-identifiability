"""Export the TCAT equal-capacity (0.5/0.5) RWGS truth as a validation input in the schema of
CIRCX examples/validation/rwgs_750k/rwgs_750k_mp80.json, one block per campaign temperature
(700, 730, 750, 780, 800 K) at the campaign loadings. This is the input that the 0.5/0.5 fits and
profile intervals rest on (a CIRCX fixture validates only the case it was computed for).
TCAT precision is binary64 (Radau rtol 1e-11, Newton phi < 1e-10); an independent high-precision
CIRCX solve of the same blocks would close the loop.
Writes results/rwgs_equal_capacity_reference_v3.json.
"""
import json, platform, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import rwgs as R  # noqa: E402

mk = R.mechanism()
W = json.load(open(ROOT / "results" / "rwgs_data_v3.json"))["W"]
blocks = {}
for T in (700.0, 730.0, 750.0, 780.0, 800.0):
    lf, lr = (np.asarray(a) for a in R.logk(mk["logA"], mk["Ea"], T, 1.0))
    feed = np.array([0.5, 0.5, 0.0, 0.0])
    y, th = R.pfr(mk["logA"], mk["Ea"], T, W, y_feed=tuple(feed), return_surface=True)
    th_in = R.feed_root(mk["logA"], mk["Ea"], T, feed)
    pts = []
    for Wi, yi, ti in zip(W, y, th):
        _, phi, net, _ = R.surface_root(lf, lr, yi * mk["P_bar"], ti)
        pts.append({"W_g": float(Wi), "gas": yi.tolist(), "theta": np.asarray(ti).tolist(),
                    "net_R5_per_s": float(np.asarray(net)[4]), "pssh_residual": float(phi)})
    blocks[f"{T:.0f}"] = {"temperature_K": T, "pressure_Pa": mk["P_bar"] * 1e5, "site_density_per_g": 1e18,
                          "avogadro_per_mol": R.N_A, "inlet_flow_mol_s": mk["F_total"],
                          "site_capacity": [R.SITE_CAPACITY["h"], R.SITE_CAPACITY["s"]],
                          "forward_log_k": lf.tolist(), "reverse_log_k": lr.tolist(),
                          "inlet": {"gas": feed.tolist(), "theta": np.asarray(th_in).tolist()}, "points": pts}
out = {"provenance": {"method": "TCAT binary64: log-coverage Newton PSSH with site-capacity rows; "
                                "extent ODE (Radau, rtol 1e-11)", "script": "pipeline/export_rwgs_reference.py",
                      "species_gas": mk["species"][:mk["nobs"]], "species_surface": mk["species"][mk["nobs"]:],
                      "python": platform.python_version(), "numpy": np.__version__},
       "blocks": blocks}
json.dump(out, open(ROOT / "results" / "rwgs_equal_capacity_reference_v3.json", "w"), indent=1)
print({T: (b["points"][-1]["gas"][2], max(p["pssh_residual"] for p in b["points"])) for T, b in blocks.items()})
