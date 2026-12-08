"""Compare the TCAT RWGS forward with the CIRCX 80-digit 750 K reference
(circx v0.1.0, doi:10.5281/zenodo.24916796, examples/validation/rwgs_750k/rwgs_750k_mp80.json;
first taken from circx-dev c3c5f67, byte-identical).

The reference fixes the archived inlet site capacities (0.36404 / 0.63596) along the bed, 10 bar,
F = 1e-6 mol/s, rho 1e18 sites/g. TCAT is run with exactly those capacities (instead of its 0.5/0.5
default), the same rate constants (checked equal), at the ten reference loadings.
Usage: python pipeline/validate_circx_rwgs750.py <path to rwgs_750k_mp80.json>
Writes results/validate_circx_rwgs750_v3.json.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import rwgs as R  # noqa: E402

SHA = "00bceb276c9c7294857dcf92540d4ee4ad6424c808b29e5d056f39292cff05af"   # circx v0.1.0 examples/validation/paper-reference-sha256.txt
path = Path(sys.argv[1])
raw = path.read_bytes()
assert hashlib.sha256(raw).hexdigest() == SHA, "reference file does not match circx v0.1.0"
ref = json.loads(raw)
mk = R.mechanism()
lf, lr = (np.asarray(a) for a in R.logk(mk["logA"], mk["Ea"], 750.0, 1.0))
checks = {"sha256": hashlib.sha256(raw).hexdigest(),
          "max_dlogk_fwd": float(np.max(np.abs(lf - ref["forward_log_k"]))),
          "max_dlogk_rev": float(np.max(np.abs(lr - ref["reverse_log_k"]))),
          "P_bar": [mk["P_bar"], ref["pressure_Pa"] / 1e5], "F_total": [mk["F_total"], ref["inlet_flow_mol_s"]],
          "rhoa_mol": [mk["rhoa_mol"], ref["site_density_per_g"] / ref["avogadro_per_mol"]]}
cap = ref["site_capacity"]
mk["targets"] = {"h": cap[0], "s": cap[1]}     # mechanism() is cached: this sets the capacities used below
W = [p["W_g"] for p in ref["points"]]
y, th = R.pfr(mk["logA"], mk["Ea"], 750.0, W, y_feed=tuple(ref["inlet"]["gas"]), return_surface=True)
th_in = R.feed_root(mk["logA"], mk["Ea"], 750.0, np.array(ref["inlet"]["gas"]))
r5 = []
for yi, ti in zip(y, th):
    _, _, net, _ = R.surface_root(lf, lr, yi * mk["P_bar"], ti)
    r5.append(float(np.asarray(net)[4]))
gas_ref = np.array([p["gas"] for p in ref["points"]]); th_ref = np.array([p["theta"] for p in ref["points"]])
r5_ref = np.array([p["net_R5_per_s"] for p in ref["points"]])


def rel(a, b, floor):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), floor)))


sigma = np.maximum(0.01 * np.abs(gas_ref), 1e-4)        # campaign GC law, for scale
out = {"protocol": __doc__, "checks": checks, "W_g": W,
       "inlet_theta_max_abs": float(np.max(np.abs(th_in - ref["inlet"]["theta"]))),
       "inlet_theta_max_rel_gt1e-6": rel(th_in, np.array(ref["inlet"]["theta"]), 1e-6),
       "gas_max_abs": float(np.max(np.abs(y - gas_ref))), "gas_max_rel": rel(y, gas_ref, 1e-12),
       "gas_max_in_sigma": float(np.max(np.abs(y - gas_ref) / sigma)),
       "theta_max_abs": float(np.max(np.abs(th - th_ref))), "theta_max_rel_gt1e-6": rel(th, th_ref, 1e-6),
       "net_R5_max_rel": rel(np.array(r5), r5_ref, 1e-300),
       "tcat": {"gas": y.tolist(), "theta": th.tolist(), "net_R5_per_s": r5, "inlet_theta": np.asarray(th_in).tolist()}}
json.dump(out, open(ROOT / "results" / "validate_circx_rwgs750_v3.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("protocol", "tcat", "W_g")}, indent=1))
