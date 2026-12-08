"""Regenerate the CO-oxidation synthetic data (E1, E2, E4, E9) with the TCAT forward.

Generating parameters are unchanged (Ea 0/0.981/0.750 eV, ln A = ln(kB T/h), fixed dE).
Clean signals come from tcat_ident.coox; the standardized noise draws are the
archived ones, replayed from their seeds in their original order:

* E1: np.random.default_rng(42) over the (10, 3) GC block (all_synthetic_data_v2.json)
* E2, E4, E8, E9_450, E9_500: one np.random.default_rng(20260611) stream, consumed in
  that order (refit_coox_v2.py). E8's (10, 18) block is drawn even though E8 is not
  regenerated here, so the E9 draws stay identical to the archive.

Noise laws: GC sigma = max(0.01|y|, 1e-4); E9 band sigma 0.01; clip at 0 (as archived).
Writes results/coox_data_v3.json with per-point archived-vs-new deltas in sigma.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import coox as C  # noqa: E402

GC_REL, GC_FLOOR, DRIFTS_SIGMA = 0.01, 1e-4, 0.01
W_E2 = [1., 2., 5., 10., 20., 30., 50., 70., 100.]
W_E4 = [0.25, 0.5, 0.75, 1., 1.5, 2., 2.5, 3., 3.5, 4.]
YCO_LADDER = [0.01, 0.02, 0.05, 0.08, 0.12, 0.17, 0.22, 0.28, 0.34, 0.40, 0.45, 0.50]


def gc_block(y_true, z):
    sig = np.maximum(GC_REL * np.abs(y_true), GC_FLOOR)
    raw = y_true + sig * z
    return np.maximum(raw, 0.0), sig, int((raw < 0).sum())


def main():
    v2 = json.load(open(ROOT / "frozen" / "all_synthetic_data_v2.json"))
    prev = json.load(open(ROOT / "frozen" / "refit_v2_truth_preview.json"))
    out = {"generator": "pipeline/generate_coox.py", "forward": "tcat_ident.coox (tcat-kinetics compile_rhs)",
           "Ea_true": C.EA_TRUE.tolist(), "dE": C.DE.tolist()}

    # E1 (500 K, v2 grid), seed 42
    W1 = v2["pfr_gc"]["W_points"]
    y1, th1 = C.pfr(*C.truth_params(500.), 500., W1, return_surface=True)
    z1 = np.random.default_rng(42).standard_normal(y1.shape)
    m1, s1, c1 = gc_block(y1, z1)
    out["E1"] = {"T": 500., "W": W1, "y_true": y1.tolist(), "theta_true": th1.tolist(), "y_meas": m1.tolist(),
                 "sigma": s1.tolist(), "n_clipped": c1,
                 "delta_vs_v2_sigma": ((y1 - np.array(v2["pfr_gc"]["y_true"])) / s1).tolist()}

    rng = np.random.default_rng(20260611)
    for label, T, W in (("E2", 450., W_E2), ("E4", 550., W_E4)):
        y, th = C.pfr(*C.truth_params(T), T, W, return_surface=True)
        z = rng.standard_normal(y.shape)
        m, s, c = gc_block(y, z)
        out[label] = {"T": T, "W": W, "y_true": y.tolist(), "theta_true": th.tolist(), "y_meas": m.tolist(),
                      "sigma": s.tolist(), "n_clipped": c,
                      "delta_vs_v2_sigma": ((y - np.array(prev[label]["y_true"])) / s).tolist()}
    rng.standard_normal((10, 18))  # E8 block: consumed to keep the E9 draws identical
    out["E9"] = {}
    for T in (450., 500.):
        th, res = C.harrick(*C.truth_params(T), T, YCO_LADDER)
        A = th[:, 1]
        raw = A + DRIFTS_SIGMA * rng.standard_normal(A.shape)
        out["E9"][f"{T:.0f}"] = {"y_CO": YCO_LADDER, "A_true": A.tolist(), "A_meas": np.maximum(raw, 0).tolist(),
                                 "theta_true": th.tolist(), "sigma": DRIFTS_SIGMA, "n_clipped": int((raw < 0).sum()),
                                 "max_root_residual": float(res.max()),
                                 "delta_vs_v2_sigma": ((A - np.array(prev["E9"][f"{T:.0f}"]["A_true"])) / DRIFTS_SIGMA).tolist()}
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(out, open(ROOT / "results" / "coox_data_v3.json", "w"), indent=1)
    for key in ("E1", "E2", "E4"):
        d = np.abs(np.array(out[key]["delta_vs_v2_sigma"]))
        print(f"{key}: max |new - archived| = {d.max():.3g} sigma; clipped {out[key]['n_clipped']}")
    for T, e in out["E9"].items():
        print(f"E9 {T}: max |new - archived| = {np.abs(e['delta_vs_v2_sigma']).max():.3g} sigma")


if __name__ == "__main__":
    main()
