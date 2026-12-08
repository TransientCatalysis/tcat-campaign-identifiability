"""E8: 500 K CO isotope switch in the CSTR, physical label balance (compared with circx v0.1.0 examples/validation/e8_500k).

Units and inputs (CSTR): 12.5 mL gas volume; 60 actual mL/min at reactor conditions (500 K, 1 bar
absolute) = 1e-6 m^3/s = 24.0545 umol/s, tau = 12.5 s; 0.35 g catalyst at 1e18 sites/g
(0.5812 umol sites); feed CO:O2 1:1; gas activity = partial pressure / 1 bar.
Steady state: tcat_ident.coox.cstr_ss_fixed_point (tcat-kinetics compile_rhs rates; mol/s balances;
agrees with the transient cstr_ss to 3.5e-7 relative).
Switch at t = 0: inlet CO becomes 100% 13CO. Labelled-carbon balances (mol/s) over gas CO, CO*
and gas CO2 with the four directional fluxes at the chemical steady state:
    N_CO  da/dt = F_in,CO - F_out,CO a - A1f a + A1r b
    n_CO* db/dt = A1f a - A1r b - A3f b + A3r c
    N_CO2 dc/dt = A3f b - A3r c - F_out,CO2 c
Observation (archived E8 design): absorbance S = theta_CO* [(1 - b) E12 + b E13] on the 18 archived
channels at the 10 archived times; sigma 0.01 AU; archived standardized draws (rng 20260611 after
the E2 and E4 blocks); clipped at zero.

Writes results/e8_switch_v3.json: steady state, label paths at the archived times, the 180
absorbances, and comparisons with ideal washout, the archived prescribed switch and the CIRCX
physical path (circx v0.1.0, examples/validation/e8_500k/signal-comparison.json).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import coox as C  # noqa: E402

T, W_CAT, SIG = 500.0, 0.35, 0.01
NU = np.linspace(1600, 2200, 100)


def gauss(c, fwhm, i):
    s = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return i * np.exp(-0.5 * ((NU - c) / s) ** 2)


E12 = gauss(2070, 20, 1.0) + gauss(1850, 25, 0.6)
E13 = gauss(2020, 20, 1.0) + gauss(1805, 25, 0.6)
PREV = json.load(open(ROOT / "frozen" / "refit_v2_truth_preview.json"))["E8"]
ACTIVE = np.array(PREV["active"], bool)
T_ISO = np.array(PREV["t_iso"])


def switch(logA, Ea, t_eval=T_ISO):
    st = C.cstr_ss_fixed_point(logA, Ea, T, W_CAT)   # checked against C.cstr_ss (transient) to 3.5e-7
    k = np.asarray(C.rate_constants(logA, Ea, T))
    o = C._model()[4]
    tv, tc, to = st.theta
    y = st.y
    cat = C.RHOA * W_CAT / C.N_A
    N = 1e5 * C.P_BAR * C.V_CSTR / (C.R_GAS * T)
    A1f, A1r = cat * k[o["k1"]] * y[0] * tv, cat * k[o["k_1"]] * tc
    A3f, A3r = cat * k[o["k3"]] * tc * to, cat * k[o["k_3"]] * y[2] * tv ** 2
    Fin_co, Fout_co, Fout_co2 = st.F_in * 0.5, st.F_out * y[0], st.F_out * y[2]
    NCO, NCO2, ns = N * y[0], N * y[2], cat * tc

    # linear, constant coefficients: z' = A z + u, solved exactly by the matrix exponential
    A = np.array([[-(Fout_co + A1f) / NCO, A1r / NCO, 0.0],
                  [A1f / ns, -(A1r + A3f) / ns, A3r / ns],
                  [0.0, A3f / NCO2, -(A3r + Fout_co2) / NCO2]])
    u = np.array([Fin_co / NCO, 0.0, 0.0])
    z_inf = -np.linalg.solve(A, u)                     # all-labelled steady state (= 1, 1, 1)
    Z = np.array([z_inf - expm(A * t) @ z_inf for t in t_eval])
    a, b, c = Z.T
    S = (np.outer(tc * (1 - b), E12) + np.outer(tc * b, E13))[:, ACTIVE]
    return {"steady": st, "a": a, "b": b, "c": c, "S": S,
            "fluxes_mol_s": {"A1f": A1f, "A1r": A1r, "A3f": A3f, "A3r": A3r},
            "inventory_ratio_COstar_to_gasCO": ns / NCO}


def draws():
    rng = np.random.default_rng(20260611)
    rng.standard_normal((9, 3)); rng.standard_normal((10, 3))     # E2, E4 blocks
    return rng.standard_normal((10, int(ACTIVE.sum())))


def main():
    lA, Ea = C.truth_params(T)
    r = switch(lA, Ea)
    st, b, S = r["steady"], r["b"], r["S"]
    wash = 1 - np.exp(-T_ISO / C.TAU_RES)
    S_wash = (np.outer(st.theta[1] * (1 - wash), E12) + np.outer(st.theta[1] * wash, E13))[:, ACTIVE]
    cx = json.load(open(ROOT / "frozen" / "circx-e8" / "signal-comparison.json"))
    assert np.allclose(cx["sampling_time_s"], T_ISO)
    z = draws()
    raw = S + SIG * z
    out = {
        "units": {"V_mL": 12.5, "Q_actual_mL_min": 60.0, "Q_m3_s": C.Q_CSTR, "T_K": T, "P_bar": 1.0,
                  "F_in_umol_s": st.F_in * 1e6, "tau_res_s": C.TAU_RES, "W_cat_g": W_CAT,
                  "sites_umol": C.RHOA * W_CAT / C.N_A * 1e6, "absorbance": "AU", "time": "s"},
        "steady_state": {"y": st.y.tolist(), "theta": st.theta.tolist(), "F_out_umol_s": st.F_out * 1e6,
                         "residual": st.residual, "TOF_per_s": r["fluxes_mol_s"]["A3f"] / (C.RHOA * W_CAT / C.N_A)},
        "fluxes_mol_s": r["fluxes_mol_s"],
        "inventory_ratio_COstar_to_gasCO": r["inventory_ratio_COstar_to_gasCO"],
        "t_s": T_ISO.tolist(), "gas_CO_label": r["a"].tolist(), "surface_COstar_label": b.tolist(),
        "gas_CO2_label": r["c"].tolist(), "ideal_washout": wash.tolist(),
        "absorbance_18x10": S.tolist(),
        "max_abs_surface_label_diff_vs_circx": float(np.max(np.abs(b - np.array(cx["physical_surface_label"])))),
        "max_abs_washout_diff_vs_circx": float(np.max(np.abs(wash - np.array(cx["ideal_washout"])))),
        "physical_vs_washout_max_absorbance_sigma": float(np.max(np.abs(S - S_wash)) / SIG),
        "physical_vs_washout_total_whitened_distance": float(np.sqrt(np.sum(((S - S_wash) / SIG) ** 2))),
        "n_clipped": int((raw < 0).sum()),
        "y_meas_physical": np.maximum(raw, 0).tolist(),
    }
    json.dump(out, open(ROOT / "results" / "e8_switch_v3.json", "w"), indent=1)
    for k in ("max_abs_surface_label_diff_vs_circx", "max_abs_washout_diff_vs_circx",
              "physical_vs_washout_max_absorbance_sigma", "physical_vs_washout_total_whitened_distance",
              "n_clipped", "inventory_ratio_COstar_to_gasCO"):
        print(k, out[k])
    print("steady y", st.y, "theta", st.theta, "surface label", np.round(b, 6))


if __name__ == "__main__":
    main()
