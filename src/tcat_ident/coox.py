"""CO-oxidation forward models for the identifiability paper, on tcat-kinetics.

Every rate comes from ``tcat_kinetics.integrate.compile_rhs`` on the
``co-ox-3step-lh`` model-spec (the mass-action body every TCAT fit integrates).
Reactors:

* ``pfr``      steady PFR, surface at pseudo-steady state, integrated in W as a
               singular perturbation (dtheta/dW = (dtheta/dt)/eps) with scipy
               Radau and a JAX Jacobian. The inlet surface is chosen physically,
               by marching the clean surface to steady state under the feed.
               This is the scheme of the CIRCX 500 K reference
               (``frozen/tcat_500K_truth.json``), generalised to any T and grid.
* ``cstr_ss``  physically consistent CSTR steady state (constant P and V,
               gas holdup in mol, outflow adjusts to the mole change), reached
               by integrating the transient from a clean catalyst, then
               Newton-polished.
* ``harrick``  differential cell (gas = feed) composition ladder; each rung
               starts from the previous rung's surface and is integrated in
               real time to steady state (the physical version of a
               warm-started sweep), then Newton-polished.

Conventions follow the archived rxnlab driver (``refit_coox_v2.py``):
P = 1 bar (mole-fraction basis = bar basis), F_total 1e-4 mol/s, feed CO:O2 1:1,
rhoa 1e18 sites/g, N_A 6.022e23, k_r = k_f exp(dE / kB T) with fixed dE.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

from tcat_kinetics import integrate as tki  # noqa: E402
from tcat_kinetics.mechanism import from_document  # noqa: E402

KB_EV = 8.617333262e-5          # eV/K (rxnlab KB_EV_PER_K)
H_EV_S = 4.135667696e-15        # eV s
R_GAS = 8.314462618             # J/mol/K
N_A = 6.022e23                  # Gabriel's value, kept for comparability
RHOA = 1e18                     # sites / g
RHOA_MOL = RHOA / N_A
P_BAR = 1.0
F_TOTAL = 1e-4                  # mol/s, PFR
DE = np.array([-0.223, -1.288, -1.576])
EA_TRUE = np.array([0.0, 0.981, 0.75])
Y_FEED = np.array([0.5, 0.5, 0.0])
SPEC = Path(__file__).resolve().parents[2] / "specs" / "model-spec-co-ox-3step-lh.json"

# CSTR cell (paper Appendix: V 12.5 mL, Q 60 mL/min, tau 12.5 s)
V_CSTR = 12.5e-6                # m3
Q_CSTR = 1e-6                   # m3/s at reactor conditions
TAU_RES = V_CSTR / Q_CSTR
RELAX_WALL_S = 60.0              # wall-clock guard on one surface relaxation (normally < 0.1 s)


class ForwardFailure(RuntimeError):
    """The forward integration failed at this parameter point."""


def eyring(T: float) -> float:
    return float(np.log(KB_EV * T / H_EV_S))


def truth_params(T: float):
    """Generating truth at temperature T: ln A = ln(kB T / h), Ea = EA_TRUE."""
    return np.full(3, eyring(T)), EA_TRUE.copy()


@lru_cache(maxsize=1)
def _model():
    mech = from_document(json.load(open(SPEC)))
    assert mech.gas == ("CO", "O2", "CO2") and mech.adsorbates == ("CO*", "O*")
    dtheta_dt, rates = tki.compile_rhs(mech)
    coeff = jnp.asarray(np.stack([tki._production_coefficients(mech, g) for g in mech.gas]))
    order = {n: i for i, n in enumerate(mech.constant_names)}
    return mech, dtheta_dt, rates, coeff, order


def rate_constants(logA, Ea, T):
    """Natural-log forward/reverse constants -> k vector in the spec's order."""
    mech, _, _, _, order = _model()
    logA, Ea = np.asarray(logA, float), np.asarray(Ea, float)
    lkf = logA - Ea / (KB_EV * T)
    lkr = lkf + DE / (KB_EV * T)
    named = {"k1": lkf[0], "k_1": lkr[0], "k2": lkf[1], "k_2": lkr[1], "k3": lkf[2], "k_3": lkr[2]}
    k = np.empty(len(order))
    for n, i in order.items():
        k[i] = np.exp(named[n])
    return jnp.asarray(k)


# ---------------------------------------------------------------- surface roots
@lru_cache(maxsize=1)
def _jitted():
    _, dtheta_dt, rates, coeff, _ = _model()
    f = jax.jit(lambda th, y, k: dtheta_dt(th, y, k))
    J = jax.jit(jax.jacfwd(lambda th, y, k: dtheta_dt(th, y, k)))

    def _newton_body(_, c):
        th, y, k = c
        step = jnp.linalg.solve(J(th, y, k), -f(th, y, k))
        lam = 1.0
        for _h in range(40):
            cand = th + lam * step
            bad = jnp.any(cand <= 0) | (jnp.sum(cand) >= 1.0)
            lam = jnp.where(bad, lam * 0.5, lam)
        return th + lam * step, y, k

    newton = jax.jit(lambda th, y, k: jax.lax.fori_loop(0, 60, _newton_body, (th, y, k))[0])
    r = jax.jit(lambda th, y, k: rates(th, y, k))
    return f, J, newton, r


def relax_surface(k, y, theta0, t_end=None):
    """Integrate dtheta/dt at fixed gas y from theta0 to steady state (real time).

    Uses scipy Radau in log-time chunks until |dtheta/dt| is negligible against
    the gross adsorption flux, then Newton-polishes. Returns (theta, residual).
    """
    f, J, newton, _ = _jitted()
    y = jnp.asarray(y)
    th = np.asarray(theta0, float)
    rhs = lambda t, z: np.asarray(f(jnp.asarray(z), y, k))
    jac = lambda t, z: np.asarray(J(jnp.asarray(z), y, k))
    t_end = t_end or 1e4
    import time as _time
    deadline = _time.time() + RELAX_WALL_S

    def rhs_guarded(t, z):   # guard: a pathological trial point must fail, not hang the fit
        if _time.time() > deadline:
            raise ForwardFailure(f"surface relaxation exceeded {RELAX_WALL_S} s wall clock")
        return rhs(t, z)

    for at in (1e-16, 1e-12):
        sol = solve_ivp(rhs_guarded, (0.0, t_end), th, method="Radau", rtol=1e-10, atol=at, jac=jac)
        if sol.success:
            break
    if not sol.success:
        raise ForwardFailure(sol.message)
    th = np.asarray(newton(jnp.asarray(sol.y[:, -1]), y, k))
    res = float(jnp.max(jnp.abs(f(jnp.asarray(th), y, k))))
    return th, res


def clean_surface():
    return np.array([1e-12, 1e-12])


@lru_cache(maxsize=1)
def _pfr_rhs():
    _, dtheta_dt, rates, coeff, _ = _model()

    def g(z, k, eps):
        F, th = z[:3], z[3:]
        y = F / jnp.sum(F) * P_BAR
        r = rates(th, y, k)
        return jnp.concatenate([RHOA_MOL * coeff @ r, dtheta_dt(th, y, k) / eps])

    return jax.jit(g), jax.jit(jax.jacfwd(g))


# ---------------------------------------------------------------- PFR
def pfr(logA, Ea, T, W_grid, eps=1e-8, atol_gas=1e-30, return_surface=False, feed=None):
    """Outlet mole fractions [CO, O2, CO2] at each loading in W_grid (g)."""
    _, dtheta_dt, rates, coeff, _ = _model()
    k = rate_constants(logA, Ea, T)
    y_feed = Y_FEED if feed is None else np.asarray(feed, float)
    th0, _ = relax_surface(k, y_feed * P_BAR, clean_surface())

    g_jit, jac = _pfr_rhs()
    eps_j = jnp.asarray(eps)
    W_grid = np.asarray(W_grid, float)
    W_eval = np.union1d([0.0], W_grid)
    z0 = np.concatenate([y_feed * F_TOTAL, th0])
    sol = None
    for ag, rt in ((atol_gas, 1e-10), (1e-20, 1e-9), (1e-14, 1e-8)):   # trace-gas tolerance relaxes only on failure
        sol = solve_ivp(lambda W, z: np.asarray(g_jit(jnp.asarray(z), k, eps_j)), (0.0, float(W_eval[-1])), z0,
                        method="Radau", t_eval=W_eval, rtol=rt, atol=[ag] * 3 + [1e-14] * 2,
                        jac=lambda W, z: np.asarray(jac(jnp.asarray(z), k, eps_j)))
        if sol.success:
            break
    if not sol.success:
        raise ForwardFailure(sol.message)
    idx = np.searchsorted(W_eval, W_grid)
    F = sol.y[:3, idx].T
    y = F / F.sum(axis=1, keepdims=True)
    if return_surface:
        th = sol.y[3:, idx].T
        return y, np.column_stack([1 - th.sum(1), th])
    return y


# ---------------------------------------------------------------- CSTR
@dataclass
class CSTRState:
    y: np.ndarray          # outlet mole fractions [CO, O2, CO2]
    theta: np.ndarray      # [vacancy, CO*, O*]
    F_in: float            # mol/s
    F_out: float           # mol/s
    residual: float


def cstr_ss(logA, Ea, T, W_cat, t_mult=40.0):
    """Physically consistent CSTR steady state (constant P, V; Q at reactor T).

    Holdup N = P V / (R T) mol; inflow F_in = P Q / (R T). Balances:
        N dy_j/dt = F_in (y_in,j - y_j) + G_j - y_j sum(G),  G = rhoa W/N_A * coeff @ r
        dtheta/dt = surface balance at the CSTR gas composition.
    Integrated from the inlet gas over a clean catalyst for t_mult * tau_res,
    then polished as an algebraic steady state.
    """
    _, dtheta_dt, rates, coeff, _ = _model()
    k = rate_constants(logA, Ea, T)
    N = 1e5 * P_BAR * V_CSTR / (R_GAS * T)
    F_in = 1e5 * P_BAR * Q_CSTR / (R_GAS * T)
    cat = RHOA * W_cat / N_A
    y_in = jnp.asarray(Y_FEED)

    def rhs(z):
        y, th = z[:3], z[3:]
        r = rates(th, y * P_BAR, k)
        G = cat * coeff @ r
        dy = (F_in * (y_in - y) + G - y * jnp.sum(G)) / N
        return jnp.concatenate([dy, dtheta_dt(th, y * P_BAR, k)])

    rhs_j = jax.jit(rhs)
    jac_j = jax.jit(jax.jacfwd(rhs))
    z0 = np.concatenate([Y_FEED, clean_surface()])
    sol = solve_ivp(lambda t, z: np.asarray(rhs_j(jnp.asarray(z))), (0.0, t_mult * TAU_RES), z0,
                    method="Radau", rtol=1e-10, atol=1e-16, jac=lambda t, z: np.asarray(jac_j(jnp.asarray(z))))
    assert sol.success, sol.message
    z = jnp.asarray(sol.y[:, -1])
    for _ in range(30):   # Newton polish on the full steady state (y sums are preserved by the balance)
        step = jnp.linalg.solve(jac_j(z), -rhs_j(z))
        z = z + step
    res = float(jnp.max(jnp.abs(rhs_j(z)) / jnp.maximum(jnp.abs(z), 1e-30)))
    y, th = np.asarray(z[:3]), np.asarray(z[3:])
    r = np.asarray(rates(jnp.asarray(th), jnp.asarray(y) * P_BAR, k))
    G = cat * np.asarray(coeff) @ r
    return CSTRState(y=y, theta=np.r_[1 - th.sum(), th], F_in=F_in, F_out=F_in + G.sum(), residual=res)


def cstr_transient(logA, Ea, T, W_cat, t_samples):
    """CSTR gas/surface at given times after start-up from a clean catalyst."""
    _, dtheta_dt, rates, coeff, _ = _model()
    k = rate_constants(logA, Ea, T)
    N = 1e5 * P_BAR * V_CSTR / (R_GAS * T)
    F_in = 1e5 * P_BAR * Q_CSTR / (R_GAS * T)
    cat = RHOA * W_cat / N_A
    y_in = jnp.asarray(Y_FEED)

    def rhs(z):
        y, th = z[:3], z[3:]
        r = rates(th, y * P_BAR, k)
        G = cat * coeff @ r
        dy = (F_in * (y_in - y) + G - y * jnp.sum(G)) / N
        return jnp.concatenate([dy, dtheta_dt(th, y * P_BAR, k)])

    rhs_j, jac_j = jax.jit(rhs), jax.jit(jax.jacfwd(rhs))
    t_samples = np.asarray(t_samples, float)
    sol = solve_ivp(lambda t, z: np.asarray(rhs_j(jnp.asarray(z))), (0.0, float(t_samples.max())),
                    np.concatenate([Y_FEED, clean_surface()]), method="Radau", t_eval=t_samples,
                    rtol=1e-10, atol=1e-16, jac=lambda t, z: np.asarray(jac_j(jnp.asarray(z))))
    assert sol.success, sol.message
    y, th = sol.y[:3].T, sol.y[3:].T
    return y, np.column_stack([1 - th.sum(1), th])


# ---------------------------------------------------------------- Harrick ladder
def harrick(logA, Ea, T, y_co_ladder, theta_start=None):
    """Surface coverages [vac, CO*, O*] along an ascending CO ladder (gas = feed, CO/O2 only)."""
    k = rate_constants(logA, Ea, T)
    th = clean_surface() if theta_start is None else np.asarray(theta_start)
    out, res = [], []
    for yco in np.asarray(y_co_ladder, float):
        y = np.array([yco, 1.0 - yco, 0.0]) * P_BAR
        th, r = relax_surface(k, y, th)
        out.append(np.r_[1 - th.sum(), th])
        res.append(r)
    return np.array(out), np.array(res)


def cstr_ss_fixed_point(logA, Ea, T, W_cat, tol=1e-13, max_iter=500):
    """CSTR steady state by fixed point on the outlet composition (same balances as cstr_ss).

    y <- (F_in y_in + G(y)) / (F_in + sum G(y)), with the surface at its root for y (Newton, warm
    started; the first root from time relaxation of the clean surface under the feed). Converges
    when the bed is far from complete conversion, as in E8; cstr_ss (transient) is the reference.
    """
    _, _, rates, coeff, _ = _model()
    _, _, newton, _ = _jitted()
    f = _jitted()[0]
    k = rate_constants(logA, Ea, T)
    F_in = 1e5 * P_BAR * Q_CSTR / (R_GAS * T)
    cat = RHOA * W_cat / N_A
    y = Y_FEED.copy()
    th, _ = relax_surface(k, y * P_BAR, clean_surface())
    for it in range(max_iter):
        th = np.asarray(newton(jnp.asarray(th), jnp.asarray(y * P_BAR), k))
        G = cat * _r3(th, y, k) * NU_GAS          # stoichiometric at the surface root (no cancellation)
        y_new = (F_in * Y_FEED + G) / (F_in + G.sum())
        if np.max(np.abs(y_new - y)) < tol:
            y = y_new
            break
        y = y_new
    else:
        raise ForwardFailure("CSTR fixed point did not converge")
    th = np.asarray(newton(jnp.asarray(th), jnp.asarray(y * P_BAR), k))
    G = cat * _r3(th, y, k) * NU_GAS
    res = float(np.max(np.abs(np.asarray(f(jnp.asarray(th), jnp.asarray(y * P_BAR), k)))))
    return CSTRState(y=y, theta=np.r_[1 - th.sum(), th], F_in=F_in, F_out=F_in + G.sum(), residual=res)


NU_GAS = np.array([-1.0, -0.5, 1.0])


def _r3(th, y, k):
    """Net rate of R3 (CO* + O* -> CO2 + 2*) per site, mass action at activities y*P (bar)."""
    o = _model()[4]
    k = np.asarray(k)
    tv = 1.0 - float(np.sum(th))
    return k[o["k3"]] * th[0] * th[1] - k[o["k_3"]] * y[2] * P_BAR * tv ** 2
