"""Seven-step RWGS on Rh(211), reconciled (v2) thermochemistry: PFR forward.

Mechanism, energies and conventions are those of rxnlab ``CorrectedHomotopyForward``
(``rwgs_rh_data.json``, ``rwgs_L4_definitive.json``, ``rwgs_thermo_correction_v2.json``):
  ln k_f = ln A - Ea / kBT;  ln k_r = ln k_f + (dE - T dS) / kBT
  two site types, *_h (H) and *_s (everything else), with capacities fixed at 0.5 / 0.5 of a
  site by default (mechanism()["targets"]; FINDINGS §4); P = 10 bar, F_total 1e-6 mol/s, CO2:H2 1:1.
Root selection follows the archive (lambda = 0 root from the CO*-rich guess, homotopy in lambda
to the reconciled thermochemistry, then continuation along the bed).

Changed (numerical method): the mechanism has a single cycle, so the PFR is one ODE in the
reaction extent xi, dxi/dW = rhoa/N_A * phi(xi), where phi is the cycle rate at the
pseudo-steady surface. It is integrated by implicit Radau (5th order, rtol 1e-11; the extent ODE is stiff near equilibrium) instead of the archived capped explicit Euler stepper. phi is extracted from the
net rates by the archive's noise-weighted least squares onto the cycle vector, so the
quasi-equilibrated adsorption steps (gross/net ~ 1e15) carry no weight.

Rates: every forward and reverse step rate comes from
``tcat_kinetics.integrate.compile_multisite_rates`` on the two-site specification ``specs/model-spec-rwgs-two-site-rh211.json`` (schema 0.10.0,
``mechanism.site_pairs``): *h a hydrogen reservoir, *s every other adsorbate, an even split and
random-mixing pair fractions (c = 0.25 for every ordered pair; PI decision 2026-12-08). Random
mixing makes those rates exactly plain mass action on coverages per total site, the convention
of the archived calculation (tests/test_rwgs_kernel.py holds the two equal). The rate constants
are passed in per temperature (``logk``); the steady-state Newton, the continuation, the
relaxation and the PFR below stay in the campaign, since tcat-kinetics has no multi-site
steady-state solver or bed.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402
from tcat_kinetics import integrate as tki  # noqa: E402
from tcat_kinetics.mechanism import from_document  # noqa: E402

KB = 8.617333262e-5
N_A = 6.022e23
EPS64 = np.finfo(float).eps
FROZEN = Path(__file__).resolve().parents[2] / "frozen"
SPEC = Path(__file__).resolve().parents[2] / "specs" / "model-spec-rwgs-two-site-rh211.json"
THETA_GUESS = np.array([0.02, 0.10, 0.01, 0.005, 0.85, 0.005, 0.005, 0.005])
# Site capacities. The archive never fixes them: each call of its lambda = 0 pssh_xl_fast root
# re-normalises the per-site sums from the gas state and temperature, so the archived truth has a
# state-dependent site density (inferred *_s capacity 0.53 -> 0.71 from 700 to 800 K at the feed;
# the stored 650 K mid-bed root has 0.50 / 0.50). Here they are fixed once: total sites = rhoa,
# split evenly between the two site types (the 650 K archived root's normalisation).
SITE_CAPACITY = {"h": 0.5, "s": 0.5}


class ForwardFailure(RuntimeError):
    pass


@lru_cache(maxsize=1)
def mechanism():
    d = json.load(open(FROZEN / "rwgs_rh_data.json"))
    L4 = json.load(open(FROZEN / "rwgs_L4_definitive.json"))
    corr = json.load(open(FROZEN / "rwgs_thermo_correction_v2.json"))
    m = d["mechanism"]
    M = np.asarray(m["M_interleaved"], float)[:, 0::2]
    nobs = m["nobs"]
    surf = m["species"][nobs:]
    masks = {}
    for i, s in enumerate(surf):
        masks.setdefault(s.rsplit("_", 1)[-1], []).append(i)
    _, sv, Vt = np.linalg.svd(M[nobs:])
    v = Vt[-1] / np.max(np.abs(Vt[-1]))
    if (M[:nobs] @ v)[0] > 0:
        v = -v
    assert np.max(np.abs(M[nobs:] @ v)) < 1e-12 and np.sum(sv < 1e-10) + (M.shape[1] - len(sv)) == 1
    return {
        "species": m["species"], "nobs": nobs, "M": M, "Mg": M[:nobs], "Ms": M[nobs:],
        "REACT": np.where(M < 0, -M, 0.0), "PROD": np.where(M > 0, M, 0.0),
        "logA": np.asarray(L4["logA_true"], float), "Ea": np.asarray(L4["Ea_fwd_true_eV"], float),
        "dE0": np.asarray(m["dE_eV"], float), "dE": np.asarray(corr["dE_reconciled_eV"], float),
        "dS": np.asarray(corr["dS_eV_per_K"], float), "masks": {k: np.array(i) for k, i in masks.items()},
        "targets": dict(SITE_CAPACITY),
        "v": v, "gas_stoich": M[:nobs] @ v,
        "P_bar": d["conditions"]["P_Pa"] / 1e5, "rhoa_mol": d["conditions"]["rhoa"] / N_A,
        "F_total": d["conditions"]["F_total"],
    }


def logk(logA, Ea, T, lam=1.0):
    mk = mechanism()
    lf = np.asarray(logA) - np.asarray(Ea) / (KB * T)
    dE = mk["dE0"] + lam * (mk["dE"] - mk["dE0"])
    lr = lf + (dE - T * lam * mk["dS"]) / (KB * T)
    return lf, lr


@lru_cache(maxsize=1)
def _kernels():
    """``(net_rates, resid, jac)``: the step rates from tcat-kinetics on the two-site specification.

    The state is this module's: u = log x over all surface species, vacancies included, x a
    fraction of total sites. tcat-kinetics reads each adsorbate and each vacancy as a fraction
    of its own site type, so x is handed over as x / S_a, S_a the sum of x over type a, and every
    rate is multiplied back by S_a / f_a for each site it occupies. The vacancies are SUPPLIED
    from u (``compile_multisite_rates``), not taken as 1 minus the coverages: the lambda = 0
    relaxation runs at *_s vacancy fractions near 3e-6, where that remainder would keep about
    five significant digits against gross/net ratios up to 1e10. With random-mixing pair fractions (c_ab = f_a f_b) this returns k * prod(x) exactly
    for any u, on or off the capacity constraint and whatever mechanism()["targets"] holds: the
    relaxation starts from the un-normalised THETA_GUESS (per-site sums 0.12 / 0.875, conserved
    along it) and the CIRCX comparison sets other capacities, and both stay as they were. On the
    constraint S_a / f_a = 1 to rounding.
    """
    mk = mechanism()
    nobs = mk["nobs"]
    mech = from_document(json.loads(SPEC.read_text(encoding="utf-8")))
    surf = list(mk["species"][nobs:])
    camp = lambda name: name.replace("*s", "*_s").replace("*h", "*_h")
    assert [g + "_g" for g in mech.gas] == list(mk["species"][:nobs]), mech.gas
    sites = mech.multisite["sites"]                                   # ("*s", "*h")
    f = np.asarray(mech.multisite["fractions"], float)
    pairs = mech.multisite["pairs"]
    assert all(abs(pairs.get((a, b), 0.0) - f[i] * f[j]) < 1e-15
               for i, a in enumerate(sites) for j, b in enumerate(sites)), pairs   # random mixing
    members = [np.asarray(mk["masks"][w.lstrip("*")]) for w in sites]  # surface indices of each type
    ads = np.array([surf.index(camp(a)) for a in mech.adsorbates])
    ads_site = np.asarray(mech.multisite["adsorbate_site"], int)
    vac = np.array([surf.index(camp(w)) for w in sites])
    # The specification's steps are the archived stoichiometry, step for step.
    assert len(mech.steps) == mk["M"].shape[1]
    for j, step in enumerate(mech.steps):
        for side, counts, vacant, gas in (("REACT", step["reactants"], step["vacancies_left"], step["gas_reactant"]),
                                          ("PROD", step["products"], step["vacancies_right"], step["gas_product"])):
            col = np.zeros(len(mk["species"]))
            for i, n in counts.items():
                col[nobs + ads[i]] += n
            for w, n in vacant.items():
                col[nobs + vac[w]] += n
            if gas is not None:
                col[mech.gas.index(gas)] += 1
            assert np.array_equal(col, mk[side][:, j]), (j, side)
    n_on = np.array([[step["site_placement"].count(w) for w in sites] for step in mech.steps], float)
    fwd_slots = np.array([s["forward_index"] for s in mech.steps])
    rev_slots = np.array([s["reverse_index"] for s in mech.steps])
    n_slots = mech.n_slots
    _, directional_at = tki.compile_multisite_rates(mech)
    Ms = jnp.asarray(mk["Ms"])

    def net_rates(u, lf, lr, p):
        """Net and gross rate of each step (per total site) at log coverages u and gas p (bar;
        a zero pressure is floored at 1e-300, as in the archive)."""
        x = jnp.exp(u)
        S = jnp.stack([jnp.sum(x[m]) for m in members])
        theta = x[ads] / S[ads_site]
        vacancies = x[vac] / S
        scale = jnp.prod((S / f) ** n_on, axis=1)
        y = jnp.maximum(p, 1e-300)
        k = jnp.zeros(n_slots).at[fwd_slots].set(jnp.exp(lf)).at[rev_slots].set(jnp.exp(lr))
        fwd, rev = directional_at(theta, vacancies, y, k)
        fwd, rev = scale * fwd, scale * rev
        return fwd - rev, fwd + rev

    def resid(u, lf, lr, p):
        net, gross = net_rates(u, lf, lr, p)
        return Ms @ net, gross

    jac = jax.jit(jax.jacfwd(lambda u, lf, lr, p: resid(u, lf, lr, p)[0]))
    return jax.jit(net_rates), jax.jit(resid), jac


def _renorm(u, mk):
    th = np.exp(u)
    for k, idx in mk["masks"].items():
        u[idx] += np.log(mk["targets"][k] / th[idx].sum())
    return u


def surface_root(lf, lr, p, theta0, tol=1e-10, max_iter=100):
    """Log-coverage Newton with per-site capacity rows (archived newton_expm1 scheme)."""
    mk = mechanism()
    net_rates, resid, jac = _kernels()
    lf, lr, p = jnp.asarray(lf), jnp.asarray(lr), jnp.asarray(p)
    Ms_abs = np.abs(mk["Ms"])
    u = _renorm(np.log(np.clip(np.asarray(theta0, float), 1e-150, None)), mk)

    def metric(u_):
        g, gross = resid(jnp.asarray(u_), lf, lr, p)
        g, gross = np.asarray(g), np.asarray(gross)
        sc = Ms_abs @ gross + 1.0
        return g, sc, float(np.max(np.abs(g) / sc))

    g, sc, phi = metric(u)
    for _ in range(max_iter):
        if phi < tol:
            break
        J = np.asarray(jac(jnp.asarray(u), lf, lr, p)) / sc[:, None]
        th = np.exp(u)
        rows, rhs = [J], [-g / sc]
        for k, idx in mk["masks"].items():
            row = np.zeros_like(u); row[idx] = th[idx] / mk["targets"][k]
            rows.append(row[None]); rhs.append(np.array([(mk["targets"][k] - th[idx].sum()) / mk["targets"][k]]))
        du = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=1e-14)[0]
        n = np.max(np.abs(du))
        if n > 5.0:
            du *= 5.0 / n
        a, ok = 1.0, False
        for _ in range(40):
            ut = _renorm(np.maximum(u + a * du, -700.0), mk)
            g2, sc2, phi2 = metric(ut)
            if phi2 < phi * (1 - 1e-4 * a) or phi2 < tol:
                u, g, sc, phi, ok = ut, g2, sc2, phi2, True
                break
            a *= 0.5
        if not ok:
            break
    net, gross = net_rates(jnp.asarray(u), lf, lr, p)
    return np.exp(u), phi, np.asarray(net), np.asarray(gross)


def continue_root(lf, lr, p0, p1, theta0, tiny=1e-40):
    """Track the root from gas p0 to p1, geometrically in each partial pressure (zeros start at tiny*p1)."""
    a = np.maximum(np.asarray(p0, float), tiny * np.maximum(np.asarray(p1, float), 1e-300))
    b = np.maximum(np.asarray(p1, float), 1e-300)
    th, s, ds = np.asarray(theta0), 0.0, 0.05
    t, phi, net, gross = surface_root(lf, lr, a, th)
    th = t if phi < 1e-9 else th
    while s < 1.0:
        st = min(1.0, s + ds)
        pt = a * (b / a) ** st
        t, phi, net, gross = surface_root(lf, lr, pt, th)
        if phi < 1e-9:
            s, th, ds = st, t, min(ds * 1.5, 0.2)
        else:
            ds *= 0.5
            if ds < 1e-6:   # last resort: relax the surface in time at the target gas, then polish
                try:
                    t0 = relax_k(lf, lr, b, th)
                except ForwardFailure:
                    raise ForwardFailure(f"pressure continuation stalled at s={s:.4f}")
                t, phi, net, gross = surface_root(lf, lr, b, t0)
                if phi < 1e-9:
                    return t, phi, net, gross
                raise ForwardFailure(f"pressure continuation stalled at s={s:.4f}; relaxation phi={phi:.1e}")
    return th, phi, net, gross


def cycle_rate(net, gross):
    """Noise-weighted LS of net ~ v * c (archived extract_flux, nullity 1)."""
    mk = mechanism()
    w = 1.0 / (gross * EPS64 * 64.0 + 1e-300)
    v = mk["v"]
    return float(np.sum(w * v * net * w) / np.sum((w * v) ** 2))


def relax(logA, Ea, T, p, theta0, lam=1.0, t_end=1e6):
    """Integrate the surface balances in time (log coverages) at fixed gas p; site sums conserved."""
    return relax_k(*logk(logA, Ea, T, lam), p, theta0, t_end)


RELAX_MAX_RHS = 3_000_000   # rhs-call cap: typical relaxations need ~5k; a stiff basin near Ea_R5 = 0.94 eV (penalized)
                            # needs ~1.1M at 700 K. Replaces a 60 s wall-clock guard (until 2026-12-04) whose outcome
                            # depended on machine load, so the same vector could pass or fail between runs.


def relax_k(lf, lr, p, theta0, t_end=1e6, max_rhs=None):
    """Integrate the surface balances in time (log coverages) at fixed gas p; site sums conserved.
    Kernels are compiled once (lf, lr, p are arguments); a deterministic rhs-call cap turns a stall into ForwardFailure."""
    cap = RELAX_MAX_RHS if max_rhs is None else max_rhs
    f, J = _relax_kernels()
    lf, lr, pj = jnp.asarray(lf), jnp.asarray(lr), jnp.asarray(p)
    ncall = [0]

    def rhs(t, u):
        ncall[0] += 1
        if ncall[0] > cap:
            raise ForwardFailure(f"surface relaxation exceeded {cap} rhs calls")
        return np.asarray(f(jnp.asarray(u), lf, lr, pj))

    sol = solve_ivp(rhs, (0.0, t_end), np.log(np.asarray(theta0, float)), method="Radau", rtol=1e-8, atol=1e-8,
                    jac=lambda t, u: np.asarray(J(jnp.asarray(u), lf, lr, pj)))
    if not sol.success:
        raise ForwardFailure(sol.message)
    return np.exp(sol.y[:, -1])


@lru_cache(maxsize=1)
def _relax_kernels():
    _, resid, _ = _kernels()
    g = lambda u, lf, lr, p: resid(u, lf, lr, p)[0] / jnp.exp(u)
    return jax.jit(g), jax.jit(jax.jacfwd(g))


def feed_root(logA, Ea, T, y_feed):
    """lambda = 0 root from the CO*-rich guess, then homotopy to lambda = 1."""
    mk = mechanism()
    p = np.asarray(y_feed) * mk["P_bar"]
    th, phi, _, _ = surface_root(*logk(logA, Ea, T, 0.0), p, relax(logA, Ea, T, p, THETA_GUESS, lam=0.0))
    if phi > 1e-9:
        raise ForwardFailure(f"lambda=0 root failed phi={phi:.1e}")
    lam, dlam = 0.0, 0.125
    while lam < 1.0:
        lt = min(1.0, lam + dlam)
        th2, phi2, _, _ = surface_root(*logk(logA, Ea, T, lt), p, th)
        if phi2 < 1e-9:
            lam, th, dlam = lt, th2, min(dlam * 1.6, 0.25)
        else:
            dlam *= 0.5
            if dlam < 1e-5:
                raise ForwardFailure(f"homotopy stalled at lambda={lam:.4f}")
    return th


PFR_MAX_RHS = 2_000_000   # rhs-call cap: typical forwards need 2.5k-3.8k, but a stiff penalized start near Ea_R5 = 0.925 eV
                          # needs 548k at 700 K (125 s). A first cap of 50k (2026-12-04 morning) clipped such forwards;
                          # a true stall (the 2026-12-03 23 h run) runs to hundreds of millions of calls.


def pfr(logA, Ea, T, W_grid, y_feed=(0.5, 0.5, 0.0, 0.0), rtol=1e-11, return_surface=False, max_rhs=None):
    """Integrate the extent along the bed. ``max_rhs`` (default PFR_MAX_RHS) caps the number of rhs calls and
    raises ForwardFailure past it, so a trial point where the stiff extent ODE crawls fails deterministically
    instead of hanging (a 2026-12-03 profile refit ran 23 h without finishing a step)."""
    mk = mechanism()
    cap = PFR_MAX_RHS if max_rhs is None else max_rhs
    ncall = [0]
    lf, lr = logk(logA, Ea, T, 1.0)
    y_in = np.asarray(y_feed, float)
    F_in = y_in * mk["F_total"]
    th = [feed_root(logA, Ea, T, y_in)]
    p_prev = [y_in * mk["P_bar"]]
    gs = mk["gas_stoich"]
    xi_max = min(F_in[i] / -gs[i] for i in range(len(gs)) if gs[i] < 0)

    def state(xi):
        xi = min(max(xi, 0.0), xi_max * (1 - 1e-12))   # trial stages may step outside the physical range
        F = F_in + gs * xi
        return F / F.sum()

    def rhs(W, z):
        ncall[0] += 1
        if ncall[0] > cap:
            raise ForwardFailure(f"bed ODE exceeded {cap} rhs calls at W={W:.4g}, T={T}")
        y = state(z[0])
        t, phi, net, gross = surface_root(lf, lr, y * mk["P_bar"], th[0])
        if phi > 1e-9:   # Newton left the basin: continue from the previous root in log gas pressure
            t, phi, net, gross = continue_root(lf, lr, p_prev[0], y * mk["P_bar"], th[0])
        p_prev[0] = y * mk["P_bar"]
        if phi > 1e-9:
            raise ForwardFailure(f"PSSH phi={phi:.1e} at W={W:.4g}, T={T}")
        th[0] = t
        return [mk["rhoa_mol"] * cycle_rate(net, gross)]

    W_grid = np.asarray(W_grid, float)
    # the extent ODE turns stiff as the bed approaches equilibrium: implicit Radau (1-D, FD Jacobian)
    sol = solve_ivp(rhs, (0.0, float(W_grid[-1])), [0.0], method="Radau", t_eval=W_grid,
                    rtol=rtol, atol=1e-6 * rtol * xi_max)
    if not sol.success:
        raise ForwardFailure(sol.message)
    pfr.last_ncall = ncall[0]
    y = np.array([state(x) for x in sol.y[0]])
    if return_surface:
        thetas = []
        for yi in y:
            t, _, _, _ = surface_root(lf, lr, yi * mk["P_bar"], th[0])
            thetas.append(t)
        return y, np.array(thetas)
    return y
