"""The RWGS rates through tcat-kinetics equal the archived hand-coded kernel.

`src/tcat_ident/rwgs.py` evaluates every forward and reverse step rate with
`tcat_kinetics.integrate.compile_rhs` on `specs/model-spec-rwgs-two-site-rh211.json`
(two site types, random-mixing pair fractions). Until 2026-12-08 it carried its own
JAX kernel: plain mass action on coverages per total site, in log space. That kernel
is kept HERE ONLY, as the reference (`_reference_kernels`, verbatim but for its name).

Checked, at every generating temperature (700-800 K) plus 650 K (Table 7) and 750 K at
the CIRCX inlet capacities:
  1. net and gross rates at random states (log-uniform coverages over 30 decades, random
     gas, on and off the capacity constraint), relative to gross and to |net|, and the
     Newton Jacobian;
  2. the same along the states the solvers actually visit: the lambda = 0 relaxation from
     THETA_GUESS (s-vacancy fractions down to ~3e-6) and the lambda = 1 roots along each bed;
  3. the pseudo-steady surface root along each temperature's bed, solved with each kernel.

Run: `python tests/test_rwgs_kernel.py` (prints the worst differences), or pytest.
"""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import rwgs as R  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

TEMPS = [650.0, 700.0, 730.0, 750.0, 780.0, 800.0]
CIRCX_CAPS = {"h": 0.36404, "s": 0.63596}       # frozen/circx/rwgs_750k_mp80.json site_capacity
RATE_RTOL = 1e-12


def _reference_kernels():
    """The campaign's kernel before 2026-12-08 (rwgs._kernels at fff3143)."""
    mk = R.mechanism()
    Rm, P, Ms = jnp.asarray(mk["REACT"]), jnp.asarray(mk["PROD"]), jnp.asarray(mk["Ms"])

    def net_rates(u, lf, lr, p):
        lnx = jnp.concatenate([jnp.log(jnp.maximum(p, 1e-300)), u])
        a, b = lf + Rm.T @ lnx, lr + P.T @ lnx
        big = jnp.maximum(a, b)
        return jnp.exp(big) * (jnp.expm1(a - big) - jnp.expm1(b - big)), jnp.exp(a) + jnp.exp(b)

    def resid(u, lf, lr, p):
        net, gross = net_rates(u, lf, lr, p)
        return Ms @ net, gross

    jac = jax.jit(jax.jacfwd(lambda u, lf, lr, p: resid(u, lf, lr, p)[0]))
    return jax.jit(net_rates), jax.jit(resid), jac


_REF = None


def reference():
    global _REF
    if _REF is None:
        _REF = _reference_kernels()
    return _REF


@contextmanager
def capacities(caps):
    mk = R.mechanism()
    saved = dict(mk["targets"])
    mk["targets"] = dict(caps)
    try:
        yield
    finally:
        mk["targets"] = saved


@contextmanager
def reference_kernel():
    """Run rwgs' solvers on the reference kernel (the relaxation is left on the new one)."""
    saved = R._kernels
    R._kernels = reference
    try:
        yield
    finally:
        R._kernels = saved


def random_states(rng, n, caps):
    """Log coverages (fractions of total sites; half the sites sum to their capacity, half do not) and gas (bar)."""
    mk = R.mechanism()
    nsurf = len(mk["species"]) - mk["nobs"]
    out = []
    for _ in range(n):
        x = np.empty(nsurf)
        for k, idx in mk["masks"].items():
            w = 10.0 ** rng.uniform(-30, 0, len(idx))
            x[idx] = caps[k] * w / w.sum() * (1.0 if rng.random() < 0.5 else rng.uniform(0.2, 2.0))
        p = mk["P_bar"] * rng.dirichlet(np.ones(mk["nobs"]))
        if rng.random() < 0.2:                       # the feed has no CO and no H2O
            p[rng.choice(mk["nobs"], 2, replace=False)] = 0.0
        out.append((np.log(x), p))
    return out


def constants(rng, T):
    """The generating constants, and constants perturbed as a fit would (+-1 in ln A, +-0.2 eV)."""
    mk = R.mechanism()
    yield R.logk(mk["logA"], mk["Ea"], T)
    for _ in range(3):
        yield R.logk(mk["logA"] + rng.uniform(-1, 1, 7), np.maximum(mk["Ea"] + rng.uniform(-0.2, 0.2, 7), 0.0), T)


def rate_differences(n_states=200, seed=20261208):
    """Worst relative differences of the rates and the tangent Jacobian, new vs reference."""
    rng = np.random.default_rng(seed)
    ref_net, _, ref_jac = reference()
    worst = {"net_rel": 0.0, "net_rel_gross": 0.0, "gross_rel": 0.0, "jac_rel": 0.0, "n": 0}
    for caps, temps in ((R.SITE_CAPACITY, TEMPS), (CIRCX_CAPS, [750.0])):
        with capacities(caps):
            new_net, _, new_jac = R._kernels()
            for T in temps:
                for lf, lr in constants(rng, T):
                    lf, lr = jnp.asarray(lf), jnp.asarray(lr)
                    for u, p in random_states(rng, n_states // 4, caps):
                        u, p = jnp.asarray(u), jnp.asarray(p)
                        n0, g0 = (np.asarray(a) for a in ref_net(u, lf, lr, p))
                        n1, g1 = (np.asarray(a) for a in new_net(u, lf, lr, p))
                        live = g0 > 1e-280                     # below this both are subnormal noise
                        worst["net_rel"] = max(worst["net_rel"], float(np.max(
                            (np.abs(n1 - n0) / np.maximum(np.abs(n0), 1e-300))[live], initial=0.0)))
                        worst["net_rel_gross"] = max(worst["net_rel_gross"], float(np.max(
                            (np.abs(n1 - n0) / g0)[live], initial=0.0)))
                        worst["gross_rel"] = max(worst["gross_rel"], float(np.max(
                            (np.abs(g1 - g0) / g0)[live], initial=0.0)))
                        J0 = np.asarray(ref_jac(u, lf, lr, p))
                        J1 = np.asarray(new_jac(u, lf, lr, p))
                        scale = np.max(np.abs(J0), axis=1, keepdims=True) + 1e-300
                        worst["jac_rel"] = max(worst["jac_rel"], float(np.max(np.abs(J1 - J0) / scale)))
                        worst["n"] += 1
    return worst


def _compare(ref_net, new_net, u, lf, lr, p, worst):
    n0, g0 = (np.asarray(a) for a in ref_net(jnp.asarray(u), lf, lr, jnp.asarray(p)))
    n1, g1 = (np.asarray(a) for a in new_net(jnp.asarray(u), lf, lr, jnp.asarray(p)))
    live = g0 > 1e-280
    worst["net_rel_gross"] = max(worst["net_rel_gross"], float(np.max((np.abs(n1 - n0) / g0)[live])))
    worst["gross_rel"] = max(worst["gross_rel"], float(np.max((np.abs(g1 - g0) / g0)[live])))
    x = np.exp(np.asarray(u))
    for k, idx in R.mechanism()["masks"].items():
        worst["min_vacancy_fraction"] = min(worst["min_vacancy_fraction"], float(x[idx[0]] / x[idx].sum()))
    worst["n"] += 1


def path_differences(n_points=6):
    """Rates relative to gross along the lambda = 0 relaxation (reference kernel's trajectory,
    every accepted Radau step) and at the lambda = 1 roots along each bed."""
    from scipy.integrate import solve_ivp

    mk = R.mechanism()
    ref_net, ref_resid, _ = reference()
    new_net, _, _ = R._kernels()
    g = jax.jit(lambda u, lf, lr, p: ref_resid(u, lf, lr, p)[0] / jnp.exp(u))
    Jg = jax.jit(jax.jacfwd(g))
    relax = {"net_rel_gross": 0.0, "gross_rel": 0.0, "min_vacancy_fraction": 1.0, "n": 0}
    bed = dict(relax)
    for T in TEMPS:
        lf, lr = (jnp.asarray(a) for a in R.logk(mk["logA"], mk["Ea"], T, 0.0))
        p = np.array([0.5, 0.5, 0.0, 0.0]) * mk["P_bar"]
        pj = jnp.asarray(p)
        sol = solve_ivp(lambda t, u: np.asarray(g(jnp.asarray(u), lf, lr, pj)), (0.0, 1e6),
                        np.log(R.THETA_GUESS), method="Radau", rtol=1e-8, atol=1e-8,
                        jac=lambda t, u: np.asarray(Jg(jnp.asarray(u), lf, lr, pj)))
        assert sol.success, sol.message
        for u in sol.y.T:
            _compare(ref_net, new_net, u, lf, lr, p, relax)
        lf, lr = (jnp.asarray(a) for a in R.logk(mk["logA"], mk["Ea"], T))
        y, th = R.pfr(mk["logA"], mk["Ea"], T, np.linspace(0.0, 0.5, n_points), return_surface=True)
        for yi, ti in zip(y, th):
            _compare(ref_net, new_net, np.log(ti), lf, lr, yi * mk["P_bar"], bed)
    return {"relaxation": relax, "bed": bed}


def root_differences(n_points=6):
    """Surface roots along each temperature's bed (feed to near equilibrium), solved with each kernel."""
    mk = R.mechanism()
    worst = {"theta_rel": 0.0, "cycle_rate_rel": 0.0, "n": 0}
    for T in TEMPS:
        lf, lr = R.logk(mk["logA"], mk["Ea"], T)
        y, th = R.pfr(mk["logA"], mk["Ea"], T, np.linspace(0.0, 0.5, n_points), return_surface=True)
        # W = 0 skipped: return_surface polishes every point from the outlet root, and from there
        # Newton does not reach the CO- and H2O-free feed with either kernel (phi = 1 for both).
        for yi, ti in zip(y[1:], th[1:]):
            p = yi * mk["P_bar"]
            t1, phi1, net1, gross1 = R.surface_root(lf, lr, p, ti)
            with reference_kernel():
                t0, phi0, net0, gross0 = R.surface_root(lf, lr, p, ti)
            assert phi0 < 1e-9 and phi1 < 1e-9, (T, phi0, phi1)
            worst["theta_rel"] = max(worst["theta_rel"], float(np.max(np.abs(t1 - t0) / t0)))
            c0, c1 = R.cycle_rate(net0, gross0), R.cycle_rate(net1, gross1)
            worst["cycle_rate_rel"] = max(worst["cycle_rate_rel"], abs(c1 - c0) / abs(c0))
            worst["n"] += 1
    return worst


def test_rates_equal_the_reference_kernel():
    w = rate_differences()
    assert w["net_rel_gross"] <= RATE_RTOL, w
    assert w["gross_rel"] <= RATE_RTOL, w
    assert w["jac_rel"] <= 1e-10, w


def test_rates_on_the_solver_path_equal_the_reference_kernel():
    for name, w in path_differences().items():
        assert w["net_rel_gross"] <= RATE_RTOL, (name, w)
        assert w["gross_rel"] <= RATE_RTOL, (name, w)


def test_surface_roots_equal_the_reference_kernel():
    w = root_differences()
    assert w["theta_rel"] <= 1e-9, w
    assert w["cycle_rate_rel"] <= 1e-9, w


def test_specification_validates_under_the_data_standard():
    from tcat_data import validate_model_spec

    doc = json.loads(R.SPEC.read_text(encoding="utf-8"))
    assert doc["schema_version"] == "0.10.0"
    report = validate_model_spec(doc)
    assert report.ok, report.render()
    assert {tuple(p["sites"]): p["fraction"] for p in doc["mechanism"]["site_pairs"]} == {
        ("*s", "*s"): 0.25, ("*s", "*h"): 0.25, ("*h", "*h"): 0.25}


if __name__ == "__main__":
    test_specification_validates_under_the_data_standard()
    print("rates:", json.dumps(rate_differences()))
    print("path:", json.dumps(path_differences()))
    print("roots:", json.dumps(root_differences()))
    test_rates_equal_the_reference_kernel()
    test_rates_on_the_solver_path_equal_the_reference_kernel()
    test_surface_roots_equal_the_reference_kernel()
    print("OK")
