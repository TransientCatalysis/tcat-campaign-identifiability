"""Independent TCAT-side model of the Harrick isotope-switch appendix (app:harrick_switch).

Written from the appendix text and checked against the CIRCX fixtures and archived outputs
(circx v0.1.0 `benchmarks/harrick_isotope_switch/results/`, produced by
Gabriel's pre-release drivers (circx development repository @ 9af4572; not shipped in circx v0.1.0)). Plain numpy/scipy: no JAX, no
CIRCX code. The label dynamics use an eigen-decomposition of the three-pool carbon balance
assembled directly from the directional rates; exposure averages are closed-form integrals.

Parameter vector (the appendix's six fitted coordinates, same order and bounds as CIRCX):
    p = [ln k_des, logit theta_CO*, logit X_CO, ln tau_gas (s), MS delay (s), ln IR gain]

Definitional constants of the illustration (they define the chemical family, not the method):
site time 12 s, equimolar CO/O2 feed, vacancy fraction 0.65 of the non-CO sites, k_-2 = 0.1 s^-1,
and overall equilibrium constant 1e6 for CO + 1/2 O2 -> CO2.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares, minimize
from scipy.stats import chi2

SITE_TIME = 12.0
K_OVERALL = 1e6
K2R = 0.1
VACANT_SHARE = 0.65
TRUE = np.array([np.log(0.015), np.log(0.65 / 0.35), np.log(0.20 / 0.80), np.log(12.5), 1.6, 0.0])
BOUNDS = np.array([[np.log(1e-4), 0.0], [-3.0, 2.75], [-3.4, 0.62],
                   [np.log(5.0), np.log(24.0)], [0.2, 3.8], [np.log(0.65), np.log(1.4)]])
START = np.array([np.log(0.04), 0.05, -1.8, np.log(10.0), 1.0, 0.03])
ALT = np.array([np.log(0.003), 1.0, -0.75, np.log(18.0), 2.5, -0.10])
LIMIT = float(chi2.ppf(0.95, 1))
MODES = ["GC", "GC+MS", "GC+IR", "GC+MS+IR"]
MS_FRAG = np.array([[1.0, 0.12], [0.015, 0.88]])     # rows m/z 29, 45; cols 13CO, 13CO2
IR_BASIS = np.array([[1.0, 0.075], [0.055, 0.93]])   # rows light, heavy window; cols 12CO*, 13CO*
MS_WIDTH, IR_WIDTH = 0.30, 4.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def steady(p):
    """Gas mole fractions, coverages [*, CO*, O*], rate constants, directional rates, F_out/F_in."""
    kdes, theta, X, tau = np.exp(p[0]), _sigmoid(p[1]), _sigmoid(p[2]), np.exp(p[3])
    xi = 0.5 * X                                  # CO2 made per mole of total inlet
    fout = 1.0 - xi / 2
    gas = np.array([0.5 - xi, 0.5 - xi / 2, xi]) / fout
    vac = VACANT_SHARE * (1.0 - theta)
    oxy = 1.0 - theta - vac
    v = xi / SITE_TIME                            # net turnover per site per s
    k1 = (v + kdes * theta) / (gas[0] * vac)
    k2 = (v / 2 + K2R * oxy**2) / (gas[1] * vac**2)
    k3_over_km3 = K_OVERALL / ((k1 / kdes) * np.sqrt(k2 / K2R))
    km3 = v / (k3_over_km3 * theta * oxy - gas[2] * vac**2)
    k = np.array([k1, kdes, k2, K2R, km3 * k3_over_km3, km3])
    rates = k * np.array([gas[0] * vac, theta, gas[1] * vac**2, oxy**2, theta * oxy, gas[2] * vac**2])
    return gas, np.array([vac, theta, oxy]), k, rates, fout, tau


def label_matrix(p):
    """M with g' = M g for the unlabelled fractions g = 1 - f of [gas CO, CO*, CO2], g(0) = 1."""
    gas, cov, _, r, fout, tau = steady(p)
    r1f, r1r, _, _, r3f, r3r = r
    s = SITE_TIME / (tau * fout)                  # converts per-site flux to per-gas-inventory
    return np.array([
        [-r1f * s / gas[0] - 1 / tau, r1r * s / gas[0], 0.0],
        [r1f / cov[1], -(r1r + r3f) / cov[1], r3r / cov[1]],
        [0.0, r3f * s / gas[2], -r3r * s / gas[2] - 1 / tau]])


def _eig(p):
    lam, V = np.linalg.eig(label_matrix(p))
    lam, V = lam.real, V.real
    return lam, V, np.linalg.solve(V, np.ones(3))


def label_fraction(p, t):
    """13C fractions f(t) of [gas CO, CO*, CO2] at times t (s after the switch)."""
    lam, V, c = _eig(p)
    t = np.maximum(np.atleast_1d(t), 0.0)
    return 1.0 - (np.exp(np.outer(t, lam)) * c) @ V.T


def _avg_g(lam, V, c, end, width):
    """Exposure average over [end-width, end] of g = 1 - f (g = 1 before the switch)."""
    hi, lo = np.maximum(end, 0.0)[:, None], np.maximum(end - width, 0.0)[:, None]
    integ = (np.exp(lam * hi) - np.exp(lam * lo)) / lam
    before = np.clip(width - end, 0.0, width)[:, None]          # time spent before t = 0
    return ((integ * c) @ V.T + before) / width


class Design:
    """Observation schedule; mirrors the appendix's eq. sensor_schedule."""

    def __init__(self):
        gc = np.array([2.0, 52.0, 117.0, 185.0, 240.0])
        ir = np.array([-1.0, 5.0, 13.0, 24.0, 39.0, 60.0, 85.0, 115.0, 152.0, 195.0, 240.0])
        ms = np.arange(0.7, 240.0, 4.0)
        blank = np.arange(-0.5, 70.0, 0.8)
        spec = [("GC_CO", gc, 0.003), ("GC_CO2", gc, 0.002), ("MS29", ms, 0.006),
                ("MS45", ms + 0.8, 0.004), ("IR12", ir, 0.025), ("IR13", ir, 0.025),
                ("inert", blank, 0.006), ("IR_standard", np.array([0.0]), 0.035)]
        self.channel = np.concatenate([[n] * len(t) for n, t, _ in spec])
        self.t = np.concatenate([t for _, t, _ in spec])
        self.sigma = np.concatenate([np.full(len(t), s) for _, t, s in spec])
        self.idx = {n: np.flatnonzero(self.channel == n) for n, _, _ in spec}

    def mask(self, mode, ir_times=None):
        on = {"GC_CO", "GC_CO2", "inert", "IR_standard"}
        if "MS" in mode:
            on |= {"MS29", "MS45"}
        if "IR" in mode:
            on |= {"IR12", "IR13"}
        m = np.isin(self.channel, list(on))
        if ir_times is not None:
            m &= ~np.isin(self.channel, ["IR12", "IR13"]) | np.isin(self.t, ir_times)
        return m

    def predict(self, p):
        gas, cov, *_ , tau = steady(p)
        lam, V, c = _eig(p)
        y = np.empty(len(self.t))
        I = self.idx
        y[I["GC_CO"]], y[I["GC_CO2"]] = gas[0], gas[2]
        for i, name in enumerate(("MS29", "MS45")):
            f = 1.0 - _avg_g(lam, V, c, self.t[I[name]] - p[4], MS_WIDTH)
            y[I[name]] = MS_FRAG[i, 0] * gas[0] * f[:, 0] + MS_FRAG[i, 1] * gas[2] * f[:, 2]
        gain = np.exp(p[5])
        lab = 1.0 - _avg_g(lam, V, c, self.t[I["IR12"]], IR_WIDTH)[:, 1]
        for i, name in enumerate(("IR12", "IR13")):
            y[I[name]] = gain * cov[1] * (IR_BASIS[i, 0] * (1 - lab) + IR_BASIS[i, 1] * lab)
        te = self.t[I["inert"]] - p[4]
        hi, lo = np.maximum(te, 0.0), np.maximum(te - MS_WIDTH, 0.0)
        y[I["inert"]] = 1.0 - ((np.exp(-hi / tau) - np.exp(-lo / tau)) * (-tau)
                               + np.clip(MS_WIDTH - te, 0.0, MS_WIDTH)) / MS_WIDTH
        y[I["IR_standard"]] = gain
        return y


class Fit:
    """Bounded Gauss-Newton fits, k_des profile and pointwise path limits on one dataset."""

    def __init__(self, design: Design, y):
        self.d, self.y = design, np.asarray(y, float)

    def resid(self, p, mask):
        return ((self.d.predict(p) - self.y) / self.d.sigma)[mask]

    def jac(self, p, mask, h=1e-6):
        cols = []
        for i in range(len(p)):
            e = np.zeros(len(p)); e[i] = h
            cols.append((self.resid(p + e, mask) - self.resid(p - e, mask)) / (2 * h))
        return np.array(cols).T

    def optimize(self, mask, start, fixed=None):
        fixed = dict(fixed or {})
        if not np.any(mask[np.isin(self.d.channel, ["MS29", "IR12"])]):
            fixed.setdefault(0, start[0]); fixed.setdefault(1, start[1])   # GC alone: unidentified
        free = [i for i in range(6) if i not in fixed]
        tmpl = np.array(start, float)
        for i, v in fixed.items():
            tmpl[i] = v

        def merge(x):
            p = tmpl.copy(); p[free] = x
            return p
        r = least_squares(lambda x: self.resid(merge(x), mask), tmpl[free],
                          jac=lambda x: self.jac(merge(x), mask)[:, free],
                          bounds=(BOUNDS[free, 0], BOUNDS[free, 1]), x_scale="jac",
                          max_nfev=350, ftol=1e-12, xtol=1e-12, gtol=1e-10)
        return 2 * r.cost, merge(r.x), r

    def best(self, mask, starts=(START, ALT)):
        sols = [self.optimize(mask, s)[:2] for s in starts]
        cost, p = min(sols, key=lambda v: v[0])
        return cost, p, abs(sols[0][0] - sols[1][0])

    def profile(self, mask, cost, best, n=31, refine=False):
        """Nuisance-reoptimized Delta chi2 on a ln k_des grid, warm-started outward from the optimum."""
        cache = {}

        def delta(lk):
            lk = float(lk)
            if lk not in cache:
                near = min(cache, key=lambda v: abs(v - lk)) if cache else None
                starts = [best] + ([cache[near][1]] if near is not None else [ALT])
                cache[lk] = min((self.optimize(mask, s, {0: lk})[:2] for s in starts),
                                key=lambda v: v[0])
            return cache[lk][0] - cost
        grid = np.unique(np.r_[np.linspace(*BOUNDS[0], n), best[0]])
        for g in sorted(grid, key=lambda v: abs(v - best[0])):
            delta(g)
        ends = []
        for bound in BOUNDS[0]:
            side = sorted([g for g in grid if min(best[0], bound) <= g <= max(best[0], bound)],
                          key=lambda v: abs(v - best[0]))
            pair = next(((a, b) for a, b in zip(side, side[1:]) if delta(a) <= LIMIT < delta(b)), None)
            ends.append(float(np.exp(brentq(lambda v: delta(v) - LIMIT, *sorted(pair), xtol=1e-8)))
                        if pair else None)
        if refine and None not in ends:               # 31 extra points over twice the interval, for drawing
            lo, hi = np.log(ends)
            for g in np.linspace(max(BOUNDS[0, 0], best[0] + 2 * (lo - best[0])),
                                 min(BOUNDS[0, 1], best[0] + 2 * (hi - best[0])), 31):
                delta(g)
        rows = sorted((np.exp(k), max(0.0, c - cost)) for k, (c, _) in cache.items())
        return ends, rows, cache

    def hessian(self, p, mask, h=1e-4):
        """Exact observed Hessian of 0.5*chi2 by central differences of the analytic-form gradient."""
        def grad(q):
            return self.jac(q, mask).T @ self.resid(q, mask)
        H = np.array([(grad(p + h * e) - grad(p - h * e)) / (2 * h) for e in np.eye(6)])
        return 0.5 * (H + H.T)

    def path_limits(self, mask, cost, t, starts):
        """Pointwise range of 13CO* (fraction of all sites) at time t over the Delta chi2 <= 3.84 set."""
        if t == 0:
            return 0.0, 0.0

        def target(p):
            return _sigmoid(p[1]) * label_fraction(p, t)[0, 1]

        def con(p):
            r = self.resid(p, mask)
            return cost + LIMIT - r @ r
        out = []
        for sign in (1.0, -1.0):
            vals = []
            for x in starts:
                r = minimize(lambda q: sign * target(q), x, bounds=BOUNDS, method="SLSQP",
                             constraints=[dict(type="ineq", fun=con)],
                             options={"ftol": 2e-10, "maxiter": 300})
                if r.success and con(r.x) >= -1e-5:
                    vals.append(target(r.x))
            out.append(min(vals) if sign > 0 else max(vals))
        return tuple(out)
