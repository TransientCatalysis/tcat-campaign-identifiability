"""Author `07_isotope_switch.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_07_isotope_switch.py               # author, guard, execute (about 1 min cold; run pipeline/harrick_coverage.py first)
    python examples/build_07_isotope_switch.py --no-execute  # author only -> a .draft.ipynb
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "07_isotope_switch.ipynb", min_cells=24, min_markdown=12)

nb.md("""
# 7. An isotope switch, sensor by sensor

Paper: appendix `app:harrick_switch` (Table `harrick_switch`, Figs. `harrick_rate_and_path`
and `harrick_sampling_design`).

This notebook rebuilds the appendix's passive carbon-label switch from first principles and
checks it against the CIRCX fixtures (circx v0.1.0, doi:10.5281/zenodo.24916796;
`tests/identifiability/data/` and `examples/validation/harrick_500k/historical/test_harrick.py`). It then repeats every inverse calculation in the appendix: the four sensor-subset
fits, their profile and Hessian intervals, the pointwise path limits, the early/late cadence
comparison and the 2×256 repeated-noise study. The TCAT side is `tcat_ident.harrick` (numpy and
scipy, no JAX or CIRCX code). It is compared with the archived outputs of Gabriel's drivers
(circx v0.1.0 `benchmarks/harrick_isotope_switch/results/`, vendored with hashes in
`frozen/circx/harrick/`).

The experiment: CO oxidation runs at chemical steady state in a well-mixed cell. At $t=0$ the
inlet CO switches from $^{12}$CO to $^{13}$CO. The chemistry does not change. Only the carbon
label moves through gas CO, adsorbed CO\\*, and gas CO$_2$. Three instruments watch it, each on
its own clock: GC (5 injections), MS at $m/z$ 29 and 45 (60 scans each, with a transfer-line delay),
and DRIFTS bands of $^{12}$CO\\* and $^{13}$CO\\* (11 spectra).

Concept: an isotope-labelled experiment is a **linear** system on top of a nonlinear steady
state. Once the steady directional rates are known, the label dynamics follow from a matrix
exponential.

Cold runtime: about a minute, after `python pipeline/harrick_coverage.py` (about 25 s on 6
cores) has written `results/harrick_coverage_v3.json`.
""")

nb.code("""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm

ROOT = Path.cwd().parent
FIX = ROOT / "frozen" / "circx"
sums = dict(line.split()[::-1] for line in (FIX / "SHA256SUMS").read_text().splitlines())
for name in ("harrick_cell.json", "harrick_path.csv", "harrick_signals.csv"):
    assert hashlib.sha256((FIX / name).read_bytes()).hexdigest() == sums[name], name

import sys
sys.path[:0] = [str(ROOT / "src")]
from tcat_ident.paper import PaperClaims
P = PaperClaims("07_isotope_switch")
cell = json.loads((FIX / "harrick_cell.json").read_text())
print(json.dumps(cell["generating_parameters"], indent=1))
""")

nb.md("""
## The chemical steady state

The mechanism is the campaign's three-step Langmuir–Hinshelwood CO oxidation, written per
surface site at 1 bar (gas mole fraction = partial pressure):

| step | forward | reverse |
|---|---|---|
| R1 | CO + \\* → CO\\* : $k_1 y_\\mathrm{CO}\\theta_*$ | $k_{-1}\\theta_\\mathrm{CO}$ |
| R2 | O$_2$ + 2\\* → 2O\\* : $k_2 y_{\\mathrm{O}_2}\\theta_*^2$ | $k_{-2}\\theta_\\mathrm{O}^2$ |
| R3 | CO\\* + O\\* → CO$_2$ + 2\\* : $k_3\\theta_\\mathrm{CO}\\theta_\\mathrm{O}$ | $k_{-3} y_{\\mathrm{CO}_2}\\theta_*^2$ |

The cell's steady state comes from its generating parameters: CO desorption constant
$k_{-1} = e^{\\ln k_\\mathrm{des}}$, CO\\* coverage 0.65, 20% CO conversion of an equimolar
feed, and gas residence time 12.5 s. We evaluate the six directional rates by mass action
and check them against the fixture's rates.
""")

nb.code("""
gas, cov = np.array(cell["gas"]), np.array(cell["coverages"])   # [CO, O2, CO2], [*, CO*, O*]
k = np.array(cell["directed_rate_constants"])                   # k1, k-1, k2, k-2, k3, k-3
yco, yo2, yco2 = gas
tv, tco, to = cov
rates = np.array([k[0] * yco * tv, k[1] * tco, k[2] * yo2 * tv**2, k[3] * to**2,
                  k[4] * tco * to, k[5] * yco2 * tv**2])
dev = np.max(np.abs(rates / np.array(cell["steady_directional_rates"]) - 1))
gp = cell["generating_parameters"]
print("directional rates (per site per s):", np.round(rates, 8))
print(f"max relative difference from fixture: {dev:.1e}")
print(f"k_-1 = {k[1]:.6f} = exp(ln_kdes) = {np.exp(gp['ln_kdes']):.6f}")
print(f"theta_CO = {tco} (logit {np.log(tco / (1 - tco)):.6f})")
""")

nb.md("""
## The label equations

Let $f_g$, $f_s$ and $f_2$ be the $^{13}$C fractions of gas CO, CO\\* and CO$_2$. Each pool's
label changes by gross directional transfers divided by that pool's inventory. Gas pools also
exchange with the inlet and the outlet.

- Site time $t_s = N_\\mathrm{sites}/F_\\mathrm{in} = 12$ s. The outlet flow ratio is
  $F_\\mathrm{out}/F_\\mathrm{in} = 1 - \\tfrac12\\cdot 0.2\\cdot 0.5 = 0.95$, and the gas
  inventory per site is $\\tau F_\\mathrm{out}/(F_\\mathrm{in} t_s)$.
- Gas CO: inlet $^{13}$CO, outflow, adsorption out, desorption in.
- CO\\*: adsorption in, desorption out, reaction to CO$_2$ out, re-adsorption of CO$_2$ in.
- CO$_2$: formation in, outflow, the reverse of R3 out.

$$\\dot f = M f + b,$$ where $b$ is the labelled feed. We assemble $M$ directly from the rates.
This construction is independent of CIRCX's `ssitka_response`.
""")

nb.code("""
tau = np.exp(gp["ln_gas_residence_s"])
t_site, flow_out = 12.0, 1 - 0.5 * 0.2 / 2
g = t_site / (tau * flow_out)                       # sites per mole of gas inventory, scaled
r1f, r1r, _, _, r3f, r3r = rates
M = np.array([
    [-r1f * g / yco - 1 / tau,  r1r * g / yco,               0.0],
    [ r1f / tco,               -(r1r + r3f) / tco,           r3r / tco],
    [ 0.0,                      r3f * g / yco2,              -r3r * g / yco2 - 1 / tau]])
b = np.array([0.5 / (tau * flow_out * yco), 0.0, 0.0])   # labelled CO in / gas CO inventory
steady_resid = float(np.max(np.abs(M @ np.ones(3) + b)))
print(f"fully labelled state f = 1 is stationary: residual {steady_resid:.1e}")

A = np.zeros((7, 7)); A[:3, :3], A[:3, -1] = M, b; A[3:6, :3] = np.eye(3)
def state(t):
    # label fractions (0:3) and their time integrals (3:6) after the switch at t = 0
    return expm(A * max(t, 0.0))[:, -1]
""")

nb.md("""
The augmented matrix carries each fraction's running integral too, so an instrument that
averages over an exposure window $[t-w, t]$ reads $(\\int_0^t f - \\int_0^{t-w} f)/w$ exactly,
with no quadrature. Now compare the three label paths with the CIRCX fixture at its 241 times.
""")

nb.code("""
path = np.loadtxt(FIX / "harrick_path.csv", delimiter=",", skiprows=1)
ours = np.array([state(t)[:3] for t in path[:, 0]])
path_dev = float(np.max(np.abs(ours - path[:, 1:])))
print(f"{len(path)} times; max |difference| in label fraction: {path_dev:.2e}")
fig, ax = plt.subplots(figsize=(6.5, 3))
for j, (lab, c) in enumerate([("gas CO", "#56585d"), ("CO*", "#b3522d"), ("CO$_2$", "#006b7d")]):
    ax.plot(path[:, 0], ours[:, j], color=c, label=lab)
    ax.plot(path[::10, 0], path[::10, j + 1], "o", ms=3, mfc="none", color=c)
ax.set(xlabel="time after switch (s)", ylabel="$^{13}$C fraction"); ax.legend(frameon=False)
plt.show()
""")

nb.md("""
Lines are this notebook and circles are the CIRCX fixture. Gas CO follows the 12.5 s washout.
CO\\* lags it slightly, because its inventory is turned over by adsorption and desorption at
about $k_{-1}$. CO$_2$ trails both, because its carbon must pass through CO\\* first.

## Sensors

Each reading in `harrick_signals.csv` has a channel, an exposure end time and a width:

- **GC** reads total CO and CO$_2$, which do not change in a passive switch.
- **MS 29/45** read gas CO and CO$_2$ weighted by their label fractions, through fixed
  fragmentation fractions, delayed by the transfer line.
- **IR 12/13** read the CO\\* band amplitude times the light/heavy mixture of two band bases.
- **inert** is a tracer step through the same residence time, which calibrates the MS delay.

Below, each channel is computed from the label state and compared with the fixture's
noise-free values.
""")

nb.code("""
def inert_integral(t):
    t = max(t, 0.0)
    return t + tau * np.expm1(-t / tau)

def average(end, width):
    return (state(end)[3:6] - state(end - width)[3:6]) / width

ir_gain, delay = np.exp(gp["ln_IR_gain"]), gp["MS_delay_s"]
def predict(name, end, width):
    if name in ("GC_CO", "GC_CO2"):
        return gas[0 if name == "GC_CO" else 2]
    if name in ("MS29", "MS45"):
        lab = average(end - delay, width)[[0, 2]]
        frag = [1, 0.12] if name == "MS29" else [0.015, 0.88]
        return (gas[[0, 2]] * lab) @ frag
    if name in ("IR12", "IR13"):
        lab = average(end, width)[1]
        band = [1, 0.075] if name == "IR12" else [0.055, 0.93]
        return ir_gain * tco * np.dot([1 - lab, lab], band)
    if name == "inert":
        t = end - delay
        return (inert_integral(t) - inert_integral(t - width)) / width
    assert name == "IR_standard"
    return ir_gain

with (FIX / "harrick_signals.csv").open() as fh:
    rows = list(csv.DictReader(fh))
counts = Counter(r["channel"] for r in rows)
sig_dev = max(abs(predict(r["channel"], float(r["end_s"]), float(r["exposure_s"])) - float(r["noise_free"]))
              for r in rows)
print(dict(counts)); print(f"{len(rows)} readings; max |difference|: {sig_dev:.2e}")
""")

nb.md("""
Every reading matches. The sensor operators (fragmentation, band bases, exposure averaging and
delay) are the ones the appendix describes, and the forward needs nothing beyond the six steady
rates and the cell's inventories.

## The inverse problem: six coordinates

For fitting, the cell is described by six coordinates, as in the appendix:
$\\ln k_\\mathrm{des}$, logit of the CO\\* coverage, logit of the CO conversion,
$\\ln\\tau$, the MS delay and the log IR gain. Given these, `tcat_ident.harrick.steady` solves
for the rate constants that make that state stationary. It uses the illustration's fixed
choices: vacancies are 65% of the non-CO sites, $k_{-2}=0.1$ s$^{-1}$, and the overall
equilibrium constant is $10^6$. `Design.predict` evaluates all 242 readings in closed form from an
eigen-decomposition of $M$. It is a second implementation of the cells above: the augmented
`expm` there, and eigenvalues here.

The noisy dataset is the noise-free signal plus one `default_rng(241126)` standard-normal draw
per reading, scaled by that channel's $\\sigma$. The cell below regenerates it and compares it with
the archived `observations.csv`.
""")

nb.code("""
from tcat_ident import harrick as H
HK = ROOT / "frozen" / "circx" / "harrick"
hsums = dict(line.split()[::-1] for line in (HK / "SHA256SUMS").read_text().splitlines())
for name, digest in hsums.items():
    assert hashlib.sha256((HK / name).read_bytes()).hexdigest() == digest, name
with (HK / "observations.csv").open() as fh:
    obs = list(csv.DictReader(fh))
D = H.Design()
assert list(D.channel) == [r["channel"] for r in obs]
assert np.array_equal(D.sigma, [float(r["sigma"]) for r in obs])
clean_arch = np.array([float(r["noise_free"]) for r in obs])
y_arch = np.array([float(r["observed"]) for r in obs])
clean = D.predict(H.TRUE)
z = np.random.default_rng(241126).normal(size=len(clean))
y = clean + z * D.sigma                       # the dataset fitted below, regenerated here
fwd_dev = float(np.max(np.abs(clean - clean_arch)))
noise_dev = float(np.max(np.abs(clean_arch + z * D.sigma - y_arch)))   # the draw itself is exact
print(f"noise-free readings vs archive: {fwd_dev:.1e};  regenerated noisy data vs archive: {noise_dev:.1e}")
ref = json.loads((HK / "results.json").read_text())
""")

nb.md("""
## Four sensor subsets

Each fit minimizes $\\chi^2$ over the six coordinates with bounded trust-region least squares,
from the appendix's two starting points. All fits share the calibration readings (the inert
tracer and the IR reference spectrum). Bulk GC alone cannot see the label at all, so it cannot
inform $k_\\mathrm{des}$ or the coverage. Those two coordinates are held at the start values
for GC, and its rate profile is flat by construction.

The profile scans $\\ln k_\\mathrm{des}$ over the full bound range $[10^{-4}, 1]$ s$^{-1}$ and
re-optimizes the other five coordinates at each point. The interval ends are where
$\\Delta\\chi^2 = 3.84$. The local interval uses the marginal log-rate variance from the
inverse observed Hessian.
""")

nb.code("""
F = H.Fit(D, y)
fits, prof_rows = {}, []
for m in H.MODES:
    mk = D.mask(m)
    cost, p, spread = F.best(mk)
    if m == "GC":
        ends, cache, loc = [None, None], None, None
        rws = [(k, 0.0) for k in np.exp(np.linspace(*H.BOUNDS[0], 31))]
    else:
        ends, rws, cache = F.profile(mk, cost, p, refine=True)
        se = np.sqrt(np.linalg.inv(F.hessian(p, mk))[0, 0])
        loc = list(np.exp(p[0] + np.array([-1, 1]) * np.sqrt(H.LIMIT) * se))
    fits[m] = dict(mask=mk, cost=cost, p=p, spread=spread, profile=ends, local=loc, cache=cache)
    prof_rows += [dict(mode=m, k_des=k, delta_chi2=dc) for k, dc in rws]
    r = ref["methods"][m]
    print(f"{m:9s} chi2 {cost:8.3f} (archive {r['chi2']:.3f})  k_des "
          + ("  --  " if m == "GC" else f"{np.exp(p[0]):.4f}")
          + f"  profile {None if ends[0] is None else np.round(ends, 5).tolist()}"
          + f"  local {None if loc is None else np.round(loc, 5).tolist()}")

def rel(a, b):
    return max(abs(x / z - 1) for x, z in zip(a, b))
id_modes = H.MODES[1:]
k_dev = max(abs(np.exp(fits[m]["p"][0]) / ref["methods"][m]["k_des"] - 1) for m in id_modes)
chi_dev = max(abs(fits[m]["cost"] - ref["methods"][m]["chi2"]) for m in H.MODES)
prof_dev = max(rel(fits[m]["profile"], ref["methods"][m]["profile_95"]) for m in id_modes)
loc_dev = max(rel(fits[m]["local"], ref["methods"][m]["local_hessian_95"]) for m in id_modes)
print(f"max rel. differences from archive: k_des {k_dev:.1e}, profile ends {prof_dev:.1e}, "
      f"Hessian ends {loc_dev:.1e}; max |chi2 diff| {chi_dev:.1e}")
""")

nb.md("""
The fits agree with the archived JAX fits to near round-off. The local intervals agree to about
$10^{-6}$, because this Hessian is a central difference of the analytic-form gradient rather than
automatic differentiation. Both isotope sensors pin $k_\\mathrm{des}$. DRIFTS alone gives
the widest interval, because it sees CO\\* through only 11 spectra.

## Pointwise limits on the labelled surface path

For each time on a 12-point grid, we find the smallest and largest $^{13}$CO\\* site fraction
$\\theta_\\mathrm{CO}\\,f_s(t)$ over all parameter sets with $\\Delta\\chi^2 \\le 3.84$. This is an
SLSQP problem with one inequality constraint, started from the optimum and from both ends of
the profile's accepted set. The table's last column is the range at 35 s.
""")

nb.code("""
PATH_TIMES = [0.0, 3.0, 7.0, 13.0, 20.0, 35.0, 50.0, 75.0, 105.0, 150.0, 200.0, 240.0]
band_rows = []
for m in H.MODES:
    f = fits[m]
    if m == "GC":
        st = [f["p"], f["p"].copy(), f["p"].copy()]
        st[1][:2] = H.BOUNDS[:2, 0] + 0.02; st[2][:2] = H.BOUNDS[:2, 1] - 0.02
    else:
        ok = [v[1] for _, v in sorted(f["cache"].items()) if v[0] <= f["cost"] + H.LIMIT + 1e-7]
        st = [f["p"], ok[0], ok[-1]]
    for t in PATH_TIMES:
        lo, hi = F.path_limits(f["mask"], f["cost"], t, st)
        band_rows.append(dict(mode=m, time_s=t, low=lo, high=hi))
with (HK / "path_intervals.csv").open() as fh:
    band_ref = {(r["mode"], float(r["time_s"])): (float(r["low"]), float(r["high"])) for r in csv.DictReader(fh)}
band_dev = max(abs(r[k] - band_ref[(r["mode"], r["time_s"])][i])
               for r in band_rows for i, k in enumerate(("low", "high")))
at35 = {r["mode"]: (r["low"], r["high"]) for r in band_rows if r["time_s"] == 35.0}
truth35 = 0.65 * H.label_fraction(H.TRUE, 35.0)[0, 1]
for m, (lo, hi) in at35.items():
    print(f"{m:9s} 13CO* at 35 s: {lo:.3f}-{hi:.3f}")
print(f"generating value {truth35:.3f};  max |difference| from archived limits (48 points): {band_dev:.1e}")

tt = np.linspace(0, 240, 241)
pj = fits["GC+MS+IR"]["p"]
fit_path = H._sigmoid(pj[1]) * H.label_fraction(pj, tt)[:, 1]
true_path = 0.65 * H.label_fraction(H.TRUE, tt)[:, 1]
traj_rmse = float(np.sqrt(np.mean((fit_path - true_path) ** 2)))
print(f"joint-fit surface path RMS error over 241 times: {traj_rmse:.5f}")
""")

nb.md("""
## When to take the spectra: one realization

The cadence check keeps GC, the calibrations and the pre-switch spectrum. It then uses four
spectra taken either during the rise (5–39 s) or near the plateau (115–240 s). On this one
realization the early schedule gives the tighter profile interval. The repeated-noise study
below shows whether that holds in general.
""")

nb.code("""
SCHED = {"early": [-1, 5, 13, 24, 39], "late": [-1, 115, 152, 195, 240]}
cad = {}
for lab, times in SCHED.items():
    mk = D.mask("GC+IR", times)
    cost, p, spread = F.best(mk)
    ends, _, _ = F.profile(mk, cost, p)
    cad[lab] = dict(parameters=p.tolist(), spectrum_end_times_s=times, n_optical_readings=10,
                    k_des=float(np.exp(p[0])), profile_95=ends, chi2=cost)
    print(f"{lab:5s} k_des {np.exp(p[0]):.5f}  95% profile {ends[0]:.5f}-{ends[1]:.5f}")
cad_ref = json.loads((HK / "cadence.json").read_text())
cad_dev = max(rel(cad[l]["profile_95"], cad_ref[l]["profile_95"]) for l in SCHED)
print(f"max rel. difference from archived cadence.json: {cad_dev:.1e}")
""")

nb.md("""
## Repeated noise: accuracy and coverage

`pipeline/harrick_coverage.py` repeats the fits on 2×256 independent realizations (seeds
11911 and 11912; every design sees the same draw where schedules overlap). For each
realization and design it records the fitted rate and whether three nominal 95% intervals
contain the generating rate:
- **profile:** a nuisance-reoptimized fit at the true rate, $\\Delta\\chi^2 \\le 3.84$;
- **Hessian:** a Wald interval from the observed Hessian;
- **J$^\\mathsf{T}$J:** a Wald interval from the expected information.

The whole study takes about 25 s on six cores. We compare it, realization by realization,
with the archived `repeated_noise_estimates.csv` from each seed.
""")

nb.code("""
cov = json.loads((ROOT / "results" / "harrick_coverage_v3.json").read_text())
S = cov["summary"]
cmp_rows, max_k, hit_mismatch = 0, 0.0, 0
for seed, fname in ((11911, "repeated_noise_estimates.csv"), (11912, "seed-11912/repeated_noise_estimates.csv")):
    with (HK / fname).open() as fh:
        refrows = {(r["design"], int(r["replicate"])): r for r in csv.DictReader(fh)}
    for r in cov["rows"]:
        if r["seed"] != seed:
            continue
        a = refrows[(r["design"], r["replicate"])]
        cmp_rows += 1
        max_k = max(max_k, abs(r["k_des"] / float(a["k_des"]) - 1))
        hit_mismatch += sum(str(r[l + "_hit"]) != a[l + "_hit"] for l in ("profile", "hessian", "jtj"))
print(f"{cmp_rows} realization-design pairs; max rel. k_des difference {max_k:.1e}; "
      f"coverage decisions that differ: {hit_mismatch} of {3 * cmp_rows}")

print(f"{'design':13s} {'seed':>6s} {'RMSE k_des':>11s}  profile  Hessian  JtJ")
for key, v in S.items():
    seed, name = key.split(":")
    print(f"{name:13s} {seed:>6s} {v['k_rmse']:11.6f}  {v['profile']['covered']:5d}  "
          f"{v['hessian']['covered']:7d}  {v['jtj']['covered']:4d}   (of {v['replicates']})")
a1, a2 = S["11911:GC+MS+IR"], S["11912:GC+MS+IR"]
both = a1["profile"]["covered"] + a2["profile"]["covered"]
red1 = 1 - S["11911:GC+IR early"]["k_rmse"] / S["11911:GC+IR late"]["k_rmse"]
red2 = 1 - S["11912:GC+IR early"]["k_rmse"] / S["11912:GC+IR late"]["k_rmse"]
print(f"all three: {both} of 512 ({100 * both / 512:.1f}%); early-vs-late RMSE reduction "
      f"{100 * red1:.0f}% (seed 11911), {100 * red2:.0f}% (seed 11912)")
""")

nb.md("""
Moving four spectra from the plateau to the rise cuts the rate error roughly in half in both
sets. All three interval methods reach about nominal coverage, and the Monte Carlo standard
error at 95% over 256 trials is 1.4 percentage points. For the joint fit the two Wald intervals
cover exactly the same realizations as the profile, because the problem is close to linear at
this noise level.

## The paper's figures

The notebook writes its results in the input format of the two appendix plotting scripts.
These are vendored unchanged into `figures/` from the same CIRCX commit and are identical to
the Overleaf `scripts/` copies. It then draws both figures from them.
""")

nb.code("""
OUT = ROOT / "results" / "harrick"
OUT.mkdir(parents=True, exist_ok=True)
def write(name, rows_):
    with (OUT / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_[0])); w.writeheader(); w.writerows(rows_)
(OUT / "results.json").write_text(json.dumps(dict(
    generating_parameters={"ln_kdes": float(H.TRUE[0])}, threshold=H.LIMIT)))
write("profiles.csv", prof_rows)
write("path_intervals.csv", band_rows)
write("trajectories.csv", [dict(mode="GC+MS+IR", time_s=t, truth_CO13_surface=a, fit_CO13_surface=b)
                           for t, a, b in zip(tt, true_path, fit_path)])
(OUT / "cadence.json").write_text(json.dumps(cad))
write("repeated_noise_estimates.csv", [dict(design=r["design"], replicate=r["replicate"], k_des=r["k_des"])
                                       for r in cov["rows"] if r["seed"] == 11911])
write("parameter_intervals.csv", [dict(parameter="k_des_per_s", truth=float(np.exp(H.TRUE[0])))])
write("state_trajectories.csv", [dict(fit="GC+MS+IR", state="site_13CO", time_s=t, truth=a)
                                 for t, a in zip(tt, true_path)])
write("observations.csv", [dict(channel=c, end_s=t, exposure_s=(4.0 if c.startswith("IR1") else 0.3))
                           for c, t in zip(D.channel, D.t)])

sys.path.insert(0, str(ROOT / "figures"))
import plot_harrick_paths, plot_harrick_sampling
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    plot_harrick_paths.draw(OUT, FIG / f"harrick_rate_and_path.{ext}")
    plot_harrick_sampling.draw(OUT, FIG / f"harrick_sampling_design.{ext}")
from IPython.display import Image, display
display(Image(str(FIG / "harrick_rate_and_path.png")))
display(Image(str(FIG / "harrick_sampling_design.png")))
""")

nb.md("""
## Claims and paper numbers

The table entries and the text numbers of `app:harrick_switch` are registered at the precision
the paper prints them.
""")

nb.code("""
P.claim("directional rates match fixture (max rel)", dev, 0, 1e-12)
P.claim("f = 1 is stationary", steady_resid, 0, 1e-14)
P.claim("label paths match CIRCX fixture (max abs)", path_dev, 0, 2e-10)
P.claim("noise-free readings match CIRCX fixture (max abs)", sig_dev, 0, 2e-9)
P.claim("readings in fixture", len(rows), 242, 242)
P.claim("path times", len(path), 241, 241)
P.claim("eigen forward vs archived noise-free readings", fwd_dev, 0, 1e-9)
P.claim("seed-241126 draw reproduces the archived noise", noise_dev, 0, 1e-15)
P.claim("regenerated noisy data vs archive (max abs)", float(np.max(np.abs(y - y_arch))), 0, 1e-9)
P.claim("fitted k_des vs archive (max rel)", k_dev, 0, 1e-7)
P.claim("chi2 vs archive (max abs)", chi_dev, 0, 1e-5)
P.claim("profile ends vs archive (max rel)", prof_dev, 0, 1e-7)
P.claim("Hessian ends vs archive (max rel)", loc_dev, 0, 1e-5)
P.claim("path limits vs archive (max abs; Linux x86 differs by ~7e-7)", band_dev, 0, 1e-5)
P.claim("cadence profile ends vs archive (max rel)", cad_dev, 0, 1e-6)
P.claim("repeated-noise k_des vs archive (max rel)", max_k, 0, 1e-5)
P.claim("repeated-noise coverage decisions that differ", hit_mismatch, 0, 0)
P.claim("multistart chi2 spread, all fits (max)", max(v["max_multistart_chi2_spread"] for v in S.values()), 0, 1e-8)
P.claim("boundary fits in repeated noise", sum(v["boundary_count"] for v in S.values()), 0, 0)

def band(v, sig=3):
    h = 0.5 * 10 ** (np.floor(np.log10(abs(v))) - sig + 1)
    return v - h, v + h
tag = {"GC+MS": "Ms", "GC+IR": "Ir", "GC+MS+IR": "All"}
printed = {"GC+MS": (0.0149, (0.0132, 0.0167), (0.0132, 0.0167), (0.271, 0.291)),
           "GC+IR": (0.0114, (0.00818, 0.0153), (0.00839, 0.0155), (0.238, 0.291)),
           "GC+MS+IR": (0.0143, (0.0128, 0.0158), (0.0129, 0.0158), (0.271, 0.289))}
for m, (k0, pr, lc, pa) in printed.items():
    t, f = tag[m], fits[m]
    P.number(f"pnHarrickK{t}", np.exp(f["p"][0]), *band(k0), "{:.3g}", f"{m} fitted k_des (s^-1)")
    P.number(f"pnHarrickProf{t}Lo", f["profile"][0], *band(pr[0]), "{:.3g}", f"{m} profile 95% low")
    P.number(f"pnHarrickProf{t}Hi", f["profile"][1], *band(pr[1]), "{:.3g}", f"{m} profile 95% high")
    P.number(f"pnHarrickHess{t}Lo", f["local"][0], *band(lc[0]), "{:.3g}", f"{m} Hessian 95% low")
    P.number(f"pnHarrickHess{t}Hi", f["local"][1], *band(lc[1]), "{:.3g}", f"{m} Hessian 95% high")
    P.number(f"pnHarrickPath{t}Lo", at35[m][0], *band(pa[0]), "{:.3f}", f"{m} 13CO* at 35 s, low")
    P.number(f"pnHarrickPath{t}Hi", at35[m][1], *band(pa[1]), "{:.3f}", f"{m} 13CO* at 35 s, high")
P.number("pnHarrickPathGcLo", at35["GC"][0], 0.0435, 0.0445, "{:.3f}", "GC 13CO* at 35 s, low")
P.number("pnHarrickPathGcHi", at35["GC"][1], 0.6125, 0.6135, "{:.3f}", "GC 13CO* at 35 s, high")
P.number("pnHarrickPathTruth", truth35, 0.2835, 0.2845, "{:.3f}", "generating 13CO* at 35 s")
P.number("pnHarrickTrajRmse", traj_rmse, 0.006225, 0.006235, "{:.5f}", "joint-fit surface path RMS error")
P.number("pnHarrickRmseLate", S["11911:GC+IR late"]["k_rmse"], 0.006245, 0.006255, "{:.5f}", "RMSE, four late spectra")
P.number("pnHarrickRmseEarly", S["11911:GC+IR early"]["k_rmse"], 0.003535, 0.003545, "{:.5f}", "RMSE, four early spectra")
P.number("pnHarrickRmseReduction", 100 * red1, 42.5, 43.5, "{:.0f}", "early-vs-late RMSE reduction (%)")
P.number("pnHarrickRmseIr", S["11911:GC+IR"]["k_rmse"], 0.002315, 0.002325, "{:.5f}", "RMSE, GC + IR")
P.number("pnHarrickRmseMs", S["11911:GC+MS"]["k_rmse"], 0.0008505, 0.0008515, "{:.6f}", "RMSE, GC + MS")
P.number("pnHarrickRmseAll", a1["k_rmse"], 0.0007415, 0.0007425, "{:.6f}", "RMSE, all three")
P.number("pnHarrickCovAll", a1["profile"]["covered"], 246, 246, "{:.0f}", "all three: covered of 256 (each method)")
P.claim("all three: Hessian and JtJ counts equal 246",
        abs(a1["hessian"]["covered"] - 246) + abs(a1["jtj"]["covered"] - 246), 0, 0)
P.number("pnHarrickCovAllPct", 100 * a1["profile"]["covered"] / 256, 96.05, 96.15, "{:.1f}", "all three: coverage (%)")
P.number("pnHarrickCovLateHess", S["11911:GC+IR late"]["hessian"]["covered"], 252, 252, "{:.0f}", "late: Hessian covered")
P.number("pnHarrickCovLateJtj", S["11911:GC+IR late"]["jtj"]["covered"], 251, 251, "{:.0f}", "late: JtJ covered")
P.number("pnHarrickCovLateProf", S["11911:GC+IR late"]["profile"]["covered"], 246, 246, "{:.0f}", "late: profile covered")
P.number("pnHarrickCovAllSetTwo", a2["profile"]["covered"], 242, 242, "{:.0f}", "set 2, all three: covered")
P.claim("set 2, all three: Hessian and JtJ counts equal 242",
        abs(a2["hessian"]["covered"] - 242) + abs(a2["jtj"]["covered"] - 242), 0, 0)
P.number("pnHarrickCovBoth", both, 488, 488, "{:.0f}", "both sets, all three: covered of 512")
P.number("pnHarrickCovBothPct", 100 * both / 512, 95.25, 95.35, "{:.1f}", "both sets: coverage (%)")
P.number("pnHarrickRmseLateSetTwo", S["11912:GC+IR late"]["k_rmse"], 0.007045, 0.007055, "{:.5f}", "set 2 RMSE, late")
P.number("pnHarrickRmseEarlySetTwo", S["11912:GC+IR early"]["k_rmse"], 0.003275, 0.003285, "{:.5f}", "set 2 RMSE, early")
P.number("pnHarrickRmseReductionSetTwo", 100 * red2, 52.5, 53.5, "{:.0f}", "set 2 RMSE reduction (%)")
P.save()
P.check_claims()
""")

nb.md("""
## Provenance

The campaign commit and the tcat-kinetics identity this notebook ran on (`tcat-campaign check`
compares them with the pins in `campaign.json`).
""")

nb.code("""
from tcat_ident.paper import print_provenance
print_provenance()
""")

if __name__ == "__main__":
    nb.main()
