"""Generate synthetic GC + SSITKA data for Medford CO oxidation inverse problem.

Uses cspax to run a forward PFR solve at known kinetic parameters,
then samples the trajectory + adds realistic noise to create synthetic
experimental data for validating the inverse problem.

Usage (from the campaign repository root):
    python frozen/energies/rxnlab_generate_medford_example.py

Archived from rxnlab 7ea461c scripts/generate_medford_example.py (MIT). Two
lines differ from the archived copy, both for the released layout: this usage
line and the output directory, which is now results/rxnlab_example/medford_co_ox/
under the campaign root (the archived script wrote into rxnlab's own
data/examples tree). The physics and constants are unchanged.
"""
import json
import numpy as np
import os

# ── True kinetic parameters (Medford CO ox, Pt/111, T=500K) ──
T = 500.0  # K
P = 1e5    # Pa
kB_eV = 8.617333262e-5
kBT = kB_eV * T
kBT_h = 1.380649e-23 * T / 6.62607015e-34

# CatMAP barriers for Pt (E_O=1.62, E_CO=1.70)
COEFF = np.array([
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.67384428, 0.67384428, 1.83304837],
    [1.43185233, 0.0, 3.1898893],
])
G_GAS = np.array([1.9231, 4.5281, 1.7445])
E_O, E_CO = 1.62, 1.70
Ef = COEFF @ np.array([E_O, E_CO, 1.0])
barriers = np.array([
    max(Ef[0] - G_GAS[0], 0.0),   # R1 fwd
    max(G_GAS[0] - Ef[0], 0.0),   # R1 rev
    max(Ef[3] - G_GAS[1], 0.0),   # R2 fwd
    max(Ef[3] - 2*Ef[1], 0.0),    # R2 rev
    max(Ef[2] - Ef[0] - Ef[1], 0.0),  # R3 fwd
    max(Ef[2] - G_GAS[2], 0.0),   # R3 rev
])
logk_true = np.log(kBT_h) - barriers / kBT

print("=" * 60)
print("Medford CO oxidation — synthetic data generation")
print("=" * 60)
print(f"T = {T} K, P = {P} Pa")
print(f"Barriers (eV): {barriers}")
print(f"logk_true: {logk_true}")

# ── Species ──
species = ['CO_g', 'O2_g', 'CO2_g', 'CO*_s', 'O*_s', '*_s']
nobs = 3
n_surf = 3

# ── Inlet ──
y_CO = 0.50   # mole fraction
y_O2 = 0.50
y_CO2 = 0.0
inlet = np.array([y_CO, y_O2, y_CO2])

# ── PFR solve at multiple catalyst masses ──
# We'll use the PSSH solver directly at each W point to generate a trajectory
# (simplified — in production this would use cspax.solve)
from cspax.mkm.pssh import pssh as pssh_cls
from cspax.mkm.pssh_fast import pssh_xl_fast
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

M_np = np.zeros((6, 6), dtype=np.float64)
M_np[0,0]=-1; M_np[5,0]=-1; M_np[3,0]=+1; M_np[:,1]=-M_np[:,0]
M_np[1,2]=-1; M_np[5,2]=-2; M_np[4,2]=+2; M_np[:,3]=-M_np[:,2]
M_np[3,4]=-1; M_np[4,4]=-1; M_np[2,4]=+1; M_np[5,4]=+2; M_np[:,5]=-M_np[:,4]

mkm = pssh_cls(jnp.array(M_np, dtype=jnp.float64), species)
logk_j = jnp.array(logk_true)

# Solve PSSH at the inlet
theta_init = jnp.ones(n_surf) / n_surf
x_state = jnp.concatenate([jnp.array(inlet), theta_init])
result = pssh_xl_fast(mkm, [logk_j], [x_state, T], n_iter=80, deflate=True)

theta_ss = np.array(result['x'][nobs:])
rates_ss = np.array(result['rates'])
tof_co2 = float(rates_ss[2])
resid = float(jnp.max(jnp.abs(result['residuals'])))

print(f"\nSteady-state coverages: CO*={theta_ss[0]:.4f}, O*={theta_ss[1]:.4f}, *={theta_ss[2]:.4f}")
print(f"TOF(CO2) = {tof_co2:.4e} s⁻¹")
print(f"PSSH residual = {resid:.2e}")

# ── Generate GC data at multiple W points ──
# For a PFR with constant coverages (PSSH), the gas composition changes linearly:
# dy_i/dW = r_i * rhoa / F_total
rhoa = 1.5e20  # sites/g
F_total = 1e-5  # mol/s total flow

W_points = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
n_W = len(W_points)

# Simplified PFR: at each W, solve PSSH with current gas composition
gas_trajectory = np.zeros((n_W, nobs))
surf_trajectory = np.zeros((n_W, n_surf))
gas_trajectory[0] = inlet
surf_trajectory[0] = theta_ss

y_gas = inlet.copy()
for k in range(1, n_W):
    dW = W_points[k] - W_points[k-1]
    # Solve PSSH at current gas composition
    x_state = jnp.concatenate([jnp.array(y_gas), jnp.array(surf_trajectory[k-1])])
    result = pssh_xl_fast(mkm, [logk_j], [x_state, T], n_iter=80)
    rates = np.array(result['rates'][:nobs])
    theta = np.array(result['x'][nobs:])

    # Euler step: dy/dW = rates * rhoa / F_total
    y_gas = y_gas + rates * rhoa / F_total * dW
    y_gas = np.maximum(y_gas, 0)  # no negative mole fractions

    gas_trajectory[k] = y_gas
    surf_trajectory[k] = theta

print(f"\nGas trajectory (CO, O2, CO2) at W={W_points[-1]}g:")
print(f"  {gas_trajectory[-1]}")

# ── Add noise to create synthetic GC data ──
np.random.seed(42)
noise_pct = 0.02  # 2% relative noise
noise_floor = 1e-4  # absolute floor

gc_measured = gas_trajectory.copy()
for i in range(n_W):
    for j in range(nobs):
        sigma = max(abs(gc_measured[i, j]) * noise_pct, noise_floor)
        gc_measured[i, j] += np.random.normal(0, sigma)

gc_measured = np.maximum(gc_measured, 0)  # no negative values

# ── SSITKA data (isotope transient at steady state) ──
# At PSSH steady state, switch 12CO → 13CO
# The 13CO2 signal rises with time constant tau_CO = theta_CO / TOF_CO2
tau_CO = theta_ss[0] / max(abs(tof_co2), 1e-30)
tau_O = theta_ss[1] / max(abs(tof_co2), 1e-30)  # O* residence time

t_ssitka = np.array([0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0])
# 13CO2 response: 1 - exp(-t/tau_CO)
ssitka_response_co2 = 1.0 - np.exp(-t_ssitka / max(tau_CO, 1e-30))

# Add noise
ssitka_noise = 0.03  # 3% absolute noise
ssitka_measured = ssitka_response_co2 + np.random.normal(0, ssitka_noise, len(t_ssitka))
ssitka_measured = np.clip(ssitka_measured, 0, 1)

print(f"\nSSITKA: tau_CO = {tau_CO:.4f} s, tau_O = {tau_O:.4e} s")

# ── Save data ──
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'rxnlab_example', 'medford_co_ox'); os.makedirs(os.path.join(out_dir, 'pfr'), exist_ok=True)

# PFR config + truth + GC data
pfr_data = {
    'mechanism': {
        'species': species,
        'nobs': nobs,
        'n_surf': n_surf,
        'n_rxn': 3,
        'reactions': [
            'CO_g + * -> CO*',
            'O2_g + 2* -> 2O*',
            'CO* + O* -> CO2_g + 2*',
        ],
    },
    'conditions': {
        'T_K': T,
        'P_Pa': P,
        'inlet': {'CO_g': y_CO, 'O2_g': y_O2, 'CO2_g': y_CO2},
        'rhoa': rhoa,
        'F_total_mol_s': F_total,
        'reactor': 'PFR',
    },
    'truth': {
        'logk': logk_true.tolist(),
        'barriers_eV': barriers.tolist(),
        'theta_ss': theta_ss.tolist(),
        'tof_co2_per_s': tof_co2,
    },
    'gc_data': {
        'W_points_g': W_points.tolist(),
        'species': ['CO_g', 'O2_g', 'CO2_g'],
        'y_measured': gc_measured.tolist(),
        'y_true': gas_trajectory.tolist(),
        'noise_pct': noise_pct,
        'noise_floor': noise_floor,
    },
    'ssitka_data': {
        'reactor': 'CSTR',
        't_switch_s': 0.0,
        't_points_s': t_ssitka.tolist(),
        'isotope_label': {'CO_g': '13CO_g'},
        'product_channel': 'CO2_g',
        'response_measured': ssitka_measured.tolist(),
        'response_true': ssitka_response_co2.tolist(),
        'tau_CO_s': tau_CO,
        'tau_O_s': tau_O,
        'noise_abs': ssitka_noise,
    },
}

with open(os.path.join(out_dir, 'pfr', 'data.json'), 'w') as f:
    json.dump(pfr_data, f, indent=2)

print(f"\nSaved to {out_dir}/pfr/data.json")
print("Done!")
