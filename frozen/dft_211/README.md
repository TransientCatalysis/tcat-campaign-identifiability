# DFT structures behind the (211) adsorption energies

This dataset holds the final relaxed structures behind the 46 DFT total energies used in
"Parameter identifiability in inverse microkinetic modeling: a synthetic multimodal benchmark"
(G. S. Gusmão, N.-K. Yu and A. J. Medford). The DFT calculations were run by G. S. Gusmão.

The 46 runs are:
- six metals (Cu, Pd, Pt, Rh, Ag, Au), each as a clean (211) slab and with one of six adsorbates
  (CO\*, O\*, OH\*, H\*, H2O\*, CO2\*): 42 runs;
- four gas molecules (CO, H2, CO2, H2O).

## How the runs were selected

Each run was relaxed in three stages (0, 1, 2) with Quantum ESPRESSO through ASE. Only stage 2, the final
stage, is used. For each metal and adsorbate, several adsorption sites were computed; the run kept is the one
with the lowest stage-2 energy. The clean slab and the gas molecules each have one run. The selected runs are
the ones listed in `../energies/cedar_211_energies.json`, the (211) energy file the campaign reads;
`tests/test_dft_structures.py` checks that every structure here carries that file's energy.

## Checks

These checks were made on the last frame of each `sim_2.traj` with ASE:
- Energy: all 46 last-frame energies equal the campaign values. The largest difference is 0.000 meV
  (`energies.csv`, column `diff_meV`). The energy compared is the stored final energy, defined in
  "Energies and forces" below.
- Slabs: 36 metal atoms (3×3, four layers). `FixAtoms` holds 18 atoms, and in every slab they are the
  18 lowest metal atoms.
- Forces: the largest constrained force (DFT plus ASE `Hookean` restraint forces, as the optimizer saw them)
  is 0.0295 eV/Å (Pt O\*). None exceeds 0.03 eV/Å. The raw DFT force on free atoms exceeds 0.03 eV/Å only for
  Pd CO2\* (0.035 eV/Å), whose CO2 ends at the 4.0 Å tether (`Hookean` rt = 4.0 Å, k = 2.5 eV/Å² to two
  surface atoms). No spring is stretched in any Rh structure.
- Restraint types: rt/k = 4.0/2.5 (adsorbate-to-surface tether), and 1.4/5.0 and 1.79/5.0
  (intra-adsorbate bond keepers).
- Vacuum (normal to the surface, from the lowest or highest metal atom to the cell boundary):
  Rh 10.00 / 9.97–10.08 Å; Cu 9.53 / 10.87–10.98 Å; Pd, Pt 10.34 / 9.39–9.53 Å;
  Ag, Au 10.93–10.96 / 8.34–8.51 Å.

Relaxed H\* site (neighbours within 1.9 Å; CN is the metal coordination of each neighbour):

| Metal | H–M distances (Å) | Site |
|---|---|---|
| Rh | 1.76, 1.76 (both CN 7) | bridge between two step-edge atoms |
| Pt | 1.76, 1.76 (CN 7) | edge bridge |
| Ag | 1.81, 1.81 (CN 7) | edge bridge |
| Au | 1.78, 1.78 (CN 7) | edge bridge |
| Cu | 1.72, 1.72 (CN 7), 1.83 (CN 9) | threefold hollow on the edge (two edge atoms + one below) |
| Pd | 1.78 (CN 9), 1.81, 1.81 (CN 10) | terrace threefold hollow |

## Energies and forces

ASE reports a frame's energy with the active constraints applied: the raw Quantum ESPRESSO (QE) energy plus
the energy of any stretched `Hookean` spring (0.5 k (r − rt)² for r > rt). The campaign values and the
`energy` in each `.extxyz` file are this stored final energy, with the springs exactly as archived in
`sim_2.traj`. The forces in the `.extxyz` files are the raw QE forces, with no `FixAtoms` or `Hookean`
adjustment.

The two energies differ in one run only. In Pd CO2\*, the CO2 ends past its 4.0 Å tether, and the stored
spring energy is 1.563 × 10⁻⁵ eV (0.01563 meV). In the other 37 restrained runs no spring is stretched in the
final frame, so the spring energy is zero and the stored energy equals the raw QE energy.

`energies.csv` gives, for every run:
- `E_final_eV`: stored final energy (equals `E_campaign_eV`);
- `energy_raw_qe_eV`: raw QE energy;
- `spring_energy_stored_eV`: their difference, the summed `Hookean` energy with springs as stored;
- three largest forces on free atoms (eV/Å): raw QE (`max_force_free_raw_eV_per_A`), with the springs as
  stored (`max_force_free_springs_stored_eV_per_A`), and with each distinct spring applied once
  (`max_force_free_springs_once_eV_per_A`). For Pd CO2\* these are 0.03533, 0.01446 and 0.02982; in every
  other run the three agree.

To reproduce both energies from a trajectory:

```python
from ase.io import read

atoms = read("runs/Pd__CO2x_s/sim_2.traj", index=-1)
e_stored = atoms.get_potential_energy()                       # raw QE + stored spring energy
e_raw = atoms.get_potential_energy(apply_constraint=False)    # raw QE
f_raw = atoms.get_forces(apply_constraint=False)              # raw QE forces
f_stored = atoms.get_forces()                                 # FixAtoms and springs as stored
```

The `.extxyz` header carries the same two numbers: `energy` (stored) and `energy_raw_qe`, plus
`spring_energy_stored`.

## Restraints as archived

The `sim_2.traj` headers list some `Hookean` restraints more than once (the same spring repeated), and ASE
applies each listed copy. The Cu clean slab carries 159 metal–metal springs (rt = 4.0 Å, k = 2.5 eV/Å²); no
other clean slab has restraints. Both are kept exactly as archived: the trajectories, `constraints.json` and
`calc_params.json` are unmodified copies. The `hookean_restraints` field of each `.extxyz` header lists each
distinct spring once.

## Periodic boundary conditions

`energies.csv` gives `pbc_requested` (from stage 2 of `calc_params.json`, blank if not given there) and
`pbc_stored` (from the trajectory and `.extxyz`).
- Gas molecules: requested F F F, stored F F F.
- Rh O\*, Rh OH\*, Ag H\*, Ag O\*, Au O\*: requested T T F, stored T T F.
- Cu CO\*, Cu H2O\*, Cu H\*, Cu OH\*, Cu O\*: requested T T F, stored T T T. These five runs also define an
  unused BEEF-vdW stage 3 in `calc_params.json`; the deposited results are stage 2, which is PBE.
- The other 32 slab runs: not given in `calc_params.json`, stored T T T.

## Files

- `structures/<Metal>__<species>.extxyz` and `structures/gas__<mol>.extxyz`: the final frame of stage 2.
  Each file holds the cell, `pbc`, positions, the stored final energy (`energy`, eV), the raw QE energy
  (`energy_raw_qe`), the stored spring energy, the raw QE forces (eV/Å), tags, initial magnetic moments,
  and a per-atom `fixed` flag (true for atoms held by `FixAtoms`). The `Hookean` restraints, where present,
  are listed in the `hookean_restraints` field of the header line.
- `runs/<name>/sim_2.traj`: the full stage-2 ASE trajectory, as written by the original run.
- `runs/<name>/calc_params.json`: the calculator settings of every stage.
- `runs/<name>/constraints.json`: the restraint definitions (38 runs; the other runs have none on file).
- `energies.csv`: one row per run: stored and raw QE energies, the campaign value and the difference,
  the stored spring energy, atom counts, three free-atom force maxima, requested and stored `pbc`, and the
  source run path in the original run tree.
- `calculation_settings.md`: the DFT settings found in `calc_params.json`.
- `SHA256SUMS`: checksums of all files.

Names: `x` in a folder name stands for `*` (an adsorbed species); `Pt__COx_s` is CO\* on Pt with site label
`s`, as in the campaign file. `Pt__x` is the clean Pt slab.

## Reading the files with ASE

```python
from ase.io import read

atoms = read("structures/Pt__COx_s.extxyz")
energy = atoms.get_potential_energy()   # stored final energy, eV (equals the campaign value)
e_raw = atoms.info["energy_raw_qe"]     # raw QE energy, eV
forces = atoms.get_forces()             # raw QE forces, eV/Å
fixed = atoms.arrays["fixed"]           # True where FixAtoms applied

traj = read("runs/Pt__COx_s/sim_2.traj", index=":")   # every stage-2 frame, with constraints
```

## License and citation

CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). See `LICENSE`.
Please cite the paper and this repository (`CITATION.cff` at the repository root).
