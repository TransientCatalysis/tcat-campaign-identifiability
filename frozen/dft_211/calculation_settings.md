# Calculation settings

Source: the `calc_params.json` file of each run (under `runs/<name>/`). Each file lists the settings of every
optimisation stage, keyed `"0"`, `"1"`, `"2"` (and `"3"` in five runs; see below). The structures and energies in
this deposit are from stage 2 (`sim_2.traj`). The table gives the stage-2 values.

`calc_params.json` does not name the DFT code. The trajectories record the calculator as "QE-ASE interface"
(Quantum ESPRESSO driven by ASE).

## Stage 2 (the stage behind the deposited energies)

| Setting (key in `calc_params.json`) | Slabs, clean and with adsorbate (42 runs) | Gas molecules (4 runs) |
|---|---|---|
| Exchange-correlation (`xc`) | PBE | PBE |
| Wavefunction cutoff (`pw`) | 500 eV (≈ 36.75 Ry) | 500 eV (≈ 36.75 Ry) |
| Density cutoff (`dw`) | 5000 eV (≈ 367.49 Ry) | 5000 eV (≈ 367.49 Ry) |
| k-points (`kpts`) | 4 x 4 x 1 | 1 x 1 x 1 |
| Smearing (`smearing`, `sigma`) | Gaussian, width 0.05 eV | Gaussian, width 0.05 eV |
| Spin polarisation (`spinpol`) | true | true |
| Dipole correction (`dipole.status`) | true | false |
| Force criterion (`fmax`) | 0.03 | 0.03 |
| SCF energy criterion (`convergence.energy`) | 1e-06 | 1e-06 |
| Bands (`nbands`) | -10 | -10 |
| Ionic dynamics (`ion_dynamics`) | ase3 | ase3 |

Units. `calc_params.json` does not state units. `pw`, `dw` and `sigma` are values at the ASE interface, in eV:
the archived driver passes them to the iEspresso ASE interface (ase-espresso), which divides by the Rydberg
when it writes the QE input (`ecutwfc`, `ecutrho`, `degauss`); see
https://github.com/lmmentel/ase-espresso/blob/91e7dc7dd75db4ec98ac10f60e0ada995ae8b75e/espresso/espresso.py#L1361-L1393.
So 500/5000 eV are the wavefunction/density cutoffs (≈ 36.75/367.49 Ry in QE), and 0.05 eV is the Gaussian
smearing width. The exact revision of the interface used for these runs is not recorded. `fmax` is in eV/Å.

Pseudopotentials: the UPF file names and the pseudopotential family are not verified; no file in this deposit
names them. Five runs (Ag H\*, Ag O\*, Au O\*, Rh O\*, Rh OH\*) carry a legacy `psppath` string,
`espresso_esp#pseudos#old`, which identifies a directory only, not the files in it.

## Where runs differ

The physical settings above are the same in all 42 slab runs. Only the SCF solver settings differ in stage 2:

| Runs | `convergence.mixing` | `convergence.diag` |
|---|---|---|
| 32 runs (all others) | 0.5 | david |
| Ag H\*, Ag O\*, Au O\* | 0.1 | david |
| Cu CO\*, Cu H2O\*, Cu H\*, Cu OH\*, Cu O\*; Rh O\*, Rh OH\* | 0.1 | cg |
| Gas molecules | 0.1 | david |

Other differences:
- Some files also record `alg` (BFGSLineSearch), `opt_args` and `pbc`; others omit them. Where stage-2 `pbc` is
  given for slabs (10 runs) it is `[true, true, false]`; for gas molecules it is `[false, false, false]`. The
  stored trajectories agree, except the five Cu adsorbate runs (CO\*, H2O\*, H\*, OH\*, O\*), which request
  `[true, true, false]` but store T T T (see README and `energies.csv`, columns `pbc_requested`, `pbc_stored`).
- Ag H\* and Ag O\* store the stages under a `params` key, with an extra `"restart": false`.
- The five Cu adsorbate runs (CO\*, H2O\*, H\*, OH\*, O\*) define a stage 3 with `xc` = BEEF-vdw. That stage is
  not part of this deposit: the deposited structures and energies are from stage 2, which is PBE in every run.
- Earlier stages differ: stage 0 uses `pw`/`dw` 450/4500 (32 runs) or 350/3500 (14 runs) and is not
  spin-polarised; stage 1 uses 500/5000 (32 runs) or 450/4500 (14 runs). Where `alg` is recorded it is
  BFGSLineSearch, except stage 0 of eight runs (Cu clean slab, Cu CO2\*, and the six Pd adsorbate runs),
  which records FIRE. The stage-2 trajectory headers of all 46 runs name BFGSLineSearch as the optimizer.
