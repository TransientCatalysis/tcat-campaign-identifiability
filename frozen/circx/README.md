# CIRCX reference fixtures (read-only copies)

Source: **circx v0.1.0** ([github.com/gusmaogabriels/circx](https://github.com/gusmaogabriels/circx),
tag `v0.1.0`, commit `ed4f5ff523659e1998694e985131c7379d3dadf6`; version DOI
[10.5281/zenodo.24916796](https://doi.org/10.5281/zenodo.24916796); MIT).

Every file below is byte-identical to the file listed in circx's
[`examples/validation/paper-reference-sha256.txt`](https://github.com/gusmaogabriels/circx/blob/ed4f5ff523659e1998694e985131c7379d3dadf6/examples/validation/paper-reference-sha256.txt)
at that commit (manifest SHA-256 `dbeea18bc4b053ed447b88cc04403969f73667f2a68eca0adb74dab2fbc0a7d1`;
17 of 17 files checked 2026-12-07). The copies were first taken from the private development
repository before the release; the public release reproduces them unchanged.

| File here | Path in circx v0.1.0 | Used by |
|---|---|---|
| `rwgs_750k_mp80.json` | `examples/validation/rwgs_750k/rwgs_750k_mp80.json` (80-digit RWGS reference, archived capacities) | notebook 08, `pipeline/validate_circx_rwgs750.py` |
| `harrick_cell.json`, `harrick_path.csv`, `harrick_signals.csv` | `tests/identifiability/data/` | notebook 07 (Harrick forward) |
| `test_harrick.py` | `examples/validation/harrick_500k/historical/test_harrick.py` | notebook 07 (Harrick forward) |
| `harrick/` (observations, results, profiles, path limits, trajectories, cadence, both seeds' repeated-noise files; own `SHA256SUMS`) | `benchmarks/harrick_isotope_switch/results/` | notebook 07 (Harrick inverse cross-check); `figures/plot_harrick_*.py` vendored unchanged from circx |
| `../circx-e8/results.json`, `../circx-e8/signal-comparison.json` (and that folder's README) | `examples/validation/e8_500k/` | notebook 07 (E8 contrast) |

The dense E1 table `frozen/tcat_500K_truth.json` is TCAT's own; circx checked its release against
it (SHA-256 `36a069d419d1295020ca8175af1a8d204cfe48a2133c218735f9246053f30f48`).

`SHA256SUMS` lists the digests of the copies; the notebooks check them before use.
