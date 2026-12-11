# tcat-campaign-identifiability

Reproduction campaign for Gusmão, Yu & Medford, *Parameter identifiability in inverse
microkinetic modeling: a synthetic multimodal benchmark*, arXiv:2612.17205 (2026),
<https://arxiv.org/abs/2612.17205>. This release: v1.0.0, [doi:10.5281/zenodo.25062512](https://doi.org/10.5281/zenodo.25062512).

It covers two synthetic systems with known kinetics:
- CO oxidation on Pt (three steps);
- reverse water-gas shift on Rh(211) (seven steps).

For each, the notebooks ask which kinetic parameters gas, infrared and isotope-switch
measurements actually recover.

Every number, table and figure in the paper and its Supporting Information is produced here.
The paper typesets its numbers from `paper/paper_numbers.tex` and copies its figures from
`results/figures/`.

## What is in each notebook

| Notebook | Paper items | Cold run |
|---|---|---|
| [`00_mechanisms`](examples/00_mechanisms.ipynb) | Mechanism tables 1–2; SI Fig. S1, Table S3, stoichiometric rank | ~10 s |
| [`00a_input_energies`](examples/00a_input_energies.ipynb) | SI Tables S1–S2; provenance of the generating energies | ~10 s |
| [`01_synthetic`](examples/01_synthetic.ipynb) | Fig. 1 (CO-oxidation data, `figures/build_synthetic_tcat.py`); SI Fig. S2 (RWGS data, `figures/build_rwgs_capacities_tcat.py --single`); replay of the fixed noise draws | ~15 s |
| [`02_identifiability`](examples/02_identifiability.ipynb) | Fig. 2 (Fisher information); Fig. 5 (coverage vs CO pressure) | ~1 min |
| [`03_coox_recovery`](examples/03_coox_recovery.ipynb) | Table 5, Fig. 3a; 500 K isotope-switch fits (SI §S5) | ~15 s |
| [`04_rwgs_recovery`](examples/04_rwgs_recovery.ipynb) | Table 6, Fig. 3b | ~15 s |
| [`05_profiles`](examples/05_profiles.ipynb) | Fig. 4; R3 and R5 profile limits | ~3 min |
| [`06_design`](examples/06_design.ipynb) | Catalyst loading near the depletion front; Table 7 (RWGS turnover) | ~30 s |
| [`07_isotope_switch`](examples/07_isotope_switch.ipynb) | Table 8, Figs. 6–7; 2 × 256 repeated-noise study | ~1 min |
| [`08_verification`](examples/08_verification.ipynb) | Forward cross-checks against the independent CIRCX solver | ~1 min |

**Notebooks.** They are committed already executed. Each is written by
`examples/build_NN_*.py`: edit the builder, never the notebook. The builder executes the
notebook and checks every number its prose states against the executed value. A notebook
whose numbers drift fails instead of publishing.

**Pipeline.** Expensive calculations live in `pipeline/` and write to `results/`, where the
notebooks read them back. These include the multistart fits, the profiles and the
512-realization isotope study. Their outputs are committed.

## Run it

You need Python 3.11.

```bash
git clone https://github.com/TransientCatalysis/tcat-campaign-identifiability.git
cd tcat-campaign-identifiability
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r toolchain.txt
export OMP_NUM_THREADS=1

python examples/build_01_synthetic.py            # rebuild one notebook
python pipeline/export_paper_numbers.py --check  # every registered number matches paper_numbers.tex
```

### Rerunning a pipeline stage from scratch

The fit scripts resume from their committed checkpoints (the `.jsonl` beside each result), so
running `pipeline/fit_coox_levels.py` or `pipeline/fit_rwgs.py` as is reuses every stored fit
and reruns nothing; they say so on stderr. To rerun the fits, give a new output path (or pass
`--fresh`, which overwrites the committed checkpoint):

```bash
python pipeline/fit_coox_levels.py --procs 4 --out results/rerun/coox_levels.json
```

The figure scripts check the SHA-256 of the committed result they draw from, so a
regenerated result is refused by default. To draw from a rerun, copy it over the committed
file and set `TCAT_ALLOW_REPIN=1` (the mismatch becomes a warning), or update the digest in
the figure script. Then rebuild the notebook that reads it.

Approximate costs, from the CPU time each result file records:

| Script | Cost |
|---|---|
| `pipeline/harrick_coverage.py` | under a minute on six processes |
| `pipeline/fit_coox_levels.py` (Table 5) | about 1.8 CPU-hours; 60–70 min on 4 cores |
| `pipeline/fit_rwgs.py` (Table 6) | about 4 CPU-hours |
| `pipeline/polish_rwgs_profile.py`, `pipeline/converge_rwgs_lower.py` | tens of CPU-hours each |
| `pipeline/refine_coox_crossings.py` (R3 upper limits, Sec. 3.3) | about 10 CPU-hours; ~80 min on 8 cores (`--summarize` recomputes the crossings from the stored points in seconds) |
| `pipeline/profile_rwgs.py` (Fig. 4b) | about 225 CPU-hours (days on 8 cores) |

The other scripts take minutes or less.

**Reproducibility across machines.** Rerunning the multistart fits on another machine can
move individual starts along the flat directions of the objective (most visibly the R3
barrier in the gas-only fits), because a start may stop on scipy's step-size or
objective-change test before the gradient test. Each fit records its stop criterion in
`stop`. Fits that never leave their start or do not fit the data are not counted as `ok`.

### Paper tools

| Script | What it does |
|---|---|
| `pipeline/export_paper_numbers.py [--check]` | Writes `paper/paper_numbers.tex` from the numbers each notebook registers |
| `pipeline/sync_paper.py OVERLEAF_DIR [--check]` | Copies the figures and number macros into a checkout of the paper and records their hashes; `--check` fails on drift |
| `pipeline/lint_paper.py OVERLEAF_DIR` | Lists any decimal typed by hand into `main.tex` or `si.tex` |

## Layout

| Path | Contents |
|---|---|
| `frozen/` | Fixed inputs with `SHA256SUMS`: generating parameters, standardized noise draws, input energies, the 46 DFT structures behind the (211) energies (`frozen/dft_211/`), CIRCX reference outputs |
| `specs/` | Model specs: CO oxidation (one site type) and RWGS (two site types, `mechanism.site_pairs`) |
| `src/tcat_ident/` | Forward models on tcat-kinetics: CO oxidation (PFR, flow cell), RWGS (two-site rates from tcat-kinetics; steady-state surface and PFR solved here), the isotope switch |
| `pipeline/` | Data generation, fits, profiles, design and coverage studies, paper tools |
| `examples/` | Notebook builders and executed notebooks |
| `figures/` | Figure scripts (each hash-checks its inputs) |
| `results/` | Pipeline outputs, registered paper numbers, figures |
| `formal/` | Lean proof of the design-ambiguity lemmas (checked in CI) |
| `docs/` | [`INDEX.md`](docs/INDEX.md) (where everything is) and [`rebuild-log.md`](docs/rebuild-log.md) (archived vs regenerated) |

The generating parameters and the standardized noise draws are fixed inputs. Every synthetic
signal is computed with the current forward model, and every fit uses converged optimizers.
Outputs of the original research code are used only as diagnostics; `docs/rebuild-log.md`
records where they differed and why.

## License and citation

The code is MIT-licensed ([`LICENSE`](LICENSE)), and the data and documentation are CC BY 4.0.
`frozen/energies/catmap_tutorial2_energies.json` transcribes energies from the CatMAP tutorial
(GPL-3.0); it is distributed under the campaign's data license, with the CatMAP source and each
row's literature reference kept for attribution (see `frozen/energies/README.md`).

Please cite the paper and this repository ([`CITATION.cff`](CITATION.cff)).
