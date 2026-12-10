# Where things are

This index is for readers and agents looking for the source of any result in the paper.

| You want | Look in |
|---|---|
| Where a paper number comes from | `paper/paper_numbers.tex`: each macro's comment says what it is, and `results/paper_numbers/NN_*.json` names the notebook that registers it |
| Where a figure comes from | `pipeline/sync_paper.py` (`FIGURES`) maps each paper figure to `results/figures/`; the matching `figures/build_*_tcat.py` draws it from hash-checked inputs |
| The fixed inputs | `frozen/` and `frozen/SHA256SUMS`. Their origin is recorded in `frozen/energies/README.md` (input energies), `frozen/dft_211/README.md` (the DFT structures behind the (211) energies) and `frozen/circx/README.md` (CIRCX reference outputs, Harrick switch) |
| How a calculation is run | `pipeline/*.py`, whose docstrings give protocol and cost; the notebook named in the README table explains the result |
| The forward models | `src/tcat_ident/coox.py` (CO oxidation), `src/tcat_ident/rwgs.py` (RWGS: rates from tcat-kinetics on `specs/model-spec-rwgs-two-site-rh211.json`; surface solver and PFR in the campaign), `src/tcat_ident/harrick.py` (isotope switch). RWGS data generation and fits: `pipeline/generate_rwgs.py`, `pipeline/fit_rwgs.py` |
| Cross-engine checks (TCAT vs CIRCX) | `examples/08_verification.ipynb`; `pipeline/validate_circx_rwgs750.py` |
| What changed from the original calculations | `docs/rebuild-log.md` |
| Results removed from the paper | `backup/REMOVED_RESULTS.md` in the paper's Overleaf repository |
| Formal statements | `formal/` (Lean 4, built by `.github/workflows/lean.yml`) |
