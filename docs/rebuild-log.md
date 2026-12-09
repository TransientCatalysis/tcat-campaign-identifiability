# Rebuild log: TCAT regeneration of the identifiability paper (archived vs regenerated)


> This log records how the archived results of the original research code compared with the
> TCAT regeneration, and the decisions taken. It is the code-side companion of the paper's
> `backup/REMOVED_RESULTS.md`. Statuses are as of the dates given; the paper itself now reports
> only regenerated results (restructure of 2026-12-03).

AJ Medford, with Claude Code; 2026-11-25. Paper state: Overleaf `5c34964`. Inputs: rxnlab
`7ea461c` `papers/poster/` (archive SHA-256 `ecb8b113…095ffb4b`, the one you identified).

**Ruling (AJ):** keep the generating parameters; regenerate every clean signal with the current,
validated forward; reuse the archived standardized noise draws; refit with converged optimizers.
Archived rxnlab outputs are diagnostics only, not targets. Keep the text intact and update only
figures, tables and numbers; flag anything that changes a conclusion.

Nothing here has touched Overleaf. Code is a local, unpushed git working copy (this folder).

---

## 1. Where things stand

| Paper item | Status | Archived → regenerated | Conclusion |
|---|---|---|---|
| E1 data (500 K GC) | done | up to 4.12σ (CO, 100 g), 2.25σ (70 g) | — |
| E1 refit | done | χ² 37.13 → **17.21**, matches your CIRCX refit | — |
| E2 (450 K) | done | ≤ 0.26σ | unchanged |
| E4 (550 K front) | done | front earlier: CO exhausted by 3.5 g (archive 11%); 2.5–3.0 g move 1–4σ | see §3 |
| E9 Harrick ladders | done | ≤ 1e-8σ | unchanged |
| Fig. crossover | done | 0.989 / 0.844 at 0.0307 bar / max at 0.003 bar | unchanged |
| Fig. 2 FIM (8 designs) | done | eig 4.4e7 / 2.6 → **6.05e7 / 9.2e-7**; cond 1.68e7 → **6.6e13**; 500 K gas alone 2.90e7 / 4.19e-7 → 6.05e7 / 9.1e-7 | holds, more strongly (Ea2 stiff, Ea3 sloppy) |
| Front-loading (550 K) | done | the archived numbers use a **common σ = 0.005**: under that model TCAT gives diag 14.56, 9-v-9 **3.95–14.56**, projected **75.18**, subsets ≥ **12.70** (archived 14.55 / 3.95–14.55 / 73.02 / ≥ 11.99). Under the campaign GC law σ = max(0.01\|y\|, 1e-4): 6.77, 3.48–6.77, 42.36, ≥ 11.26 | holds; the front shift barely moves the gains, so the "halving" in circx-dev#8 was a noise-model difference. The draft (`bacf3e3`, L577) already reports both models correctly |
| Table 6 / Fig. 4a (L1, L3, L4) | done (15/15) | see §3 | **changes framing** |
| L2 (E1 + E8) | independent TCAT fit done (circx-dev#6) | known gain: two modes, ≈0.80–0.84 and 1.100 eV, ΔNLL 0.196 (CIRCX 0.192); free gain: single 0.806 eV | **E8 issue, §2** |
| Timescale ladder (RWGS) | done | 800 K: 25.1 / 45 s / x_CO 0.0194 → **28.0 / 87 s / 0.0097**; 750 K: 9.7 / 105 s → 9.9 / 162 s; 700 K: 3.7 / 314 s → 3.6 / 338 s; **650 K identical** | holds; 600–625 K now converge (§4) |
| RWGS data (Fig. rwgs_reconciled) | done, pending §4 | conversion at 20 g 12/22/28/34/36% → 11/18/24/31/34% | depends on §4 |
| RWGS fits (Table rwgs_v2, Fig. 4b) | done | per-T \|Δln k5\| ≤ 0.004 → **≤ 0.0049**; joint Ea5 error −0.0018/−0.0019 → **−0.0023** (both); R6 with prior −0.012 → **−0.43**; R6 no prior −0.288 → **−0.44**; R7 −0.439/−0.505 → **−0.55/−0.58** | R5 holds; **R6-with-prior row changes**, §4b |
| CO-ox Ea3 profile (Fig. profile_v2a) | done | upper crossing squared 0.848 → **0.8477**; censored 0.837 → **0.8372**; censored minimum at the 0.55 boundary; L3 flat (max Δ 0.05); clipped 2/57 gas, 15/48 bands | **unchanged** |
| RWGS Ea_R5 profile (Fig. profile_v2b) | done | quadratic [0.947,0.956] / [0.940,0.950], "no limit established" → **converged crossings [0.9496, 0.9575] with prior, [0.933, 0.9574] without** (lower limit ±0.001, see §4c); both contain 0.9518 | **conclusion changes: both 95% limits now established**, §4c |
| Isotope-switch appendix | **done** (notebook 07, `pipeline/harrick_coverage.py`) | independent numpy model (`tcat_ident.harrick`) vs circx-dev `benchmarks/harrick_isotope_switch` @ `9af4572`: seed-241126 draw exact; four fits k_des ≤ 3e-10 rel, profile ends ≤ 1e-12 rel, Hessian ends ~1e-6 (FD vs AD), 48 path limits ≤ 1e-8; 2×256 study: k_des ≤ 2e-6 rel, 7680/7680 coverage decisions identical; both figures redrawn from TCAT outputs with the vendored plot scripts | none; every appendix number registered (pnHarrick*) |
| Design-ambiguity appendix (22 fits, 231 pairs) | **not started** | no code in any repo | needs your code |
| `DesignAmbiguity.lean` | **checked in CI** (`formal/`, `.github/workflows/lean.yml`) | byte copy of Overleaf `c3b6d05`; all six theorems pass on Lean 4.19.0 with warnings as errors; none depends on any axiom | holds |
| Adjoint vs FD gradient check (cf08b9a / 4b9be48) | not started | statement about archived code | rewrite against the new forward? |
| CatMAP screening figure | **cut** (AJ, 2026-12-03) | Appendix B and `tab:catmap_comparison` are unreferenced from the main text | drop-in edits to Gabriel |
| Generating energies (provenance) | **rebuilt** (notebook 00a) | CO-ox: CatMAP tutorial-2 table (Falsig 2012; Angew. 2008) → least-squares TS scaling (refit = archived COEFF to 3e-9) → NIST Shomate gas G at 500 K (= archived G_GAS to 4e-5) → barriers; campaign truth = these rounded to 3 dp. RWGS: six (211) DFT records → ΔE (= raw `e_dft` differences to 3e-11) → `ef_svd` (E_C* −2.664678, E_O* 1.090237 for Rh) → BEP → Ea (= campaign, exact); all 42 `tbl:dft_energies` entries match `c3b6d05` | resolves L136 "absolute reference unresolved" for CO-ox. Open (Gabriel): who ran the (211) DFT and with what settings; O–H/HO–H BEP source (rxnlab cites the dissociation paper, not the (de)hydrogenation one); `rwgs_rh_data.json` provenance note ("NOT … DFT") is contradicted by the data |
| MBDoE Ea7 (31–57 meV, 3.34×, gain 1.000) | archived only | notebook 06 reads `frozen/results_mbdoe_ea7.json` (SHA matches) and recomputes D_s = 2.1215 and the gains (1.000 ×3, 3.337) from the archived matrix; that matrix uses inlet-inferred capacities, not 0.5/0.5 | not regenerated; needs a TCAT D_s calculation at equal capacities |

## 2. E8 carries no kinetic information (conclusion change; your view requested)

1. **CSTR units.** `forward_cspax._cstr` keeps gas in bar (`C_in = y * P_bar`), but adds
   `rhoa * W_cat / (N_A * V) * r` in mol m⁻³ s⁻¹. At 500 K, 1 bar ≈ 24 mol m⁻³, so the bed acts
   ≈ 24× larger. Physically consistent CSTR (V 12.5 mL, Q 60 mL/min, τ 12.5 s, 0.35 g):
   x_CO2 0.16 → 0.0041, θ_CO 0.985 → 0.989, prescribed τ_CO = θ/x·τ_res 76.9 s → ~3000 s.
2. **Labelled switch.** Explicit ¹²CO→¹³CO in the CSTR with the mechanism's own constants:
   CO* desorbs in 1.7e-11 s (k₋₁ 5.9e10 s⁻¹; desorption barrier 0.223 eV), so the surface label
   equals the gas label (max gap 1e-12) and both follow 1 − e^(−t/12.5 s) to 4 decimals; surface CO
   inventory is 0.4% of the gas CO holdup. E8 therefore measures the residence time, not Ea2/Ea3.
3. **No spec tweak rescues it.** Reaction-mediated CO* exchange needs k₁p_CO ≲ 2k₂p_O₂; with
   Ea1 = 0 and Ea2 = 0.981 eV CO wins by ~1e10 (hence CO poisoning). Scanning CO binding
   −0.22 → −1.6 eV (net reaction energy fixed) keeps desorption ≥ 1e11 × reaction while TOF
   collapses.
4. **Options:** (a, recommended) physical tracer model; L2 ≈ L1; CO oxidation becomes a second
   failure of the pool-storage criterion (large pool, but it exchanges with the gas far faster
   than the holdup); (b) keep the prescribed-τ observable as an explicitly hypothetical one;
   (c) drop E8/L2.
5. **Appendix consistency:** the isotope-switch appendix uses k_des = 0.015 s⁻¹; the main
   mechanism implies ~6e10 s⁻¹ at 500 K. Is it a separate CO model?

Affected text: L2 row of Table 6, Fig. design_obs(c), "in CO oxidation the class is decisive"
(§ exchange fluxes), matching Discussion/Conclusions sentences, Table reassembly row.

## 3. CO-oxidation progressive levels: the "recovered basin" picture changes

Converged MAP per start (scipy TRF), same priors, inits and data protocol as `refit_coox_v2.py`:

| Level | Ea2 per start | Ea3 per start (init) | χ²/N |
|---|---|---|---|
| L1 (E1) | 0.982, 0.983, 0.981, 0.960, 0.949 | 0.800 (0.802), 0.506 (0.508), 0.679 (0.679), 0.628 (0.628), 0.565 (0.565) | 0.5735, all five |
| L3 (E2+E4) | 1.0192 × 5 | 0.804, 0.508, 0.682, 0.628, 0.565 (= inits) | 1.0262, all five |
| L4 (+E9) | 1.0192 × 5 | 0.779, 0.508, 0.712, 0.792, 0.742 | 0.981 |

- **All starts reach the same χ² at every level.** The archive's spread of χ²/N (1.24 to 3.8e6)
  and its "n_rec 1/5 … 3/5" were unconverged Adam runs, not distinct basins.
- **Ea3 is not determined by any level:** it stays at its (prior-centred) start in L1 and L3 and
  moves only partly in L4. This agrees with the FIM (Ea3 sloppy) but replaces the
  "recovered-basin" reading of Table 6.
- **Ea2 in L3/L4 is 1.019 eV, a systematic +0.038 eV.** The protocol fits a T-independent
  Arrhenius ln A to data generated with an Eyring prefactor ln(kBT/h); the apparent barrier is
  Ea + ⟨kBT⟩ ≈ 0.981 + 0.04. This breaks the text's "Ea2 MAE below 0.02 eV" for the multi-T
  levels. Fix options: fit in Eyring form (consistent with the truth), or report the bias as a
  model-form effect. Your preference?

## 4. RWGS: archived site capacities are state-dependent (needs a decision)

- `CorrectedHomotopyForward.lambda0_root` takes `site_targets` from the per-site sums of a fresh
  `pssh_xl_fast` root at every call, so capacities change with T and gas state. Inferred *_s
  capacity at the feed: 0.528 (700 K), 0.597, 0.636, 0.686, 0.713 (800 K); the stored 650 K
  timescale root has 0.50 / 0.50. (At 750 K with *_s = 0.636 our forward reproduces the stored
  feed through-flux 0.0102899 s⁻¹ and θ_H2O* 7.646e-23, and the bed to ~1%.)
- `pssh_xl_fast` at `4b9be48` cannot run the 2-site mechanism under current JAX (it eliminates
  one species by a single site sum), so the exact archived capacities can't be regenerated here.
- **Provisional choice:** capacities fixed at 0.5 / 0.5 (total sites = ρ_a, split evenly), which
  reproduces the archived 650 K ladder row exactly. Please confirm the intended normalization (the
  paper says it is unspecified, L259).
- **600–625 K** now converge (R7 gross/net 1.4 / 1.2; GC S/N 6 / 4); the text says "no converged
  active branch at 600–625 K".
- **Profile data:** the Ea_R5 profile uses `rwgs_data_reconciled_preview.json`, a different noise
  draw from Fig. rwgs_reconciled's data. Kept as archived; worth unifying?

## 4b. RWGS joint fits: the Eyring prior does not recover R6

All ten stage-3 fits (5 starts × with/without prior) end at the same objective (0.4564). R5 is
recovered to −0.0023 eV in every case. With the prior, ln A6 and ln A7 sit exactly on Eyring but
Ea6 and Ea7 stay where they start (−0.29 to −0.57 and −0.41 to −0.60 eV): the prior acts only on
ln A, and the gas data are flat along Ea6/Ea7. The archived −0.012 eV for R6 with prior is
therefore not a recovery; it most likely reflects that run's start. Without the prior, ln A6 walks
to the −5 box edge as the paper says (−4.9), with Ea6 at −0.44 rather than −0.288. The message that
GC data leave R6/R7 undetermined stands; Table rwgs_v2's R6-with-prior entry and any sentence that
reads it as recovery need to change. (780 K per-T starts end at slightly different objectives,
17.13–17.24: local structure along the unidentified R6/R7 directions; R5 unaffected.)

## 4c. RWGS Ea_R5 profile: both 95% limits established

`pipeline/profile_rwgs.py` → `results/rwgs_profile_v3.json` (44 grid points, 0.005 eV spacing over
0.925–0.98 eV; threshold min + 3.84; linear interpolation between sampled points, no quadratic fit).

| | minimum (grid) | objective | lower | upper | width |
|---|---:|---:|---:|---:|---:|
| Eyring prefactor penalty | 0.955 | 215.65 | 0.9496 | 0.9575 | 0.008 |
| no penalty | 0.945 | 215.56 | 0.9327 | 0.9574 | 0.025 |

- Both intervals contain the generating value 0.9518 eV.
- High side is data-determined: penalized and unpenalized profiles agree to < 0.04 objective units
  from 0.96 eV up.
- The penalty matters only on the low side. Without it, ln A1 and ln A7 sit at the −10 and +10 bounds and the other
  prefactors move freely, letting R5 compensate to ~0.933 eV.
- Lower-limit check (`profile_rwgs.py 6 polish`, warm-started, max_nfev 400): 0.88 and 0.91 eV
  converged (282.58, 236.77); 0.925–0.94 eV fell by only 0.17–0.30 over 340 more evaluations
  (slow creep along a flat valley with ln A1, ln A7 at their bounds) and still hit the budget. The
  lower limit moved 0.9331 → 0.9327 eV; a further drop of 0.5 at 0.935 eV would move it by
  < 0.001 eV, so the unpenalized interval is [0.933 ± 0.001, 0.957]. Superseded points are kept
  under `runs_superseded`.
- The unpenalized point at 0.95 eV (217.30) sits above both neighbours (215.56, 215.64), so it is
  not at the profile minimum either; a lower true minimum near 0.95 eV would lower the threshold by
  a few tenths and move both crossings inward by < 0.001 eV.
- Cleanroom check (fresh clone of `0dc68f4`): generate_coox, generate_rwgs, e8_switch,
  front_loading, coverage_crossover, fim_coox, timescale_ladder and the profile data rerun in
  ~2.5 min; all outputs byte-identical except RWGS data / ladder (≤ 2e-10 relative, solver
  round-off). The long fits and profiles are checkpointed, not rerun.
- Same data protocol as the archived profile: `rwgs_data_reconciled_preview.json` draws reapplied to
  the regenerated truth (a different noise draw from the progressive fits).

Draft text affected (Overleaf `bacf3e3`): abstract L104 "Neither 95% profile limit was established
for the RWGS barrier"; §res_netrates L494–498 (quadratic intervals, "6.33 objective units",
"Neither interpolated width establishes 95% confidence limits"); Fig. profile_v2 caption (b) L572.

## 4d. RWGS forward validated against the CIRCX 80-digit reference

`pipeline/validate_circx_rwgs750.py` → `results/validate_circx_rwgs750_v3.json`, against circx-dev
`c3c5f67` `examples/validation/rwgs_750k/rwgs_750k_mp80.json` (SHA-256 00bceb27…f05af, pinned in the
script). TCAT run at the reference's archived capacities (0.36404/0.63596), 750 K, 10 bar, 1e-6 mol/s:

- rate constants: identical (max |Δ ln k| = 0, forward and reverse)
- inlet coverages: max abs 7e-18
- gas at the ten loadings: max rel 1.3e-11 (1.3e-9 σ)
- coverages: max abs 6.7e-12; net R5: max rel 2.3e-10

The equal-capacity truth the fits and profiles use is exported in the same schema for all five
temperatures (`pipeline/export_rwgs_reference.py` → `results/rwgs_equal_capacity_reference_v3.json`;
matches `rwgs_data_v3.json` y_true to 2.6e-12), as the validation input CIRCX asked for.

## 5. Methods changed (numerical, not model)

- CO-ox PFR: singular-perturbation Radau with JAX Jacobian, rtol 1e-10, eps 1e-8; identical to
  the circx-dev `tcat-reference-500K` reference (0.0σ at the paper loadings).
- RWGS PFR: single-cycle mechanism → one ODE in the reaction extent, implicit Radau rtol 1e-11 (the paper, L329, still says DOP853); surface by
  the archive's log-coverage Newton with site rows, fallback continuation in log partial pressure;
  physical (time-relaxation) λ = 0 root, then homotopy as archived.
- Fits: converged bounded TRF instead of fixed Adam budgets; failed forward evaluations rejected.
- Profiles: Brent (CO-ox, 1e-7 eV) and converged 13-D TRF (RWGS) nuisances; both squared-residual
  and censored likelihoods for the CO-ox clipped readings.
- The RWGS rates come from tcat-kinetics (2026-12-08): `compile_multisite_rates` on
  `specs/model-spec-rwgs-two-site-rh211.json` (schema 0.10.0, `mechanism.site_pairs`; 0.5 / 0.5
  split, random-mixing pair fractions 0.25, PI decision 2026-12-08), with each vacancy supplied
  from the campaign's log coverages. They equal the earlier hand-coded kernel to 1.2e-14 of the
  gross rate (`tests/test_rwgs_kernel.py`); no paper number changed. The log-coverage Newton,
  continuation, relaxation and PFR stay in `rwgs.py`: tcat-kinetics has no multi-site
  steady-state solver or bed.

## 6. Asks for you

1. E8: agree with §2? Option a/b/c?
2. CO-ox L3/L4 Ea2 bias: Eyring-form fit, or report the bias? (RWGS is not affected: its truth
   uses a T-independent ln A = ln(kB·750/h), so the Arrhenius fit form matches.)
3. RWGS site capacities: intended normalization?
4. Code/data for the isotope-switch appendix and the design-ambiguity library (22 fits).
5. Gradient-check paragraph and CatMAP figure: keep, rewrite, or cut?
6. Where to keep the frozen inputs: your circx `examples/validation/<case>/` with the campaign
   importing them by tag and SHA-256 (my suggestion), or here.

## Layout

`src/tcat_ident/coox.py`, `src/tcat_ident/rwgs.py` (forwards) · `pipeline/*.py` (one script per
result; each docstring states what is kept from the archive and what changed) · `results/*.json`
(outputs) · `frozen/` (archived inputs from rxnlab 7ea461c + `tcat_500K_truth.json` from circx-dev
12a65df, with `SHA256SUMS`). Environment: Python 3.11, JAX 0.10.2, NumPy 2.4.6, SciPy 1.17.1,
tcat-kinetics 38e6791 (TransientCatalysis, private).

## 2026-12-09: Fig. identifiability on the paper's experiments

An external reproduction test found that `pipeline/fim_coox.py` used the eight archived designs
of `scripts/fisher_information.py` (50:50 at 450/500/700 K, a 3% CO feed, constant sigma 0.005/0.02),
not the experiments the paper describes. It now evaluates E1 (500 K), E2 (450 K) and E4 (550 K)
with the paper's noise law, plus coverage readings at the same conditions reported separately.
Effect: eigenvalues 3.30e8 and 1.8e-3 eV^-2 (span about 11 decades, was about 14); the strong
direction is still R2 and the weak one R3; the weak eigenvalue is stable to 2.4% over steps
1e-6..1e-4 eV (the archived set varied by up to 1.5x). The 500 K data alone no longer give both
eigenvalues (E1 supplies 66% of the strong one; the sum's weak eigenvalue is about 120x E1's).
Coverage readings at the gas conditions raise the weak eigenvalue by 62% and leave its direction
unchanged.
