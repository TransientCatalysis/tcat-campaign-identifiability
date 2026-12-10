# Provenance of the generating energies

| File | Source | Role |
|---|---|---|
| `catmap_tutorial2_energies.json` | CatMAP tutorial 2 (`SUNCAT-Center/catmap` @ `ed04f91`, GPL-3.0), transcribed with each row's literature reference | CO-oxidation: Pt(111) O\* 1.62 and CO\* 1.70 eV, transition-state data for the scaling fits, gas formation energies and frequencies |
| `rxnlab_generate_medford_example.py` | rxnlab `7ea461c` `scripts/` (MIT; usage line and output directory updated for this repository) | the archived CO-oxidation generator; its `COEFF` and `G_GAS` constants are what notebook 00a reproduces. Kept as provenance: it imports cspax, which is not distributed, so the campaign does not run it |
| `rxnlab_reac_sources.json` | rxnlab `7ea461c` `rxnlab/data/thermo/` (MIT) | RWGS: six (211) records (Cu, Pd, Pt, Rh, Ag, Au) with raw DFT total energies (`e_dft`), SVD formation energies (`ef_svd`), reaction energies and BEP tags. Trimmed to those six records: rxnlab's file also carries Cu(111) literature sets (Grabow & Mavrikakis 2011, whose supplement is CC BY-NC 4.0, Hansen 2018, Schumann 2018 and others) that the campaign never reads and does not redistribute |
| `rxnlab_bep_classes.json` | rxnlab `7ea461c` `rxnlab/data/thermo/` (MIT) | BEP coefficients (alpha, beta) with the DOIs rxnlab records. Trimmed to the nine classes the campaign reads (R1–R7 and the paper's BEP table); the other rxnlab classes are not redistributed |
| `cedar_211_energies.json` | Gabriel Gusmão's archived Quantum ESPRESSO runs, `DFT/` run tree (extracted by `pipeline/extract_cedar_211.py`; the 46 selected final structures, trajectories and calculator settings are in `frozen/dft_211/`) | raw (211) slab, adsorbate and gas energies with run paths and settings; Rh matches `e_dft` exactly |

**Redistribution of the CatMAP-derived file (PI decision, 2026-12-07).** The CatMAP tutorial
energies were created by A. J. Medford, who holds the right to reproduce them; the transcription
in `catmap_tutorial2_energies.json` is distributed here under the campaign's data license, with
the CatMAP source and each row's literature reference retained for attribution.

NIST Shomate coefficients for CO, O2 and CO2 (24 numbers) are written out in notebook 00a, cited to
P. J. Linstrom and W. G. Mallard (eds.), NIST Chemistry WebBook, NIST Standard Reference Database Number 69,
doi:10.18434/T4D303 (PI decision 2026-12-06: keep them in the campaign with this citation).
Provenance of the O–H, HO–H and O–O BEP coefficients (resolved; note to the SI BEP table). rxnlab tags
these three rows with Wang et al. 2011b (Catal. Lett. 141, 370; doi 10.1007/s10562-010-0477-y),
but that paper tabulates only TS scaling (C–C, C–O, C–N, CHx–CO, N2, NO, O2) and Wang et al. 2011a
(doi 10.1039/c1cp20547a) has no matching row (checked 2026-12-03). The pairs are unweighted fits of
activation energy to reaction energy over archived Catalysis-Hub (211) records (Winther et al.
2019, doi 10.1038/s41597-019-0081-y): the eleven records behind each hydrogen-containing fit credit
Wang et al. 2011b, and the four O–O records credit Falsig et al. 2014 (doi 10.1007/s11244-013-0164-5).
The conversion to BEP form is the one footnoted in Gusmão's dissertation, Table 2.1 (hdl 1853/73210).
`rxnlab_bep_classes.json` states this source in its description (it previously named a
workstation path to the conversion notebook, which is not archived).
