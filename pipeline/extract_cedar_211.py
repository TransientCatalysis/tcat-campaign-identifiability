"""Extract the raw DFT total energies behind the RWGS (211) records from Gabriel's archived runs.

Source: DFT/ run tree of Gabriel Gusmão's archived calculations (Quantum ESPRESSO via
ASE; final stage PBE, 500 eV / 5000 eV cutoffs, 4x4x1 k-points, Gaussian smearing 0.05 eV,
spin-polarized, dipole correction, fmax 0.03 eV/A; 3x3 four-layer (211) slab, 10 A vacuum).
Selection rule = Gabriel's scrapper.py: per species, the least "SUCCESS: Total Energy: E; 2"
(stage-2) energy over all adsorption-site runs. Clean slab: metals/<M>/bulk/
4_cstr_layers2_repeat3+1+4_vacuum10 (stage 2). Gas molecules: DFT/molecules/<X>.

    python pipeline/extract_cedar_211.py <path to the DFT/ run tree>
Writes frozen/energies/cedar_211_energies.json (energies, source run paths, settings).
"""
import json, os, re, sys
from pathlib import Path

SOURCE = ("DFT/ run tree of Gabriel Gusmão's archived Quantum ESPRESSO calculations "
          "(run paths below are relative to it; public deposit pending)")
ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) != 2:
    sys.exit("usage: python pipeline/extract_cedar_211.py <path to the DFT/ run tree>")
BASE = Path(sys.argv[1])
PAT = re.compile(r"SUCCESS: Total Energy: ([-\d.]+); 2$")
METALS = ["Cu", "Pd", "Pt", "Rh", "Ag", "Au"]
ADS = {"CO*_s": "CO", "O*_s": "O", "OH*_s": "OH", "H*_h": "H", "H2O*_s": "H2O", "CO2*_s": "CO2"}
GAS = {"CO_g": "CO", "H2_g": "H2", "CO2_g": "CO2", "H2O_g": "H2O"}


def least(path):
    best = (float("inf"), None)
    for root, _, files in os.walk(path):
        if "__success__" in files and not os.path.basename(root).startswith("_"):
            for line in open(os.path.join(root, "__success__")):
                m = PAT.search(line.strip())
                if m and float(m.group(1)) < best[0]:
                    best = (float(m.group(1)), os.path.relpath(root, BASE))
    return best


out = {"source": SOURCE, "rule": __doc__,
       "gas": {}, "metals": {}}
for sp, d in GAS.items():
    e, p = least(BASE / "molecules" / d); out["gas"][sp] = {"E_eV": e, "run": p}
for m in METALS:
    rec = {}
    e, p = least(BASE / "metals" / m / "bulk" / "4_cstr_layers2_repeat3+1+4_vacuum10"); rec["*"] = {"E_eV": e, "run": p}
    for sp, d in ADS.items():
        e, p = least(BASE / "metals" / m / "slab" / "211_334" / d); rec[sp] = {"E_eV": e, "run": p}
    out["metals"][m] = rec
    print(m, {k: v["E_eV"] for k, v in rec.items()}, flush=True)
out["settings_example"] = json.loads(open(BASE / out["metals"]["Rh"]["CO*_s"]["run"] / "calc_params.json").read())
json.dump(out, open(ROOT / "frozen" / "energies" / "cedar_211_energies.json", "w"), indent=1, ensure_ascii=False)
