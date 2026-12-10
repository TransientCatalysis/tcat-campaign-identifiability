"""The DFT structures in frozen/dft_211/ carry the energies the campaign uses.

Reads each .extxyz header without ASE and compares its stored final energy with
frozen/energies/cedar_211_energies.json; also verifies frozen/dft_211/SHA256SUMS.
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DFT = ROOT / "frozen" / "dft_211"
ENERGIES = json.loads((ROOT / "frozen" / "energies" / "cedar_211_energies.json").read_text())


def _header_energy(path):
    header = path.read_text().splitlines()[1]
    return float(re.search(r"(?:^|\s)energy=(\S+)", header).group(1))


def _campaign_energy(stem):
    metal, species = stem.split("__")
    if metal == "gas":
        return ENERGIES["gas"][species]["E_eV"]
    key = "*" if species == "x" else species.replace("x_", "*_")
    return ENERGIES["metals"][metal][key]["E_eV"]


def test_all_46_structures_match_campaign_energies():
    files = sorted((DFT / "structures").glob("*.extxyz"))
    assert len(files) == 46
    for f in files:
        assert abs(_header_energy(f) - _campaign_energy(f.stem)) < 1e-6, f.name


def test_checksums():
    for line in (DFT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((DFT / name).read_bytes()).hexdigest() == digest, name
