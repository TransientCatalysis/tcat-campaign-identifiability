"""Paper numbers: every value the manuscript prints, registered by the notebook that computes it.

`PaperClaims.number(macro, value, lo, hi, fmt)` does two things:
  * registers a claim (tcat_campaign.claims.ClaimRegister), so `check_claims()` fails the
    notebook if the executed value leaves the band; and
  * records the formatted text under a LaTeX macro name.
`save()` writes results/paper_numbers/<notebook>.json; pipeline/export_paper_numbers.py
collects every notebook's file into paper/paper_numbers.tex (one \\newcommand per number),
which main.tex can \\input.

Bands are LITERALS taken from the precision the paper prints (e.g. 0.9495..0.9505 for
"0.950"), never computed from the value they band.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from tcat_campaign.claims import ClaimRegister

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "paper_numbers"
_MACRO = re.compile(r"^[A-Za-z]+$")


class PaperClaims(ClaimRegister):
    def __init__(self, notebook: str):
        super().__init__()
        self.notebook = notebook
        self.numbers: dict[str, dict] = {}

    def number(self, macro: str, value, lo, hi, fmt: str = "{:.3f}", what: str | None = None) -> str:
        if not _MACRO.match(macro):
            raise ValueError(f"LaTeX macro names are letters only: {macro!r}")
        if macro in self.numbers:
            raise ValueError(f"macro registered twice: {macro}")
        self.claim(what or macro, value, lo, hi)
        text = fmt.format(float(value))
        self.numbers[macro] = {"text": text, "value": float(value), "band": [lo, hi],
                               "what": what or macro, "notebook": self.notebook}
        return text

    def save(self) -> Path:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{self.notebook}.json"
        path.write_text(json.dumps(self.numbers, indent=1, sort_keys=True) + "\n")
        return path


# The code behind a notebook's numbers: the campaign's own sources and inputs, not its
# outputs (results/ and the executed notebooks are rewritten while the builders run).
_CODE_PATHS = ("src", "pipeline", "frozen", "specs", "figures", "toolchain.txt",
               ":(glob)examples/build_*.py")


def print_provenance() -> None:
    """Print the campaign commit and the library identity this notebook ran on.

    `tcat-campaign check` reads these lines: `git_sha` must name a recoverable commit
    (`dirty` when any of the code paths has uncommitted changes), and the tcat-kinetics
    identity must equal the pin in campaign.json.
    """
    import subprocess
    from tcat_campaign.record import library_identity

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True, check=True).stdout.strip()

    sha = git("rev-parse", "--short=7", "HEAD")
    if git("status", "--porcelain", "--", *_CODE_PATHS):
        sha = "dirty"
    print(f"git_sha        {sha}")
    print(f"tcat-kinetics  {library_identity('tcat_kinetics')}")
