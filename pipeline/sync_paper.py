"""Copy the paper's figures and number macros from this campaign into the Overleaf checkout.

    python pipeline/sync_paper.py OVERLEAF_DIR          # copy, and write images/SOURCES.txt
    python pipeline/sync_paper.py OVERLEAF_DIR --check  # exit 1 if any copy differs from the campaign

Every figure in main.tex and si.tex comes from results/figures/ here, under the same file name,
and every number comes from paper/paper_numbers.tex (pipeline/export_paper_numbers.py).
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = [  # (campaign file under results/figures, used in)
    ("synthetic_data_panels_tcat.pdf", "main"),
    ("identifiability_hierarchy_tcat.pdf", "main"),
    ("progressive_recovery_tcat.pdf", "main"),
    ("profile_likelihood_tcat.pdf", "main"),
    ("coverage_crossover_tcat.pdf", "main"),
    ("harrick_rate_and_path.pdf", "main"),
    ("harrick_sampling_design.pdf", "main"),
    ("rwgs_seven_step_cycle_tcat.pdf", "si"),
    ("rwgs_data_tcat.pdf", "si"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs(overleaf):
    yield ROOT / "paper" / "paper_numbers.tex", overleaf / "paper_numbers.tex"
    for name, _ in FIGURES:
        yield ROOT / "results" / "figures" / name, overleaf / "images" / name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overleaf", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    drift = []
    for src, dst in pairs(args.overleaf):
        if not src.exists():
            sys.exit(f"missing campaign output {src.relative_to(ROOT)}; run its notebook first")
        if args.check:
            if not dst.exists() or sha(src) != sha(dst):
                drift.append(str(dst.relative_to(args.overleaf)))
        else:
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
    if args.check:
        if drift:
            sys.exit("out of date in the Overleaf checkout: " + ", ".join(drift))
        print("Overleaf figures and numbers match the campaign")
        return
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"],
                           capture_output=True, text=True).stdout.strip()
    lines = [f"# Copied by tcat-campaign-identifiability pipeline/sync_paper.py at {head}"
             + (" (uncommitted changes)" if dirty else ""),
             "# Do not edit these files here; rebuild them in the campaign and re-sync.", ""]
    lines += [f"{sha(dst)}  {dst.relative_to(args.overleaf)}" for _, dst in pairs(args.overleaf)]
    (args.overleaf / "images" / "SOURCES.txt").write_text("\n".join(lines) + "\n")
    print(f"synced {len(FIGURES)} figures and paper_numbers.tex from {head}")


if __name__ == "__main__":
    main()
