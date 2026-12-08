"""Flag numbers typed by hand into the paper instead of coming from paper_numbers.tex macros.

    python pipeline/lint_paper.py OVERLEAF_DIR      # lists offending lines; exit 1 if any

Checks main.tex and si.tex. A number is allowed if it is part of a \\pn... macro, a whitelisted
input or definitional constant (WHITELIST, with the reason), or sits inside a label, ref, cite,
URL, length or column specification. A line ending in `% lint: literature` holds
literature constants and is skipped. Integers are ignored; only decimals are checked.
"""
import re
import sys
from pathlib import Path

# Definitional inputs and literature constants: they specify the synthetic experiments rather
# than report a result, so they are typed in the text. Each entry: value -> reason.
WHITELIST = {
    "0.01": "noise scale (absorbance; 1% relative), IR selection threshold, feed-fraction range",
    "0.50": "CO feed fraction range end",
    "0.5": "CO partial pressure / loading in a definition",
    "0.25": "loading range start",
    "0.1": "loading range start",
    "0.3": "MS exposure",
    "0.30": "MS exposure",
    "0.8": "O* band coefficient; MS channel offset",
    "1.0": "relative band height",
    "0.6": "relative band height",
    "0.0150": "Harrick generating k_des",
    "0.015": "Harrick generating k_des; MS cross-talk input",
    "0.20": "Harrick generating conversion",
    "0.65": "Harrick generating CO* fraction",
    "12.5": "residence time / cell volume (input)",
    "0.35": "catalyst mass (input)",
    "0.00": "barrierless adsorption",
    "3.84": "chi-square 95% threshold (definition)",
    "0.003": "rounding of the R5 error bound in prose (|dEa5| = 0.0023, pnRwgsFitEaFiveJoint)",
    "0.0025": "symlog axis threshold in a caption",
    "0.55": "profile scan range",
    "0.95": "profile scan range",
    "0.4": "rounded R6/R7 error range in prose (pnRwgsFit*DEa*)",
    "0.12": "MS response-matrix input", "0.88": "MS response-matrix input",
    "0.075": "IR response-matrix input", "0.055": "IR response-matrix input", "0.93": "IR response-matrix input",
    "4577.8": "empirical K correlation (literature form)", "4.33": "empirical K correlation",
    "1.4": "Monte Carlo standard error at 95% coverage (definition)",
}
STRIP = re.compile(r"\\(label|ref|cref|Cref|cite|url|includegraphics|externaldocument|input|SI)\{[^}]*\}|"
                   r"\\pn[A-Za-z]+|\{@\{[^}]*\}[^}]*\}|p\{[^}]*\}|P\{[^}]*\}|"
                   r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?|\[[^\]]*\]\{[^}]*\}|"
                   r"\\(setlength|fontsize|vspace|hspace|tabcolsep|arraystretch)[^ ]*|"
                   r"width=[^,\]}]*|-?\d+(\.\d+)?\\linewidth")
DECIMAL = re.compile(r"(?<![\w.])\d+\.\d+")


def lint(path):
    bad = []
    body = False
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        if raw.startswith("\\begin{document}"):
            body = True
        if not body:
            continue
        if "% lint: literature" in raw:  # literature constants, e.g. the BEP coefficients table
            continue
        line = re.sub(r"(?<!\\)%.*", "", raw)
        line = STRIP.sub(" ", line)
        for m in DECIMAL.finditer(line):
            if m.group() not in WHITELIST:
                bad.append((n, m.group(), raw.strip()[:110]))
    return bad


def main():
    overleaf = Path(sys.argv[1])
    total = 0
    for name in ("main.tex", "si.tex"):
        for n, num, text in lint(overleaf / name):
            print(f"{name}:{n}: {num}   {text}")
            total += 1
    print(f"{total} hand-typed decimal(s)")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
