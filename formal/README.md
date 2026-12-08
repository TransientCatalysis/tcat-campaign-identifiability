# Lean companion: DesignAmbiguity.lean

`DesignAmbiguity.lean` is the file the paper cites in the experiment-information appendix
(`experiment_information.tex`). It is a byte copy of the Overleaf file at `c3b6d05`; `check.sh`
refuses to run if the two differ. It imports only Lean core, so no mathlib is needed.

```sh
# with elan installed (https://github.com/leanprover/elan); elan picks Lean 4.19.0 from lean-toolchain
bash formal/check.sh
```

The check treats warnings as errors and prints the axioms each of the six theorems depends on.
CI runs it on every push (`.github/workflows/lean.yml`). Toolchain pin matches CIRCX's
`tests/identifiability/formal` (Lean 4.19.0).
