#!/usr/bin/env bash
# Check DesignAmbiguity.lean (paper appendix app:experiment_information) with the pinned Lean.
# Needs only Lean core (the file imports Init). Warnings are errors; prints each theorem's axioms.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here"
expected=c0b0638ac5a38ef8b27899be90832fec336f953790c67055b08dbff8eb3ee49d  # Overleaf c3b6d05
got=$(shasum -a 256 DesignAmbiguity.lean 2>/dev/null || sha256sum DesignAmbiguity.lean)
[[ "${got%% *}" == "$expected" ]] || { echo "DesignAmbiguity.lean differs from the paper copy (${got%% *})" >&2; exit 1; }
lean --version | grep -q 'version 4.19.0' || { echo "need Lean 4.19.0 (elan reads ./lean-toolchain)" >&2; exit 1; }
{ cat DesignAmbiguity.lean; echo
  for t in width_antitone zero_width_iff redundant_channel retained_settings_refine \
           rwgs_stationary_net_rates equal_net_after_exchange; do echo "#print axioms DesignAmbiguity.$t"; done
} > /tmp/DesignAmbiguityAudit.lean
lean -DwarningAsError=true /tmp/DesignAmbiguityAudit.lean
echo "DesignAmbiguity Lean check passed"
