#!/usr/bin/env bash
# Exploratory follow-ups to the confirmatory valence run. Restart the same command after an interruption.
set -euo pipefail
steps=("$@")
[[ ${#steps[@]} -eq 0 ]] && steps=(vectors "extract qwen15" "extract granite2" margins val_controls score_val test_eval analyze)
for step in "${steps[@]}"; do
    echo "=== $step ==="
    # shellcheck disable=SC2086
    scripts/cpu.sh -m platos_key.valence_followup $step 2>&1 | tee -a cache/valence-followup.log
done
