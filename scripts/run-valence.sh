#!/usr/bin/env bash
set -euo pipefail
mkdir -p cache results

echo "=== 1. Calibration & anchor states: qwen15 ==="
scripts/cpu.sh -m platos_key.valence_calibrate qwen15 2>&1 | tee -a cache/valence-qwen15.log

echo "=== 2. Calibration & anchor states: granite2 ==="
scripts/cpu.sh -m platos_key.valence_calibrate granite2 2>&1 | tee -a cache/valence-granite2.log

echo "=== 3. Score calibration gate ==="
scripts/cpu.sh -m platos_key.valence_calibrate score 2>&1 | tee -a cache/valence-cal-score.log

echo "=== 4. Freeze manifest & compute Procrustes geometry ==="
scripts/cpu.sh -m platos_key.valence_freeze 2>&1 | tee -a cache/valence-freeze.log

echo "=== 5. Fast forward-pass diagnostics (native-layer swaps, neutral KL, next-token margins) ==="
scripts/cpu.sh -m platos_key.valence_run fast_diagnostics 2>&1 | tee -a cache/valence-fast-diag.log

echo "=== 6. Validation control selection (30 draws x 40 prompts) ==="
scripts/cpu.sh -m platos_key.valence_run val_controls 2>&1 | tee -a cache/valence-val-controls.log
scripts/cpu.sh -m platos_key.valence_run score_val 2>&1 | tee -a cache/valence-score-val.log

echo "=== 7. Confirmatory test evaluation (primary + secondary, 240 prompts) ==="
scripts/cpu.sh -m platos_key.valence_run test_eval --tier all 2>&1 | tee -a cache/valence-test-eval.log

echo "=== 8. Score, bootstrap, blinded audit, figures & notes ==="
scripts/cpu.sh -m platos_key.valence_analyze 2>&1 | tee -a cache/valence-analyze.log
