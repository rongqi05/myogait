#!/usr/bin/env bash
# Re-run the unilateral lower-limb weakness baseline with the CORRECTED F0
# parameter (actuator_gainprm[:, 2]; see scripts/check_f0_groups.py).
#
# The 2026-12 earlier version of this experiment scaled gainprm[:, 0], which is a
# force-length parameter, not F0, so its "30 % weaker" label was wrong.
#
# Protocol identical to runs/f0_ablation/{A,C}: frozen checkpoint_12500,
# CMU/120/cmu120_19_straight_h000, --start_step 53, 10 s, stochastic, seeds 0-19,
# left lower limb only (40 left-leg muscles; right side and torso untouched).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=external/MuscleMimic:scripts
PY=".venv/bin/python"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19}"
BASE="--motion_path CMU/120/cmu120_19_straight_h000 --start_step 53 --seconds 10 --mode stochastic --checkpoint artifacts/checkpoints/checkpoint_12500"
OUT="${OUT:-runs/f0_ablation_fixed}"

run () {
    local name="$1"; shift
    echo "########## $name ##########"
    $PY scripts/eval_walk.py $BASE --seeds $SEEDS --out_dir "$OUT/$name" "$@" 2>&1 | tail -6
}

run F10
run F085 --f0_left_lower 0.85
run F070 --f0_left_lower 0.70
echo "ALL DONE"
