#!/usr/bin/env bash
# Phase C2 Step 3: 32-unseen-seed evaluation battery for a residual head.
#
#   HEAD=runs/residual_c2_mjx/run_b1/residual_head_u300.npz bash scripts/run_c2_eval.sh
#
# Writes to runs/phaseC2/eval/<condition>/ (eval_walk.py layout).  Each condition
# is a separate process so they can be launched in parallel by the caller.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="external/MuscleMimic:scripts:${PYTHONPATH:-}"

PY="${PY:-.venv/bin/python}"
HEAD="${HEAD:-}"
OUT="${OUT:-runs/phaseC2/eval}"
SEEDS32="$(seq 100 131)"
SEEDS20="$(seq 0 19)"

run() {
  local name="$1"; shift
  echo "=== $name ==="
  timeout 2400 "$PY" scripts/eval_walk.py --out_dir "$OUT/$name" "$@"
  echo "--- done $name ---"
}

head_args=()
if [ -n "$HEAD" ]; then head_args=(--residual_head "$HEAD"); fi

# TVC03 / BWA6_knee80 (short 6.74 s clip -> completion == clip_end)
run knee80_res_b1 --motion_path Stroke50/TVC03/BWA6_knee80 --mode stochastic --noise_scale 1.0 \
    --seconds 8 --horizon 800 --seeds $SEEDS32 "${head_args[@]}"
run knee80_res_b0 --motion_path Stroke50/TVC03/BWA6_knee80 --mode stochastic --noise_scale 0.0 \
    --seconds 8 --horizon 800 --seeds $SEEDS32 "${head_args[@]}"
# TVC33 (20.3 s clip -> 8 s battery)
run tvc33_res_b1 --motion_path Stroke50/TVC33/BWA04 --mode stochastic --noise_scale 1.0 \
    --seconds 8 --horizon 800 --seeds $SEEDS32 "${head_args[@]}"
run tvc33_res_b0 --motion_path Stroke50/TVC33/BWA04 --mode stochastic --noise_scale 0.0 \
    --seconds 8 --horizon 800 --seeds $SEEDS32 "${head_args[@]}"
# TVC39 held-out patient
run tvc39_res_b1 --motion_path Stroke50/TVC39/BWA03 --mode stochastic --noise_scale 1.0 \
    --seconds 8 --horizon 800 --seeds $SEEDS32 "${head_args[@]}"
# CMU straight 10 s with left lower-limb F0 = 0.70 (Phase A1 protocol: seeds 0..19)
run cmu_a70_res --motion_path CMU/120/cmu120_19_straight_h000 --start_step 53 \
    --mode stochastic --noise_scale 1.0 --seconds 10 --horizon 1000 --f0_left_lower 0.70 \
    --seeds $SEEDS20 "${head_args[@]}"
