#!/usr/bin/env bash
# A2: action-noise-scale scan on the three key policies, then 32 unseen seeds.
#
#   u_t = mu(s_t) + beta * sigma(s_t) * eps_t      (--noise_scale)
#
# Phase 1: beta in {0.0, 0.25, 0.50, 0.75, 1.00} x 3 checkpoints x seeds 0..7
# Phase 2: seeds 100..131 (never used for any selection so far) at beta=1.0
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=external/MuscleMimic:scripts
PY=".venv/bin/python"
MOTION="--motion_path Stroke50/TVC03/BWA6_knee80 --seconds 8 --horizon 800 --mode stochastic"

FROZEN=artifacts/checkpoints/checkpoint_12500
C2=../runs/finetune/obs2421_a_32x64_600u/checkpoints/261214T075309-pid23712-184949/checkpoint_199
A2=../runs/finetune/arm2a_2421live_400u/checkpoints/261214T092057-pid61165-59332e/checkpoint_399
C2=$(realpath runs/finetune/obs2421_a_32x64_600u/checkpoints/261214T075309-pid23712-184949/checkpoint_199)
A2=$(realpath runs/finetune/arm2a_2421live_400u/checkpoints/261214T092057-pid61165-59332e/checkpoint_399)

echo "=== phase 1: beta scan, seeds 0-7 ==="
for beta in 0.00 0.25 0.50 0.75 1.00; do
  for arm in frozen:$FROZEN phase2c200:$C2 arm2a400:$A2; do
    name="${arm%%:*}"; ck="${arm##*:}"
    $PY scripts/eval_walk.py $MOTION --checkpoint "$ck" --noise_scale "$beta" \
      --seeds 0 1 2 3 4 5 6 7 --out_dir "runs/beta_scan/b${beta}_${name}" 2>&1 | tail -2
  done
done

echo "=== phase 2: 32 unseen seeds 100-131 at beta=1.0 ==="
for arm in phase2c200:$C2 arm2a400:$A2; do
  name="${arm%%:*}"; ck="${arm##*:}"
  $PY scripts/eval_walk.py $MOTION --checkpoint "$ck" --noise_scale 1.0 \
    --seeds $(seq 100 131) --out_dir "runs/beta_scan/new32_${name}" 2>&1 | tail -2
done
echo "ALL DONE"
