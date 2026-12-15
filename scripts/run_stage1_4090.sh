#!/usr/bin/env bash
# One-click Stage-1 v2 healthy-slow-walking run on an RTX 4090 (24 GB).
#
# Defaults: 256 parallel MJX/warp envs, rollout 64, 20,000,000 total steps
# (~1221 PPO updates), full-body compact 583-dim obs, squashed Gaussian
# policies in (0,1) on all 354 muscles, mirror_prob=0.5, init_bias=-1.0,
# dead-zone lambda_pre=0.01, lr=1e-4 with linear annealing, epochs=1.
# Quick trend check: `UPDATES=300 OUT_DIR=runs/stage1_v2_4090_quick bash ...`
# (~5M steps, ~15 min).  After training it runs eval_hemi.py for beta=0.0
# (deterministic) and beta=1.0 (stochastic) and prints saturation/completion.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="${PY:-$ROOT/.venv/bin/python}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="$ROOT/external/MuscleMimic:$ROOT/scripts:${PYTHONPATH:-}"

NUM_ENVS="${NUM_ENVS:-256}"          # 4090 24 GB: 256-512 supported; 512 needs ~? memory
ROLLOUT_LEN="${ROLLOUT_LEN:-64}"
TOTAL_STEPS="${TOTAL_STEPS:-20000000}"
EPOCHS="${EPOCHS:-1}"
MINIBATCHES="${MINIBATCHES:-8}"
LR="${LR:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
LAMBDA_PRE="${LAMBDA_PRE:-0.01}"
INIT_BIAS="${INIT_BIAS:--1.0}"
KL_STOP="${KL_STOP:-0.06}"
GRAD_CLIP="${GRAD_CLIP:-0.5}"
MIRROR_PROB="${MIRROR_PROB:-0.5}"
SEED="${SEED:-0}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/stage1_v2_4090}"
SAVE_EVERY="${SAVE_EVERY:-100}"
# final evaluation defaults: override to evaluate more clips/seeds
EVAL_MOTIONS="${EVAL_MOTIONS:-CMU/120/120_19_straight CMU/136/136_01_poses}"
EVAL_SEEDS="${EVAL_SEEDS:-0 1 2 3}"
EVAL_SECONDS="${EVAL_SECONDS:-6.0}"

TRANS_PER_UPDATE=$(( NUM_ENVS * ROLLOUT_LEN ))
UPDATES="${UPDATES:-$(( (TOTAL_STEPS + TRANS_PER_UPDATE - 1) / TRANS_PER_UPDATE ))}"
mkdir -p "$OUT_DIR"
echo "=== Stage 1 on RTX 4090 ==="
echo "num_envs=$NUM_ENVS rollout_len=$ROLLOUT_LEN updates=$UPDATES total_steps=$(( TRANS_PER_UPDATE * UPDATES ))"
echo "out_dir=$OUT_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

echo "--- training ---"
"$PY" scripts/train_hemi_mjx.py \
  --num_envs "$NUM_ENVS" --rollout_len "$ROLLOUT_LEN" --updates "$UPDATES" \
  --epochs "$EPOCHS" --minibatches "$MINIBATCHES" --lr "$LR" --anneal_lr \
  --grad_clip "$GRAD_CLIP" --kl_stop "$KL_STOP" \
  --weight_decay "$WEIGHT_DECAY" --lambda_pre "$LAMBDA_PRE" --init_bias "$INIT_BIAS" \
  --mirror_prob "$MIRROR_PROB" --seed "$SEED" --save_every "$SAVE_EVERY" \
  --out_dir "$OUT_DIR" \
  "$@" 2>&1 | tee "$OUT_DIR/train.log"

CKPT="$OUT_DIR/hemi_policy.npz"
test -f "$CKPT"

echo "--- evaluation: beta=0.0 deterministic + beta=1.0 stochastic ---"
# shellcheck disable=SC2086
"$PY" scripts/eval_hemi.py \
  --checkpoint "$CKPT" \
  --motions $EVAL_MOTIONS \
  --seeds $EVAL_SEEDS \
  --betas 0.0 1.0 \
  --seconds "$EVAL_SECONDS" \
  --out "$OUT_DIR/eval_hemi.json" 2>&1 | tee "$OUT_DIR/eval.log"

echo "=== done. checkpoint: $CKPT; eval: $OUT_DIR/eval_hemi.json ==="
