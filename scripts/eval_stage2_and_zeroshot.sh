#!/usr/bin/env bash
# Stage-2 / zero-shot consolidated evaluation.
#
# 1. CMU/120/120_19_straight: 32 uniform valid start steps in [0, 340] at
#    beta=0.0 (noise_scale=0.0) + 32 unseen seeds 100..131 at beta=1.0.
# 2. Every healthy cached CMU/KIT clip + Stroke50/TVC33/BWA04 and
#    Stroke50/TVC03/BWA6_knee80, paired beta=0.0 / beta=1.0.
#    Stroke50/TVC39/BWA03 is strictly forbidden (held-out test set).
#
# Usage:
#   bash scripts/eval_stage2_and_zeroshot.sh --checkpoint <ckpt> --out_dir <dir>
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="${PY:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$ROOT/.venv-train/bin/python"; fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="$ROOT/external/MuscleMimic:$ROOT/scripts:${PYTHONPATH:-}"

CHECKPOINT=""
OUT_DIR="$ROOT/runs/eval_stage2_zeroshot"
EVAL_SECONDS="${EVAL_SECONDS:-8}"
HORIZON_STEPS="${HORIZON_STEPS:-800}"
PAIR_SEED="${PAIR_SEED:-0}"
CACHE_ROOT="${GMR_CACHE_ROOT:-$HOME/.musclemimic/caches/AMASS/MyoFullBody/gmr}"

while [ $# -gt 0 ]; do
  case "$1" in
    --checkpoint)
      CHECKPOINT="$2"; shift 2;;
    --checkpoint=*)
      CHECKPOINT="${1#*=}"; shift;;
    --out_dir)
      OUT_DIR="$2"; shift 2;;
    --out_dir=*)
      OUT_DIR="${1#*=}"; shift;;
    --seconds)
      EVAL_SECONDS="$2"; shift 2;;
    --seconds=*)
      EVAL_SECONDS="${1#*=}"; shift;;
    --horizon)
      HORIZON_STEPS="$2"; shift 2;;
    --horizon=*)
      HORIZON_STEPS="${1#*=}"; shift;;
    --pair_seed)
      PAIR_SEED="$2"; shift 2;;
    --pair_seed=*)
      PAIR_SEED="${1#*=}"; shift;;
    --python)
      PY="$2"; shift 2;;
    --python=*)
      PY="${1#*=}"; shift;;
    -h|--help)
      sed -n '2,12p' "$0"; exit 0;;
    *)
      echo "ERROR: unknown argument: $1" >&2; exit 2;;
  esac
done

if [ -z "$CHECKPOINT" ]; then
  CHECKPOINT="$(find "$ROOT/runs/stage2_multihealthy_100m/checkpoints" -maxdepth 2 -type d -name 'checkpoint_*' 2>/dev/null | sort -V | tail -1 || true)"
  if [ -z "$CHECKPOINT" ]; then
    CHECKPOINT="$ROOT/artifacts/checkpoints/checkpoint_12500"
  fi
fi
if [ ! -e "$CHECKPOINT" ]; then
  echo "ERROR: checkpoint not found: $CHECKPOINT" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
echo "checkpoint: $CHECKPOINT"
echo "out_dir:    $OUT_DIR"
echo "cache_root: $CACHE_ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

run_eval() {
  "$PY" "$ROOT/scripts/eval_walk.py" "$@"
}

ZEROSHOT_CLIP="CMU/120/120_19_straight"
if [ ! -f "$CACHE_ROOT/$ZEROSHOT_CLIP.npz" ]; then
  echo "ERROR: zero-shot clip missing: $CACHE_ROOT/$ZEROSHOT_CLIP.npz" >&2
  exit 1
fi

START_STEPS=()
while IFS= read -r s; do
  [ -n "$s" ] && START_STEPS+=("$s")
done < <("$PY" -c 'for i in range(32): print(round(340 * i / 31))')
SEEDS_B1=()
for s in $(seq 100 131); do
  SEEDS_B1+=("$s")
done

echo "=== zero-shot CMU/120/120_19_straight: beta=0.0, 32 start steps in [0,340] ==="
for step in "${START_STEPS[@]}"; do
  echo "--- beta=0 start_step=$step ---"
  run_eval --checkpoint "$CHECKPOINT" --motion_path "$ZEROSHOT_CLIP" --mode stochastic --noise_scale 0.0 --seeds 0 --start_step "$step" --seconds "$EVAL_SECONDS" --horizon "$HORIZON_STEPS" --out_dir "$OUT_DIR/zeroshot_beta0/start_${step}"
done

echo "=== zero-shot CMU/120/120_19_straight: beta=1.0, unseen seeds 100..131 ==="
run_eval --checkpoint "$CHECKPOINT" --motion_path "$ZEROSHOT_CLIP" --mode stochastic --noise_scale 1.0 --seeds "${SEEDS_B1[@]}" --start_step 0 --seconds "$EVAL_SECONDS" --horizon "$HORIZON_STEPS" --out_dir "$OUT_DIR/zeroshot_beta1"

CLIPS=()
while IFS= read -r clip; do
  [ -n "$clip" ] && CLIPS+=("$clip")
done < <("$PY" "$ROOT/scripts/healthy_clips.py" --cache-root "$CACHE_ROOT" --format keys)
CLIPS+=("Stroke50/TVC33/BWA04" "Stroke50/TVC03/BWA6_knee80")

for clip in "${CLIPS[@]}"; do
  case "$clip" in
    *TVC39/BWA03*)
      echo "ERROR: held-out test clip Stroke50/TVC39/BWA03 must never be evaluated here" >&2
      exit 1;;
    *stitched*|*Stitched*)
      echo "ERROR: stitched clip must not be evaluated here: $clip" >&2
      exit 1;;
  esac
done

echo "=== paired beta=0.0 / beta=1.0 over ${#CLIPS[@]} healthy + protected reference clips ==="
for clip in "${CLIPS[@]}"; do
  if [ ! -f "$CACHE_ROOT/$clip.npz" ]; then
    echo "WARN: clip missing in cache, skipping: $clip" >&2
    continue
  fi
  echo "--- paired clip: $clip ---"
  run_eval --checkpoint "$CHECKPOINT" --motion_path "$clip" --mode stochastic --noise_scale 0.0 --seeds "$PAIR_SEED" --start_step 0 --seconds "$EVAL_SECONDS" --horizon "$HORIZON_STEPS" --out_dir "$OUT_DIR/clips_beta0/$clip"
  run_eval --checkpoint "$CHECKPOINT" --motion_path "$clip" --mode stochastic --noise_scale 1.0 --seeds "$PAIR_SEED" --start_step 0 --seconds "$EVAL_SECONDS" --horizon "$HORIZON_STEPS" --out_dir "$OUT_DIR/clips_beta1/$clip"
done

"$PY" "$ROOT/scripts/summarize_stage2_eval.py" --root "$OUT_DIR" --seconds "$EVAL_SECONDS" --checkpoint "$CHECKPOINT" --out-json "$OUT_DIR/stage2_eval_summary.json" --out-md "$OUT_DIR/stage2_eval_summary.md"
echo "=== done ==="
echo "summary JSON: $OUT_DIR/stage2_eval_summary.json"
echo "summary MD:   $OUT_DIR/stage2_eval_summary.md"
