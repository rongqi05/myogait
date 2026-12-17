#!/usr/bin/env bash
# Stage 2: 100M from-scratch PPO on all healthy cached CMU/KIT clips.
#
# Built on the single-factor SquashedNormal01 setup (run_upstream_100m_squashed.sh)
# plus the 0005 cosine std-anneal schedule (std_anneal_min_ratio=0.25) and the
# lightweight validation config.  Healthy clips are auto-discovered from the
# local/cloud GMR cache (Stroke50 and stitched-derived clips excluded).
#
# Usage: bash scripts/run_stage2_multihealthy_100m.sh
# No backslash line continuations (tmux-safe).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="${PY:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$ROOT/.venv-train/bin/python"; fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="$ROOT/external/MuscleMimic:$ROOT/scripts:${PYTHONPATH:-}"

RUN="${RUN:-$ROOT/runs/stage2_multihealthy_100m}"
SEED="${SEED:-0}"
CACHE_ROOT="${GMR_CACHE_ROOT:-$HOME/.musclemimic/caches/AMASS/MyoFullBody/gmr}"
mkdir -p "$RUN"

HYDRA_CLIPS="$("$PY" "$ROOT/scripts/healthy_clips.py" --cache-root "$CACHE_ROOT" --format hydra)"
if [ "$HYDRA_CLIPS" = "[]" ] || [ -z "$HYDRA_CLIPS" ]; then
  echo "ERROR: no healthy CMU/KIT clips found under $CACHE_ROOT" >&2
  exit 1
fi
if printf '%s' "$HYDRA_CLIPS" | grep -qiE 'Stroke50|stitched'; then
  echo "ERROR: healthy clip list must exclude Stroke50 and stitched clips" >&2
  exit 1
fi
N_CLIPS="$("$PY" "$ROOT/scripts/healthy_clips.py" --cache-root "$CACHE_ROOT" --format keys | wc -l | tr -d ' ')"
echo "healthy clips: $N_CLIPS"
"$PY" "$ROOT/scripts/healthy_clips.py" --cache-root "$CACHE_ROOT" --format keys | tee "$RUN/healthy_clips.txt"

ARGS=()
ARGS+=("--config-name=conf_fullbody")
ARGS+=("wandb.mode=disabled")
ARGS+=("experiment.env_params.num_envs=1024")
ARGS+=("experiment.num_envs=1024")
ARGS+=("experiment.ppo_config.num_steps=20")
ARGS+=("experiment.ppo_config.num_minibatches=32")
ARGS+=("experiment.actor_hidden_layers=[1024,1024,1024,1024,1024]")
ARGS+=("experiment.critic_hidden_layers=[1024,1024,1024,1024,1024]")
ARGS+=("experiment.total_timesteps=100000000")
ARGS+=("experiment.lr=4e-4")
ARGS+=("experiment.n_seeds=1")
ARGS+=("experiment.seeds=[$SEED]")
ARGS+=("experiment.validation.active=true")
ARGS+=("experiment.validation.num=10")
ARGS+=("experiment.validation.num_envs=4")
ARGS+=("experiment.validation.num_steps=200")
ARGS+=("experiment.validation.video_frequency=1000")
ARGS+=("experiment.max_checkpoints_to_keep=15")
ARGS+=("experiment.action_distribution=squashed_normal")
ARGS+=("+experiment.init_std=0.8")
ARGS+=("experiment.ppo_config.init_std=0.8")
ARGS+=("experiment.squashed_log_std_min=-3.0")
ARGS+=("experiment.squashed_log_std_max=0.5")
ARGS+=("experiment.std_anneal_mode=cosine")
ARGS+=("experiment.std_anneal_min_ratio=0.25")
ARGS+=("experiment.auto_resume=true")
ARGS+=("experiment.resume_from=null")
ARGS+=("+experiment.task_factory.params.amass_dataset_conf.rel_dataset_path=$HYDRA_CLIPS")
ARGS+=("experiment.task_factory.params.amass_dataset_conf.dataset_group=null")
ARGS+=("+experiment.task_factory.params.amass_dataset_conf.retargeting_method=gmr")
ARGS+=("+experiment.task_factory.params.amass_dataset_conf.gmr_config.offset_to_ground=false")
ARGS+=("+experiment.task_factory.params.amass_dataset_conf.gmr_config.skip_body_data=true")
ARGS+=("experiment.validation.amass_dataset_conf.rel_dataset_path=$HYDRA_CLIPS")
ARGS+=("experiment.validation.amass_dataset_conf.dataset_group=null")
ARGS+=("+experiment.validation.amass_dataset_conf.retargeting_method=gmr")
ARGS+=("+experiment.validation.amass_dataset_conf.gmr_config.offset_to_ground=false")
ARGS+=("+experiment.validation.amass_dataset_conf.gmr_config.skip_body_data=true")
ARGS+=("experiment.checkpoint_root=$RUN/checkpoints")
ARGS+=("hydra.run.dir=$RUN/hydra")

echo "=== Stage 2 100M squashed_normal + cosine std anneal ==="
echo "run dir: $RUN"
echo "python: $PY"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" external/MuscleMimic/fullbody/experiment.py "${ARGS[@]}" "$@" 2>&1 | tee "$RUN/train.log"
