#!/usr/bin/env bash
# Single-factor 100M control run on RTX 4090: upstream PPO + SquashedNormal01.
#
# Identical to the official 100M upstream baseline (single reference
# CMU/120/120_19_straight, 1024 envs x num_steps 20, 32 minibatches,
# 1024x5 networks, lr 4e-4, validation.num 10, max_checkpoints_to_keep 15,
# seed 0, 100M timesteps), with ONLY the action distribution switched:
#   experiment.action_distribution=squashed_normal
#   experiment.init_std=0.8
#   experiment.squashed_log_std_min=-3.0
#   experiment.squashed_log_std_max=0.5
#
# Usage: bash scripts/run_upstream_100m_squashed.sh
# No backslash line continuations so it can be pasted/edited inside tmux.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="${PY:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$ROOT/.venv-train/bin/python"; fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="$ROOT/external/MuscleMimic:$ROOT/scripts:${PYTHONPATH:-}"

RUN="${RUN:-$ROOT/runs/upstream_scratch_100m_squashed}"
SEED="${SEED:-0}"
mkdir -p "$RUN"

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
ARGS+=("experiment.max_checkpoints_to_keep=15")
ARGS+=("experiment.action_distribution=squashed_normal")
ARGS+=("+experiment.init_std=0.8")
ARGS+=("experiment.ppo_config.init_std=0.8")
ARGS+=("experiment.squashed_log_std_min=-3.0")
ARGS+=("experiment.squashed_log_std_max=0.5")
ARGS+=("experiment.auto_resume=true")
ARGS+=("experiment.resume_from=null")
ARGS+=("+experiment.task_factory.params.amass_dataset_conf.rel_dataset_path=[CMU/120/120_19_straight]")
ARGS+=("experiment.task_factory.params.amass_dataset_conf.dataset_group=null")
ARGS+=("+experiment.task_factory.params.amass_dataset_conf.retargeting_method=gmr")
ARGS+=("+experiment.task_factory.params.amass_dataset_conf.gmr_config.offset_to_ground=false")
ARGS+=("+experiment.task_factory.params.amass_dataset_conf.gmr_config.skip_body_data=true")
ARGS+=("+experiment.validation.amass_dataset_conf.rel_dataset_path=[CMU/120/120_19_straight]")
ARGS+=("experiment.validation.amass_dataset_conf.dataset_group=null")
ARGS+=("+experiment.validation.amass_dataset_conf.retargeting_method=gmr")
ARGS+=("+experiment.validation.amass_dataset_conf.gmr_config.offset_to_ground=false")
ARGS+=("+experiment.validation.amass_dataset_conf.gmr_config.skip_body_data=true")
ARGS+=("experiment.checkpoint_root=$RUN/checkpoints")
ARGS+=("hydra.run.dir=$RUN/hydra")

echo "=== upstream 100M squashed_normal (single factor) ==="
echo "run dir: $RUN"
echo "python: $PY"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" external/MuscleMimic/fullbody/experiment.py "${ARGS[@]}" "$@" 2>&1 | tee "$RUN/train.log"
