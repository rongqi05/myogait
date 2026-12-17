#!/usr/bin/env bash
# Stage-1 v5 equal-budget continuation on RTX 4090 (+50M steps from checkpoint_4882).
# Symmetric V5-A/V5-B launcher: only the default output directory and
# std_anneal_mode differ between the two files; every other parameter is
# identical.  No backslash line continuations (tmux-safe).
#
# Resume semantics verified:
#   total_timesteps_is_absolute defaults false -> target = base_global + 50M
#   reset_lr_schedule_on_resume=true -> optimizer LR schedule restarts at 0
#   lr=5e-5, lr_end=5e-6 over the new 50M budget (~2441 updates)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
PY="${PY:-$ROOT/.venv/bin/python}"
if [ ! -x "$PY" ]; then PY="$ROOT/.venv-train/bin/python"; fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="$ROOT/external/MuscleMimic:$ROOT/scripts:${PYTHONPATH:-}"

RESUME_FROM="${RESUME_FROM:-/root/musclemimic/runs/upstream_scratch_100m_squashed/checkpoints/f92d44f5d854/checkpoint_4882}"
SEED="${SEED:-0}"

RUN="${RUN:-$ROOT/runs/v5b_squashed_50m_anneal}"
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
ARGS+=("experiment.total_timesteps=50000000")
ARGS+=("experiment.lr=5e-5")
ARGS+=("experiment.lr_end=5e-6")
ARGS+=("experiment.anneal_lr=true")
ARGS+=("experiment.lr_schedule_type=linear")
ARGS+=("experiment.n_seeds=1")
ARGS+=("experiment.seeds=[$SEED]")
ARGS+=("experiment.validation.active=true")
ARGS+=("experiment.validation.num=5")
ARGS+=("experiment.validation.num_envs=4")
ARGS+=("experiment.validation.num_steps=200")
ARGS+=("experiment.validation.video_frequency=1000")
ARGS+=("experiment.max_checkpoints_to_keep=10")
ARGS+=("experiment.action_distribution=squashed_normal")
ARGS+=("+experiment.init_std=0.8")
ARGS+=("experiment.ppo_config.init_std=0.8")
ARGS+=("experiment.squashed_log_std_min=-3.0")
ARGS+=("experiment.squashed_log_std_max=0.5")
ARGS+=("experiment.std_anneal_mode=cosine")
ARGS+=("experiment.std_anneal_min_ratio=0.30")
ARGS+=("experiment.auto_resume=false")
ARGS+=("experiment.resume_from=$RESUME_FROM")
ARGS+=("experiment.reset_lr_schedule_on_resume=true")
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

echo "=== Stage-1 v5 continuation from $RESUME_FROM ==="
echo "run dir: $RUN"
echo "python: $PY"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" external/MuscleMimic/fullbody/experiment.py "${ARGS[@]}" "$@" 2>&1 | tee "$RUN/train.log"
