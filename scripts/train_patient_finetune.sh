#!/usr/bin/env bash
# Short finetune of the official mm-10m-2 policy on ONE patient reference.
#
# Deliberate choices:
#   * resume_from the official checkpoint and auto_resume=false, so a fresh run
#     can never silently continue an older experiment and never overwrite it;
#   * reset_lr_schedule_on_resume=true - the official run annealed a linear
#     schedule to its 2.05e9-step budget, so resuming without resetting would
#     restart at ~min_lr and learn nothing;
#   * reward, network, num_steps and muscle definition untouched: only the
#     reference changes, which keeps "did the gait improve" separable from
#     "did the reward change";
#   * no `|| true`: a failed run must show up in the exit code and the log.
#
# Measured on this laptop: 512 envs -> 6.99 GB peak VRAM, so the default 256
# leaves headroom on an 8 GB card. One update takes ~4 s.
#
#   MOTION=Stroke50/TVC03/BWA6 UPDATES=20 bash scripts/train_patient_finetune.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="external/MuscleMimic:${PYTHONPATH:-}"

MOTION="${MOTION:-Stroke50/TVC03/BWA6}"
# One or more motions, whitespace- or comma-separated ("a b" / "a,b"): turned
# into the Hydra list literal [a,b] for rel_dataset_path and into a path-safe tag.
IFS=', ' read -r -a MOTION_ARR <<< "$MOTION"
MOTION_LIST="[$(IFS=,; echo "${MOTION_ARR[*]}")]"
NENV="${NENV:-256}"; STEPS="${STEPS:-20}"; UPDATES="${UPDATES:-20}"
MINIBATCHES="${MINIBATCHES:-16}"
LR="${LR:-4e-4}"   # the official value; finetuning a converged policy may need less
RESUME="${RESUME:-$PWD/artifacts/checkpoints/checkpoint_12500}"
# Historical finetune config: a gated residual head on top of the official
# network (+experiment.use_residual=true, residual_type=gated).  Set
# USE_RESIDUAL=0 to keep the upstream architecture untouched (from-scratch runs,
# and anything that must match conf_fullbody.yaml exactly).
USE_RESIDUAL="${USE_RESIDUAL:-1}"
# The single-joint reward gate tried on 2026-12-09 was withdrawn (see
# reports/policy_finetune_attempts.md §2): it moved the right-knee error by -0.14 % and
# cost one fall. This launcher therefore targets the unmodified upstream reward.
# To re-run that experiment, apply patches/apply_mimic_gate.sh first and add
#   experiment.env_params.reward_params.joint_track_gate_joint=knee_angle_r
#   experiment.env_params.reward_params.joint_track_gate_lambda=0.15
#   experiment.env_params.reward_params.joint_track_gate_sigma_deg=10.0
# through EXTRA_ARGS below.
SEED="${SEED:-0}"
# Extra Hydra overrides appended verbatim, one flag per shell word. Used to
# re-create the withdrawn gate experiment without editing this script:
#   EXTRA_ARGS="experiment.env_params.reward_params.joint_track_gate_joint=knee_angle_r \
#               experiment.env_params.reward_params.joint_track_gate_lambda=0.15 \
#               experiment.env_params.reward_params.joint_track_gate_sigma_deg=10.0"
EXTRA_ARGS_ARR=()
if [ -n "${EXTRA_ARGS:-}" ]; then
  read -r -a EXTRA_ARGS_ARR <<< "$EXTRA_ARGS"
fi
# ppo.py derives validation_interval = updates // validation.num, so validation.num
# may never exceed the number of updates or that integer division is by zero.
VNUM=$(( UPDATES < 2 ? 1 : 2 ))
TAG="${TAG:-$(echo "$MOTION_LIST" | tr '/,[] ' '_____' | sed 's/^_*//; s/_*$//')}"
RUN="${RUN:-$PWD/runs/finetune/${TAG}_${NENV}x${STEPS}_${UPDATES}u}"
RESIDUAL_ARGS=()
if [ "$USE_RESIDUAL" = "1" ]; then
  RESIDUAL_ARGS=(+experiment.use_residual=true +experiment.residual_type=gated
                 +experiment.residual_gate_init=-2.0)
fi
mkdir -p "$RUN"
TOTAL=$(( NENV * STEPS * UPDATES ))

nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > "$RUN/vram.txt" &
MON=$!
set +e
/usr/bin/time -v .venv-train/bin/python external/MuscleMimic/fullbody/experiment.py --config-name=conf_fullbody \
  wandb.mode=disabled \
  experiment.env_params.num_envs="$NENV" experiment.num_envs="$NENV" \
  experiment.ppo_config.num_steps="$STEPS" \
  experiment.ppo_config.num_minibatches="$MINIBATCHES" \
  'experiment.actor_hidden_layers=[1024,1024,1024,1024,1024]' \
  'experiment.critic_hidden_layers=[1024,1024,1024,1024,1024]' \
  "${RESIDUAL_ARGS[@]}" \
  experiment.total_timesteps="$TOTAL" \
  experiment.lr="$LR" \
  experiment.resume_from="$RESUME" \
  experiment.auto_resume=false \
  experiment.reset_lr_schedule_on_resume=true \
  experiment.n_seeds=1 "experiment.seeds=[$SEED]" \
  experiment.validation.active=true \
  experiment.validation.num="$VNUM" \
  experiment.validation.num_envs=4 \
  experiment.validation.num_steps=200 \
  experiment.validation.video_frequency=1000 \
  +experiment.task_factory.params.amass_dataset_conf.rel_dataset_path="$MOTION_LIST" \
  experiment.task_factory.params.amass_dataset_conf.dataset_group=null \
  +experiment.task_factory.params.amass_dataset_conf.retargeting_method=gmr \
  +experiment.task_factory.params.amass_dataset_conf.gmr_config.offset_to_ground=false \
  +experiment.task_factory.params.amass_dataset_conf.gmr_config.skip_body_data=true \
  +experiment.validation.amass_dataset_conf.rel_dataset_path="$MOTION_LIST" \
  experiment.validation.amass_dataset_conf.dataset_group=null \
  +experiment.validation.amass_dataset_conf.retargeting_method=gmr \
  +experiment.validation.amass_dataset_conf.gmr_config.offset_to_ground=false \
  +experiment.validation.amass_dataset_conf.gmr_config.skip_body_data=true \
  "${EXTRA_ARGS_ARR[@]}" \
  experiment.checkpoint_root="$RUN/checkpoints" \
  "hydra.run.dir=$RUN/hydra" > "$RUN/train.log" 2>&1
RC=$?
set -e
kill $MON 2>/dev/null || true
echo "run dir: $RUN"
echo "exit code: $RC"
echo "peak VRAM MiB: $(sort -n "$RUN/vram.txt" | tail -1)"
grep -E "Maximum resident|Elapsed \(wall" "$RUN/train.log" || true
exit $RC
