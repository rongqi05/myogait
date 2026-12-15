#!/usr/bin/env python3
"""Unified Stage 1 evaluator: determine beta=0 (deterministic) and beta=1.

Runs the trained Stage-1 squashed-Gaussian policy in the CPU MyoFullBody
environment with the same compact observation and normaliser as training.  For
each beta it reports:

  * real dimension-level ``ctrl_saturation_fraction`` (fraction of
    (step, actuator) pairs with a <= 0.01 or a >= 0.99, plus upper/lower split);
  * completion rate and its Wilson 95 % confidence interval;
  * median (and mean) survival time.

Example::

    PYTHONPATH=external/MuscleMimic:scripts .venv-train/bin/python \\
      scripts/eval_hemi.py --checkpoint runs/stage1_smoke/hemi_policy.npz \\
      --motions CMU/120/120_19_straight --seeds 0 1 --seconds 4 \\
      --out runs/stage1_smoke/eval_hemi.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hemi_mjx_env import (
    COMPACT_OBS_DIM,
    ClippedRunningNorm,
    DEFAULT_CHECKPOINT,
    build_obs_constants,
    compact_obs_numpy,
    compute_reference_contact_weights,
    load_manifest_motions,
)
from hemi_policy import (
    DEFAULT_STD_MAX,
    DEFAULT_STD_MIN,
    load_checkpoint,
    sample_action,
)
from summarize_c2 import wilson


def _to_scalar(x):
    a = np.asarray(x)
    return a.reshape(-1)[0] if a.size else a


def build_cpu_env(motion: str, checkpoint_path: str, horizon: int,
                  start_step: int = 0, alpha: float = 1.0):
    """Build the CPU MyoFullBody env with a single fixed-start reference."""
    from loco_mujoco.task_factories import TaskFactory
    from musclemimic.runner.eval_utils import apply_temporal_params, load_checkpoint as load_up_ckpt
    from omegaconf import OmegaConf
    from _env_builder import scale_muscle_groups

    config, _agent_state, _metadata = load_up_ckpt(checkpoint_path)
    OmegaConf.set_struct(config, False)
    apply_temporal_params(config)
    env_params = OmegaConf.to_container(config.experiment.env_params, resolve=True)
    env_name = env_params.get("env_name", "MjxMyoFullBody")
    if "Mjx" in env_name:
        env_params["env_name"] = env_name.replace("Mjx", "")
    env_params["headless"] = True
    env_params["horizon"] = int(horizon)
    th = dict(env_params.get("th_params") or {})
    th["random_start"] = False
    th["fixed_start_conf"] = [0, int(start_step)]
    th["start_from_random_step"] = False
    env_params["th_params"] = th
    task_params = OmegaConf.to_container(config.experiment.task_factory.params, resolve=True)
    task_params["amass_dataset_conf"]["rel_dataset_path"] = [motion]
    task_params["amass_dataset_conf"]["dataset_group"] = None
    factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
    env = factory.make(**env_params, **task_params)
    if alpha != 1.0:
        scale_muscle_groups(env._model, left_lower=float(alpha), right_lower=1.0)
    return env


def evaluate_episode(env, policy_params, norm: ClippedRunningNorm, consts, contact_ref,
                     beta: float, seed: int, seconds: float, horizon: int,
                     std_min: float, std_max: float, act_fn) -> dict:
    env.reset()
    data = env._data
    model = env._model
    carry = env._additional_carry
    ts = carry.traj_state
    traj_len = int(env.th.len_trajectory(int(ts.traj_no)))
    clip_duration_s = (traj_len - 1) * float(env.dt)
    ref0 = env.th.get_current_traj_data(carry, np)
    init_ref_qpos = np.array(ref0.qpos, copy=True, dtype=np.float64)
    contact_ref_np = np.asarray(contact_ref, np.float64)

    key = jax.random.key(int(seed))
    max_steps = max(1, int(round(float(seconds) / float(env.dt))))
    n_steps = 0
    absorbing = False
    done = False
    sat_upper = 0
    sat_lower = 0
    total_dims = 0
    action_sum = 0.0
    max_abs_qpos = 0.0
    reason = "horizon"
    steps_done = 0
    for step_i in range(max_steps):
        carry = env._additional_carry
        ts = carry.traj_state
        ref = env.th.get_current_traj_data(carry, np)
        ref_qpos = np.array(ref.qpos, copy=True, dtype=np.float64)
        ref_qvel = np.array(ref.qvel, copy=True, dtype=np.float64)
        # keep the same xy alignment used by the MJX env / MimicReward
        ref_qpos[:2] -= init_ref_qpos[:2]
        traj_no = int(ts.traj_no)
        sub = int(ts.subtraj_step_no)
        split = np.asarray(env.th.traj.data.split_points, int)
        frame_idx = int(split[traj_no] + sub)
        contact = contact_ref_np[min(frame_idx, len(contact_ref_np) - 1)]
        phase = sub / max(traj_len - 1, 1)
        obs = compact_obs_numpy(model, consts, data, ref_qpos, ref_qvel, phase, 1.0, contact)
        obs_norm = norm.normalise_np(obs[None, :])[0]
        if beta == 0.0:
            a = np.asarray(act_fn(jnp.asarray(obs_norm, jnp.float32)))
        else:
            key, k = jax.random.split(key)
            a = np.asarray(act_fn(jnp.asarray(obs_norm, jnp.float32), k))
        a = np.asarray(a, np.float32).reshape(-1)
        if not np.isfinite(a).all() or not np.isfinite(obs).all():
            reason = "numeric_anomaly"
            break
        upper = a >= 0.99
        lower = a <= 0.01
        sat_upper += int(upper.sum())
        sat_lower += int(lower.sum())
        total_dims += int(a.size)
        action_sum += float(a.sum())
        _obs, reward, absorbing, done, info = env.step(a[None, :])
        n_steps += 1
        steps_done = n_steps
        max_abs_qpos = max(max_abs_qpos, float(np.max(np.abs(np.asarray(data.qpos)))))
        if bool(np.asarray(absorbing).reshape(-1)[0]):
            absorbing = True
            reason = "physical_fall"
            break
        if bool(np.asarray(done).reshape(-1)[0]):
            done = True
            reason = "clip_end"
            break
    duration_s = n_steps * float(env.dt)
    target_s = min(float(seconds), clip_duration_s)
    completed = bool((not absorbing) and (reason != "numeric_anomaly")
                     and duration_s >= target_s - 0.1)
    sat_frac = (sat_upper + sat_lower) / max(total_dims, 1)
    return {
        "motion": getattr(env, "_hemi_motion", None),
        "seed": int(seed),
        "beta": float(beta),
        "steps": int(n_steps),
        "duration_s": round(float(duration_s), 4),
        "clip_duration_s": round(float(clip_duration_s), 4),
        "target_duration_s": round(float(target_s), 4),
        "reason": reason,
        "completed": completed,
        "absorbing": bool(absorbing),
        "ctrl_saturation_fraction": float(sat_frac),
        "ctrl_saturation_upper": float(sat_upper / max(total_dims, 1)),
        "ctrl_saturation_lower": float(sat_lower / max(total_dims, 1)),
        "mean_action": float(action_sum / max(total_dims, 1)),
        "max_abs_qpos": float(max_abs_qpos),
    }


def aggregate(rows: list[dict]) -> dict:
    n = len(rows)
    comp = sum(1 for r in rows if r["completed"])
    durs = [r["duration_s"] for r in rows]
    sat = [r["ctrl_saturation_fraction"] for r in rows]
    lo, hi = wilson(comp, n) if n else (float("nan"), float("nan"))
    by_motion = defaultdict(list)
    for r in rows:
        by_motion[r["motion"]].append(r)
    motion_stats = {}
    for mot, rs in sorted(by_motion.items()):
        k = sum(1 for x in rs if x["completed"])
        lo_m, hi_m = wilson(k, len(rs))
        motion_stats[mot] = {
            "n": len(rs), "completed": k,
            "completion_rate": k / len(rs) if rs else None,
            "wilson95": [round(lo_m, 4), round(hi_m, 4)],
            "median_survival_s": round(float(np.median([x["duration_s"] for x in rs])), 4),
            "ctrl_saturation_fraction": round(float(np.mean([x["ctrl_saturation_fraction"] for x in rs])), 5),
        }
    return {
        "n_episodes": n,
        "n_completed": comp,
        "completion_rate": float(comp / n) if n else None,
        "wilson95": [round(lo, 4), round(hi, 4)] if n else None,
        "median_survival_s": round(float(np.median(durs)), 4) if n else None,
        "mean_survival_s": round(float(np.mean(durs)), 4) if n else None,
        "ctrl_saturation_fraction": round(float(np.mean(sat)), 5) if n else None,
        "ctrl_saturation_upper": round(float(np.mean([r["ctrl_saturation_upper"] for r in rows])), 5) if n else None,
        "ctrl_saturation_lower": round(float(np.mean([r["ctrl_saturation_lower"] for r in rows])), 5) if n else None,
        "mean_action": round(float(np.mean([r["mean_action"] for r in rows])), 5) if n else None,
        "saturation_below_30pct": bool(np.mean(sat) < 0.30) if n else None,
        "by_motion": motion_stats,
        "episodes": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Stage-1 policy checkpoint .npz")
    ap.add_argument("--motions", nargs="*", default=None)
    ap.add_argument("--manifest", default="configs/stage1_dataset_manifest.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--upstream_checkpoint", default=DEFAULT_CHECKPOINT,
                    help="checkpoint used only to construct the env config")
    ap.add_argument("--out", default="runs/stage1_eval/eval_hemi.json")
    args = ap.parse_args()

    params, norm_dict, meta = load_checkpoint(args.checkpoint)
    obs_dim = int(meta.get("obs_dim", COMPACT_OBS_DIM))
    act_dim = int(meta.get("act_dim", 354))
    std_min = float(meta.get("std_min", DEFAULT_STD_MIN))
    std_max = float(meta.get("std_max", DEFAULT_STD_MAX))
    norm = ClippedRunningNorm(obs_dim)
    if norm_dict:
        norm.load_state_dict(norm_dict)
    else:
        raise SystemExit(f"checkpoint {args.checkpoint} has no normaliser statistics")

    if args.motions:
        motions = list(args.motions)
    else:
        motions = load_manifest_motions(args.manifest, "slow_healthy")
    horizon = int(args.horizon) if args.horizon else int(round(args.seconds / 0.01)) + 20
    print(f"[eval] checkpoint={args.checkpoint} obs_dim={obs_dim} act_dim={act_dim} "
          f"motions={len(motions)} seeds={args.seeds} betas={args.betas} seconds={args.seconds}", flush=True)

    results = {}
    for beta in args.betas:
        if beta == 0.0:
            @jax.jit
            def _act(obs_norm, _key=None):
                a, _u, _lp, _mu, _sd = sample_action(
                    params, obs_norm[None, :], None, 0.0, std_min, std_max)
                return a[0]
            act_fn = _act
        else:
            beta_val = float(beta)

            @jax.jit
            def _act(obs_norm, key):
                a, _u, _lp, _mu, _sd = sample_action(
                    params, obs_norm[None, :], key, beta_val, std_min, std_max)
                return a[0]
            act_fn = _act

        rows = []
        for motion in motions:
            env = build_cpu_env(motion, args.upstream_checkpoint, horizon,
                                start_step=args.start_step, alpha=args.alpha)
            env._hemi_motion = motion
            model = env._model
            consts = build_obs_constants(model)
            contact_ref = compute_reference_contact_weights(env.th)
            for seed in args.seeds:
                rec = evaluate_episode(
                    env, params, norm, consts, contact_ref, beta, seed,
                    args.seconds, horizon, std_min, std_max, act_fn,
                )
                rows.append(rec)
                print(f"[beta={beta:g}] {motion} seed={seed} reason={rec['reason']:15s} "
                      f"dur={rec['duration_s']:.2f}s completed={rec['completed']} "
                      f"sat={rec['ctrl_saturation_fraction']:.3f}", flush=True)
            del env
        results[f"beta_{beta:g}"] = aggregate(rows)

    report = {
        "checkpoint": str(args.checkpoint),
        "metadata": {k: v for k, v in meta.items() if k not in ("args", "obs_layout", "reward_weights")},
        "config": {
            "motions": motions, "seeds": args.seeds, "betas": args.betas,
            "seconds": args.seconds, "horizon": horizon, "alpha": args.alpha,
        },
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"[wrote] {out}", flush=True)
    for key, r in results.items():
        print(f"== {key}: completed {r['n_completed']}/{r['n_episodes']} "
              f"({r['completion_rate']:.3f}, Wilson95 {r['wilson95']}) "
              f"median={r['median_survival_s']}s sat={r['ctrl_saturation_fraction']}",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
