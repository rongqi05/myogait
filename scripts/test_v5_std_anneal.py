#!/usr/bin/env python3
"""Stage-1 v5 acceptance gates: cosine exploration-std annealing.

Gates:
  1. schedule math: cosine ratio maps 0/10/20/30/40/50M to the expected
     sigma values (sigma0=0.675 -> 0.675/0.630/0.512/0.366/0.248/0.203);
  2. PPO ratio consistency: rollout and first minibatch update use the exact
     same std_scale, so new_log_prob - old_log_prob == 0 (< 1e-5), and a
     checkpoint saved by the annealed run loads through the eval_walk path
     with pi.stddev() == rho_final * sigma(0);
  3. local 8 GB resume smoke: +4 updates from the local squashed checkpoint for
     both V5-A (mode none) and V5-B (mode cosine), checking increment counts,
     LR 5e-5 -> 5e-6, finite params and eval_walk loading.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv-train/bin/python \\
      scripts/test_v5_std_anneal.py
"""

from __future__ import annotations

import glob
import json
import math
import os

# Keep the parent test process on CPU so it never holds GPU memory while the
# local 8 GB smoke training subprocesses run.  The child env below drops this
# override and uses the default CUDA backend.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/stage1/v5_std_anneal_tests.json"
SMOKE_ROOT = ROOT / "runs/v5_std_anneal_smoke"
MOTION = "CMU/120/120_19_straight"
LR_START = 5e-5
LR_END = 5e-6
STD_MIN_RATIO = 0.30


def _all_finite(tree) -> bool:
    leaves = jax.tree_util.tree_leaves(tree)
    return all(bool(np.all(np.isfinite(np.asarray(x)))) for x in leaves)


def find_resume_checkpoint() -> Path:
    env_path = os.environ.get("V5_RESUME_FROM")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"V5_RESUME_FROM not found: {p}")
    candidates = []
    for pat in (
        str(ROOT / "runs/squashed_ppo_smoke/checkpoints/*/checkpoint_*"),
        str(ROOT / "runs/squashed_ppo_smoke/checkpoints/*"),
    ):
        for p in glob.glob(pat):
            pp = Path(p)
            if pp.is_dir() and (pp / "_CHECKPOINT_METADATA").exists():
                try:
                    step = int(pp.name.split("_")[1])
                except (IndexError, ValueError):
                    continue
                candidates.append((step, pp))
    if not candidates:
        raise FileNotFoundError(
            "no local squashed checkpoint found under runs/squashed_ppo_smoke/checkpoints"
        )
    return max(candidates, key=lambda x: x[0])[1]


def read_checkpoint_metadata(ckpt: Path) -> dict:
    meta_file = ckpt / "metadata" / "metadata"
    if meta_file.exists():
        return json.loads(meta_file.read_text())
    return {}


def test_schedule_math() -> dict:
    from musclemimic.algorithms.common.std_schedule import (
        cosine_std_ratio,
        cosine_std_ratio_py,
    )

    # 50M budget = 1024 envs x 20 steps -> floor(50M/20480) = 2441 updates
    n_updates = 50_000_000 // (1024 * 20)
    sigma0 = 0.675
    fractions = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    indices = [int(round(f * (n_updates - 1))) for f in fractions]
    expected_std = [0.675, 0.630, 0.512, 0.366, 0.248, 0.203]
    rows = []
    max_err = 0.0
    for idx, f, exp in zip(indices, fractions, expected_std):
        rho = cosine_std_ratio_py(idx, n_updates, STD_MIN_RATIO)
        rho_jax = float(cosine_std_ratio(idx, n_updates, STD_MIN_RATIO))
        sigma = rho * sigma0
        err = abs(sigma - exp)
        max_err = max(max_err, err)
        rows.append({
            "fraction": f,
            "update_idx": idx,
            "rho_py": rho,
            "rho_jax": rho_jax,
            "sigma": sigma,
            "expected_sigma": exp,
            "abs_err": err,
        })
    start_ok = abs(cosine_std_ratio_py(0, n_updates, STD_MIN_RATIO) - 1.0) < 1e-12
    end_ok = abs(cosine_std_ratio_py(n_updates - 1, n_updates, STD_MIN_RATIO) - STD_MIN_RATIO) < 1e-12
    monotone = all(rows[i + 1]["rho_py"] < rows[i]["rho_py"] for i in range(len(rows) - 1))
    out = {
        "n_updates_50m": n_updates,
        "sigma0": sigma0,
        "min_ratio": STD_MIN_RATIO,
        "rows": rows,
        "max_abs_sigma_err": max_err,
        "start_equals_one": start_ok,
        "end_equals_min_ratio": end_ok,
        "strictly_decreasing": monotone,
    }
    out["pass"] = bool(
        max_err < 1e-3 and start_ok and end_ok and monotone
    )
    return out


def test_ratio_consistency() -> dict:
    from musclemimic.algorithms.common.dataclasses import TrainState
    from musclemimic.algorithms.common.networks import ActorCritic
    from musclemimic.algorithms.common.std_schedule import cosine_std_ratio
    from musclemimic.algorithms.ppo.runner import (
        _effective_params_for_checkpoint,
        _update_network,
    )
    from omegaconf import OmegaConf

    class MiniBatch(NamedTuple):
        obs: jax.Array
        action: jax.Array
        log_prob: jax.Array
        value: jax.Array

    obs_dim, act_dim = 5, 8
    net = ActorCritic(
        action_dim=act_dim,
        activation="silu",
        init_std=0.8,
        learnable_std=True,
        hidden_layer_dims=(16, 16),
        critic_hidden_layer_dims=(16, 16),
        use_layernorm=False,
        action_distribution="squashed_normal",
    )
    key = jax.random.key(0)
    k_init, k_obs, k_act, k_upd = jax.random.split(key, 4)
    x_init = jax.random.normal(k_init, (4, obs_dim))
    variables = net.init(key, x_init)
    params = variables["params"]
    run_stats = variables["run_stats"]
    rho = float(cosine_std_ratio(2, 10, STD_MIN_RATIO))

    obs = jax.random.normal(k_obs, (4, obs_dim))
    y, _ = net.apply(
        {"params": params, "run_stats": run_stats},
        obs,
        mutable=["run_stats"],
        std_scale=rho,
    )
    pi_old, val = y
    action = pi_old.sample(seed=k_act)
    old_logp = pi_old.log_prob(action)

    # Same params / same std_scale / same batch shape -> rebuild distribution
    # exactly as the first minibatch update does.
    y2, _ = net.apply(
        {"params": params, "run_stats": run_stats},
        obs,
        mutable=["run_stats"],
        std_scale=rho,
    )
    pi_new, _ = y2
    new_logp = pi_new.log_prob(action)
    direct_max_abs_diff = float(jnp.max(jnp.abs(new_logp - old_logp)))

    # Exercise the actual runner `_update_network` with a zero-LR optimizer so
    # the first minibatch ratio must be exactly 1.  A mismatched std_scale
    # (1.0 instead of rho) must break the ratio.
    traj = MiniBatch(
        obs=obs[None],
        action=action[None],
        log_prob=old_logp[None],
        value=val[None],
    )
    advantages = jnp.asarray([[0.1, -0.2, 0.3, -0.4]])
    targets = val[None] + advantages
    cfg = OmegaConf.create({
        "use_moe": False,
        "clip_eps": 0.2,
        "clip_eps_vf": 0.2,
        "vf_coef": 0.5,
        "ent_coef": 0.0,
        "num_minibatches": 1,
        "update_epochs": 1,
        "std_anneal_mode": "cosine",
        "std_anneal_min_ratio": STD_MIN_RATIO,
        "desired_kl": None,
        "schedule": "fixed",
        "action_distribution": "squashed_normal",
        "squashed_log_std_min": -3.0,
        "squashed_log_std_max": 0.5,
    })
    tx = optax.set_to_zero()

    def _ratio_stats(scale):
        ts = TrainState.create(
            apply_fn=net.apply, params=params, tx=tx, run_stats=run_stats
        )
        _, _, _, losses = _update_network(
            ts, traj, advantages, targets, k_upd, 1e-4, net, cfg, 1e-4, False,
            std_scale=scale,
        )
        # ppo_losses tuple: total, value, actor, entropy, kl, moe, gate, expvar,
        # top2, gw_mean, gw_std, ratio_mean, ratio_std, ratio_min, ratio_max, clip
        return float(losses[11]), float(losses[13]), float(losses[14])

    ratio_mean, ratio_min, ratio_max = _ratio_stats(rho)
    wrong_mean, wrong_min, wrong_max = _ratio_stats(1.0)
    runner_ratio_err = max(abs(ratio_mean - 1.0), abs(ratio_min - 1.0), abs(ratio_max - 1.0))

    # Effective log_std saved to checkpoint matches rho * base_sigma, and the
    # network's pi.stddev() with std_scale=1.0 (eval path) uses it directly.
    base_log_std = np.asarray(params["log_std"])
    expected_effective = base_log_std + math.log(rho)
    effective_params = _effective_params_for_checkpoint(
        {**params, "log_std": jnp.asarray(base_log_std)}, cfg, rho
    )
    saved_effective = np.asarray(effective_params["log_std"])
    effective_log_std_err = float(np.max(np.abs(saved_effective - expected_effective)))
    base_sigma = np.exp(base_log_std)
    y_eval, _ = net.apply(
        {"params": effective_params, "run_stats": run_stats},
        obs,
        mutable=["run_stats"],
    )
    pi_eval, _ = y_eval
    eval_std = np.asarray(pi_eval.stddev())[0]
    std_scale_err = float(np.max(np.abs(eval_std - rho * base_sigma)))

    out = {
        "rho": rho,
        "direct_max_abs_new_minus_old_logp": direct_max_abs_diff,
        "runner_ratio_mean": ratio_mean,
        "runner_ratio_min": ratio_min,
        "runner_ratio_max": ratio_max,
        "runner_ratio_max_abs_err": runner_ratio_err,
        "wrong_scale_ratio": {
            "mean": wrong_mean, "min": wrong_min, "max": wrong_max,
            "breaks_ratio": bool(abs(wrong_mean - 1.0) > 1e-3),
        },
        "effective_log_std_max_abs_err": effective_log_std_err,
        "eval_path_pi_stddev_expected_rho_times_sigma": [float(v) for v in (rho * base_sigma)],
        "eval_path_pi_stddev_actual": [float(v) for v in eval_std],
        "eval_path_pi_stddev_max_abs_err": std_scale_err,
    }
    out["pass"] = bool(
        direct_max_abs_diff < 1e-5
        and runner_ratio_err < 1e-5
        and out["wrong_scale_ratio"]["breaks_ratio"]
        and effective_log_std_err < 1e-5
        and std_scale_err < 1e-5
    )
    return out


def _run_arm(name: str, std_mode: str, resume: Path) -> dict:
    out_dir = SMOKE_ROOT / name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("JAX_PLATFORMS", None)  # training subprocess uses default CUDA backend
    env["PYTHONPATH"] = f"{ROOT / 'external/MuscleMimic'}:{ROOT / 'scripts'}"
    env["JAX_ENABLE_X64"] = "0"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    cmd = [
        sys.executable,
        str(ROOT / "external/MuscleMimic/fullbody/experiment.py"),
        "--config-name=conf_fullbody",
        "wandb.mode=disabled",
        "experiment.env_params.num_envs=128",
        "experiment.num_envs=128",
        "experiment.ppo_config.num_steps=20",
        "experiment.ppo_config.num_minibatches=8",
        "experiment.actor_hidden_layers=[512,512]",
        "experiment.critic_hidden_layers=[512,512]",
        "experiment.total_timesteps=10240",
        f"experiment.lr={LR_START:g}",
        f"experiment.lr_end={LR_END:g}",
        "experiment.anneal_lr=true",
        "experiment.lr_schedule_type=linear",
        "experiment.n_seeds=1",
        "experiment.seeds=[0]",
        "experiment.validation.active=false",
        "experiment.validation.num=4",
        "experiment.action_distribution=squashed_normal",
        "+experiment.init_std=0.8",
        "experiment.ppo_config.init_std=0.8",
        "experiment.squashed_log_std_min=-3.0",
        "experiment.squashed_log_std_max=0.5",
        f"experiment.std_anneal_mode={std_mode}",
        f"experiment.std_anneal_min_ratio={STD_MIN_RATIO:g}",
        "experiment.auto_resume=false",
        f"experiment.resume_from={resume}",
        "experiment.reset_lr_schedule_on_resume=true",
        "experiment.save_checkpoints=true",
        "+experiment.checkpoint_interval=1",
        "experiment.max_checkpoints_to_keep=5",
        f"+experiment.task_factory.params.amass_dataset_conf.rel_dataset_path=[{MOTION}]",
        "experiment.task_factory.params.amass_dataset_conf.dataset_group=null",
        "+experiment.task_factory.params.amass_dataset_conf.retargeting_method=gmr",
        "+experiment.task_factory.params.amass_dataset_conf.gmr_config.offset_to_ground=false",
        "+experiment.task_factory.params.amass_dataset_conf.gmr_config.skip_body_data=true",
        f"experiment.checkpoint_root={out_dir / 'checkpoints'}",
        f"hydra.run.dir={out_dir / 'hydra'}",
    ]
    log_path = out_dir / "train.log"
    t0 = time.time()
    with log_path.open("w") as log:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    log_text = log_path.read_text(errors="ignore")

    m = re.search(
        r"\[lr\] actual schedule: first_update_lr=([0-9.eE+-]+) "
        r"last_update_lr=([0-9.eE+-]+) .*remaining_updates=([0-9]+)",
        log_text,
    )
    lr_line = None
    if m:
        lr_line = {
            "first_update_lr": float(m.group(1)),
            "last_update_lr": float(m.group(2)),
            "remaining_updates": int(m.group(3)),
        }

    ckpts = []
    for p in (out_dir / "checkpoints").rglob("checkpoint_*"):
        if p.is_dir() and (p / "_CHECKPOINT_METADATA").exists():
            meta = read_checkpoint_metadata(p)
            if meta:
                ckpts.append((int(meta.get("update_number", -1)), p, meta))
    ckpts.sort(key=lambda x: x[0])
    final = ckpts[-1] if ckpts else (None, None, {})

    from musclemimic.runner.eval_utils import load_checkpoint as load_up_ckpt

    params_finite = False
    opt_finite = False
    saved_log_std = None
    run_stats_finite = False
    if final[1] is not None:
        _cfg, state, _meta = load_up_ckpt(str(final[1]))
        ts = state.train_state
        params_finite = _all_finite(ts.params)
        opt_finite = _all_finite(ts.opt_state)
        run_stats_finite = _all_finite(ts.run_stats)
        saved_log_std = np.asarray(ts.params["log_std"], dtype=np.float64)

    # eval_walk.py load + short rollouts (beta=0 and beta=1).
    eval_results = {}
    if final[1] is not None:
        for noise_scale in (0.0, 1.0):
            tag = "beta0" if noise_scale == 0.0 else "beta1"
            eo = out_dir / f"eval_{tag}"
            ecmd = [
                sys.executable,
                str(ROOT / "scripts/eval_walk.py"),
                "--checkpoint", str(final[1]),
                "--motion_path", MOTION,
                "--mode", "stochastic",
                "--noise_scale", str(noise_scale),
                "--seeds", "0",
                "--seconds", "1.0",
                "--horizon", "100",
                "--start_step", "0",
                "--out_dir", str(eo),
            ]
            elog = out_dir / f"eval_{tag}.log"
            te = time.time()
            with elog.open("w") as log:
                ep = subprocess.run(ecmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
            jp = eo / "stochastic" / "stochastic_seed0.json"
            rec = {"returncode": int(ep.returncode), "wall_s": round(time.time() - te, 2)}
            if jp.exists():
                r = json.loads(jp.read_text())
                rec.update({
                    "reason": r.get("reason"),
                    "duration_s": r.get("duration_s"),
                    "ctrl_out_of_01_fraction": r.get("ctrl_out_of_01_fraction"),
                    "muscle_boundary_fraction": r.get("muscle_boundary_fraction"),
                    "mean_ctrl_abs": r.get("mean_ctrl_abs"),
                })
            else:
                rec["log_tail"] = elog.read_text(errors="ignore")[-1200:]
            eval_results[tag] = rec

    return {
        "name": name,
        "std_anneal_mode": std_mode,
        "returncode": int(proc.returncode),
        "wall_s": round(wall, 2),
        "log_path": str(log_path),
        "lr_print": lr_line,
        "checkpoints": [
            {
                "path": str(p),
                "update_number": int(meta.get("update_number", -1)),
                "global_timestep": int(meta.get("global_timestep", -1)),
                "target_global_timestep": int(meta.get("target_global_timestep", -1)),
                "learning_rate": float(meta.get("learning_rate", float("nan"))),
                "step": int(meta.get("step", -1)),
            }
            for _, p, meta in ckpts
        ],
        "final_checkpoint": str(final[1]) if final[1] is not None else None,
        "final_metadata": final[2],
        "params_finite": params_finite,
        "opt_state_finite": opt_finite,
        "run_stats_finite": run_stats_finite,
        "_saved_log_std": saved_log_std,
        "eval_walk": eval_results,
        "log_tail": log_text[-1200:],
    }


def _extract_pi_stddev_from_eval_path(ckpt: Path) -> dict:
    """Use the exact eval_walk checkpoint path (build_eval_bundle) to read pi.stddev()."""
    from _env_builder import build_eval_bundle

    bundle = build_eval_bundle(
        checkpoint_path=str(ckpt), motion_path=MOTION, horizon=10
    )
    net = bundle.agent_conf.network
    ts = bundle.agent_state.train_state
    obs_dim = 2418
    obs = jnp.zeros((2, obs_dim), dtype=jnp.float32)
    y, _ = net.apply(
        {"params": ts.params, "run_stats": ts.run_stats}, obs, mutable=["run_stats"]
    )
    pi, _ = y
    std0 = np.asarray(pi.stddev())[0]
    return {
        "pi_type": type(pi).__name__,
        "stddev_mean": float(np.mean(std0)),
        "stddev_min": float(np.min(std0)),
        "stddev_max": float(np.max(std0)),
        "stddev_vector": std0.astype(np.float64),
        "params_log_std": np.asarray(ts.params["log_std"], dtype=np.float64),
    }


def main() -> int:
    resume = find_resume_checkpoint()
    resume_meta = read_checkpoint_metadata(resume)
    from musclemimic.runner.eval_utils import load_checkpoint as load_up_ckpt

    _rcfg, rstate, _rmeta = load_up_ckpt(str(resume))
    base_log_std = np.asarray(rstate.train_state.params["log_std"], dtype=np.float64)
    base_sigma = np.exp(base_log_std)

    report = {
        "resume_checkpoint": str(resume),
        "resume_metadata": resume_meta,
        "schedule_math": test_schedule_math(),
        "ratio_consistency": test_ratio_consistency(),
    }

    arms = {}
    for name, mode in (("v5a_control", "none"), ("v5b_cosine", "cosine")):
        arms[name] = _run_arm(name, mode, resume)
    report["smoke_arms"] = arms

    # Gate checks per arm.
    for name, arm in arms.items():
        saved = arm.pop("_saved_log_std", None)
        saved_log_std = saved
        ckpts = arm["checkpoints"]
        lrs = [c["learning_rate"] for c in ckpts]
        expected_lrs = [0.0, 0.0, 0.0, 0.0]
        if ckpts:
            # 4 updates: checkpoint after each update k=0..3, actual LR used.
            n = len(ckpts)
            for i in range(n):
                k = min(i, 3)
                denom = 3
                frac = max(1.0 - k / denom, 0.0)
                expected_lrs[i] = LR_END + (LR_START - LR_END) * frac
        final_meta = arm["final_metadata"]
        update_delta = int(final_meta.get("update_number", -1)) - int(
            resume_meta.get("update_number", -1)
        )
        global_delta = int(final_meta.get("global_timestep", -1)) - int(
            resume_meta.get("global_timestep", -1)
        )
        eval_ok = bool(arm["final_checkpoint"] is not None) and all(
            r.get("returncode") == 0 for r in arm["eval_walk"].values()
        ) and len(arm["eval_walk"]) == 2
        lr_print_ok = bool(
            arm["lr_print"]
            and abs(arm["lr_print"]["first_update_lr"] - LR_START) < 1e-9
            and abs(arm["lr_print"]["last_update_lr"] - LR_END) < 1e-9
        )
        lr_meta_ok = bool(ckpts) and all(
            abs(a - e) < 1e-7 for a, e in zip(lrs, expected_lrs)
        )
        finiteness = bool(
            arm["params_finite"] and arm["opt_state_finite"] and arm["run_stats_finite"]
        )
        checks = {
            "returncode_zero": arm["returncode"] == 0,
            "increment_updates_4": update_delta == 4,
            "increment_timesteps_10240": global_delta == 10240,
            "target_matches_resume_plus_10240": int(
                final_meta.get("target_global_timestep", -1)
            ) == int(resume_meta.get("global_timestep", -1)) + 10240,
            "lr_print_first_last": lr_print_ok,
            "lr_metadata_sequence": lr_meta_ok,
            "all_params_opt_runstats_finite": finiteness,
            "eval_walk_beta0_beta1_ok": eval_ok,
        }
        if name == "v5b_cosine":
            if arm["final_checkpoint"] is None or saved_log_std is None:
                checks["final_checkpoint_pi_stddev_equals_rho_final_x_sigma0"] = False
                checks["final_saved_log_std_equals_base_plus_log_rho"] = False
            else:
                # Final saved log_std -> pi.stddev() check through eval_walk path.
                eval_path = _extract_pi_stddev_from_eval_path(Path(arm["final_checkpoint"]))
                stdvec = eval_path.pop("stddev_vector")
                eval_path.pop("params_log_std", None)
                expected = STD_MIN_RATIO * base_sigma
                std_err = float(np.max(np.abs(stdvec - expected)))
                saved_effective_err = float(np.max(np.abs(saved_log_std - (base_log_std + math.log(STD_MIN_RATIO)))))
                eval_path["expected_sigma_final"] = {
                    "mean": float(np.mean(expected)),
                    "min": float(np.min(expected)),
                    "max": float(np.max(expected)),
                }
                eval_path["pi_stddev_max_abs_err"] = std_err
                eval_path["saved_effective_log_std_max_abs_err"] = saved_effective_err
                arm["eval_path_pi_stddev"] = eval_path
                checks["final_checkpoint_pi_stddev_equals_rho_final_x_sigma0"] = bool(
                    std_err < 1e-5
                )
                checks["final_saved_log_std_equals_base_plus_log_rho"] = bool(
                    saved_effective_err < 1e-5
                )
        arm["lr_values_observed"] = lrs
        arm["lr_values_expected"] = expected_lrs
        arm["checks"] = checks
        arm["pass"] = bool(all(checks.values()))

    report["all_pass"] = bool(
        report["schedule_math"]["pass"]
        and report["ratio_consistency"]["pass"]
        and all(a["pass"] for a in arms.values())
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"[wrote] {OUT} all_pass={report['all_pass']}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
