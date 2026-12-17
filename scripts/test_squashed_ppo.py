#!/usr/bin/env python3
"""Acceptance gates for the SquashedNormal01 PPO single-factor change.

Gates:
  1. math precision: log_prob normalization / Jacobian identity / |u| in [0, 5]
     roundtrip (no NaN/Inf, error < 1e-4) / boundary stability;
  2. forward compatibility: action_distribution="normal" loads the original
     checkpoint_12500 architecture and reproduces the pre-change deterministic
     and stochastic outputs;
  3. local 8 GB GPU end-to-end smoke: train experiment.py for 20480 timesteps
     with action_distribution=squashed_normal + init_std=0.8, save a checkpoint,
     then evaluate it with eval_walk.py at beta=0.0 and beta=1.0.  Checks zero
     NaN/Inf, actions strictly in (0, 1), ctrl_out_of_01_fraction == 0.0 and
     initial muscle_upper_bound_fraction < 0.05.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv-train/bin/python \\
      scripts/test_squashed_ppo.py
"""

from __future__ import annotations

import os

# Math gate uses float64 for exact reference checks; the training subprocess
# below explicitly resets JAX_ENABLE_X64=0 to match production float32 runs.
os.environ.setdefault("JAX_ENABLE_X64", "1")
# Keep the parent gate on CPU so it does not hold GPU memory while the local
# 8 GB smoke child process runs.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json
import math
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/stage1/squashed_ppo_tests.json"
CHECKPOINT = ROOT / "artifacts/checkpoints/checkpoint_12500"
MOTION = "CMU/120/120_19_straight"
SMOKE_DIR = ROOT / "runs/squashed_ppo_smoke"

# Pre-change reference outputs (original upstream ActorCritic, normal branch)
# on a fixed synthetic observation batch (seed 123, shape (2, 2418)).
BASELINE_FIXTURE = {
    "obs_seed": 123,
    "obs_shape": [2, 2418],
    "mode0_first8": [
        -2.0519073009490967, -2.3592910766601562, -3.331009864807129,
        -2.645155906677246, -1.7559258937835693, -1.073553204536438,
        -0.06022592633962631, -1.7220509052276611,
    ],
    "sample0_first8": [
        -0.056490302085876465, 0.30098628997802734, -3.7556746006011963,
        -2.7319676876068115, -1.466647982597351, -2.514004945755005,
        -0.8430987596511841, -0.8140431046485901,
    ],
    "value": [-2.5148026943206787, 0.23922455310821533],
}


def _all_finite(tree) -> bool:
    leaves = jax.tree_util.tree_leaves(tree)
    return all(bool(np.all(np.isfinite(np.asarray(x)))) for x in leaves)


def test_math_precision() -> dict:
    from musclemimic.algorithms.common.squashed_normal import SquashedNormal01

    # 1) Normalization by dense numerical integration over the action interval.
    a_grid = np.linspace(1e-6, 1.0 - 1e-6, 200001)
    integral_errors = []
    for mu, sigma in ((0.0, 1.0), (0.3, 0.8), (-0.7, 0.5)):
        dist = SquashedNormal01(
            jnp.asarray([[mu]], dtype=jnp.float64),
            jnp.asarray([[sigma]], dtype=jnp.float64),
        )
        logp = np.asarray(
            dist.log_prob(jnp.asarray(a_grid[:, None], dtype=jnp.float64))
        )
        integral = float(np.trapezoid(np.exp(logp), a_grid))
        integral_errors.append(abs(integral - 1.0))

    # 2) Jacobian identity against the explicit finite-difference derivative,
    #    and numeric boundary stability at extreme |u|.
    u = np.linspace(-5.0, 5.0, 2001)
    u_j = jnp.asarray(u, dtype=jnp.float64)
    log_det = np.asarray(SquashedNormal01.log_det(u_j))
    eps = 1e-6
    a_plus = SquashedNormal01.squash(u_j + eps)
    a_minus = SquashedNormal01.squash(u_j - eps)
    fd_logdet = np.log(np.abs((a_plus - a_minus) / (2.0 * eps)))
    jac_err_vs_fd = float(np.max(np.abs(log_det - np.asarray(fd_logdet))))
    explicit = np.log(0.5 * (1.0 - np.tanh(u) ** 2))
    jac_err_vs_explicit = float(np.max(np.abs(log_det - explicit)))
    extreme_u = jnp.asarray([[[100.0, -100.0, 50.0, -50.0]]], dtype=jnp.float64)
    extreme_ld = np.asarray(SquashedNormal01.log_det(extreme_u))
    extreme_logp = np.asarray(
        SquashedNormal01(jnp.zeros_like(extreme_u), jnp.ones_like(extreme_u)).log_prob(
            SquashedNormal01.squash(extreme_u)
        )
    )
    extreme_finite = bool(np.isfinite(extreme_ld).all() and np.isfinite(extreme_logp).all())

    # 3) |u| in [0, 5] roundtrip: squash -> log_prob == analytic log density at u.
    u_true = np.linspace(-5.0, 5.0, 4001)
    dist = SquashedNormal01(
        jnp.zeros((u_true.size, 1), dtype=jnp.float64),
        jnp.ones((u_true.size, 1), dtype=jnp.float64),
    )
    a = SquashedNormal01.squash(jnp.asarray(u_true[:, None], dtype=jnp.float64))
    logp = np.asarray(dist.log_prob(a))
    u_np = u_true[:, None]
    ld_ref = math.log(2.0) - np.logaddexp(0.0, 2.0 * u_np) - np.logaddexp(0.0, -2.0 * u_np)
    logp_ref = (-0.5 * u_np * u_np - 0.5 * math.log(2.0 * math.pi) - ld_ref).sum(axis=-1)
    roundtrip_err = float(np.max(np.abs(logp - logp_ref)))
    u_recovered = np.asarray(SquashedNormal01.unsquash(a), dtype=np.float64)
    roundtrip_u_err = float(np.max(np.abs(u_recovered - u_np)))

    # 4) sample() / sample_with_noise_scale() / entropy / diagnostics contract.
    loc = jnp.asarray(np.random.default_rng(0).normal(0.0, 0.2, size=(16, 354)), jnp.float64)
    scale = jnp.full((16, 354), 0.8, jnp.float64)
    d = SquashedNormal01(loc, scale)
    k1, k2 = jax.random.split(jax.random.key(7))
    a_s = d.sample(seed=k1)
    lp_s = d.log_prob(a_s)
    a_ns1 = d.sample_with_noise_scale(k2, 1.0)
    k3 = jax.random.split(k2)[0]
    a_same_seed = d.sample(seed=k3)
    a_ns1_same = d.sample_with_noise_scale(k3, 1.0)
    a_ns0 = d.sample_with_noise_scale(k3, 0.0)
    mode = d.mode()
    noise_scale_latent_ok = bool(
        np.allclose(np.asarray(a_ns1_same), np.asarray(a_same_seed), atol=0.0, rtol=0.0)
        and np.allclose(np.asarray(a_ns0), np.asarray(mode), atol=1e-15)
    )
    # noise_scale=0.5 must equal squash(loc + 0.5*scale*eps) in latent space.
    eps = jax.random.normal(k3, shape=loc.shape, dtype=loc.dtype)
    expected_half = SquashedNormal01.squash(loc + 0.5 * scale * eps)
    a_half = d.sample_with_noise_scale(k3, 0.5)
    latent_scaling_err = float(np.max(np.abs(np.asarray(a_half) - np.asarray(expected_half))))
    in_open_01 = bool(
        np.all(np.asarray(a_s) > 0.0) and np.all(np.asarray(a_s) < 1.0)
    )
    entropy_finite = bool(np.all(np.isfinite(np.asarray(d.entropy()))))
    grad = jax.grad(lambda p: jnp.mean(d.log_prob(SquashedNormal01(p, scale).sample(seed=k3))))(loc)
    grad_finite = _all_finite(grad)

    out = {
        "normalization_max_abs_err": float(max(integral_errors)),
        "normalization_integral_errors": [float(v) for v in integral_errors],
        "jacobian_vs_finite_difference_max_abs_err": jac_err_vs_fd,
        "jacobian_vs_explicit_max_abs_err": jac_err_vs_explicit,
        "extreme_u_finite": extreme_finite,
        "extreme_log_det": [float(v) for v in extreme_ld.reshape(-1)],
        "roundtrip_u_max_abs_err": roundtrip_u_err,
        "roundtrip_logprob_max_abs_err": roundtrip_err,
        "sample_in_open_01": in_open_01,
        "sample_log_prob_finite": bool(np.isfinite(np.asarray(lp_s)).all()),
        "noise_scale_latent_space_ok": noise_scale_latent_ok,
        "noise_scale_latent_max_abs_err": latent_scaling_err,
        "entropy_finite": entropy_finite,
        "grad_finite": grad_finite,
    }
    out["pass"] = bool(
        out["normalization_max_abs_err"] < 1e-3
        and jac_err_vs_fd < 1e-4
        and jac_err_vs_explicit < 1e-6
        and extreme_finite
        and roundtrip_err < 1e-4
        and roundtrip_u_err < 1e-4
        and in_open_01
        and out["sample_log_prob_finite"]
        and noise_scale_latent_ok
        and latent_scaling_err < 1e-12
        and entropy_finite
        and grad_finite
    )
    return out


def test_forward_compat() -> dict:
    import yaml

    from _env_builder import build_eval_bundle
    from eval_walk import make_policy_fn

    # Config defaults must keep the upstream normal distribution.
    conf = yaml.safe_load((ROOT / "external/MuscleMimic/fullbody/conf_fullbody.yaml").read_text())
    exp = conf["experiment"]
    yaml_defaults = {
        "action_distribution": exp.get("action_distribution"),
        "squashed_log_std_min": exp.get("squashed_log_std_min"),
        "squashed_log_std_max": exp.get("squashed_log_std_max"),
    }
    defaults_ok = bool(
        yaml_defaults["action_distribution"] == "normal"
        and yaml_defaults["squashed_log_std_min"] == -3.0
        and yaml_defaults["squashed_log_std_max"] == 0.5
    )

    bundle = build_eval_bundle(
        checkpoint_path=str(CHECKPOINT), motion_path=MOTION, horizon=100
    )
    net = bundle.agent_conf.network
    ts = bundle.agent_state.train_state
    old_ckpt_ok = bool(
        getattr(net, "action_distribution", None) == "normal"
        and hasattr(ts.params, "keys")
    )

    rng = np.random.default_rng(BASELINE_FIXTURE["obs_seed"])
    obs = rng.normal(0.0, 1.0, size=tuple(BASELINE_FIXTURE["obs_shape"])).astype(np.float32)
    y, _upd = net.apply(
        {"params": ts.params, "run_stats": ts.run_stats},
        jnp.asarray(obs),
        mutable=["run_stats"],
    )
    pi, value = y
    from distrax import MultivariateNormalDiag

    pi_is_distrax = isinstance(pi, MultivariateNormalDiag)
    a_mode = np.asarray(pi.mode())[0]
    a_sample = np.asarray(pi.sample(seed=jax.random.key(0)))[0]
    mode_err = float(np.max(np.abs(a_mode[:8] - np.array(BASELINE_FIXTURE["mode0_first8"]))))
    sample_err = float(np.max(np.abs(a_sample[:8] - np.array(BASELINE_FIXTURE["sample0_first8"]))))
    value_err = float(np.max(np.abs(np.asarray(value) - np.array(BASELINE_FIXTURE["value"]))))

    # make_policy_fn must also reproduce the same normal-branch outputs.
    pol_det = make_policy_fn(bundle.agent_conf, deterministic=True)
    pol_sto = make_policy_fn(bundle.agent_conf, deterministic=False)
    a_pol_det, _ = pol_det(ts, obs, jax.random.key(0))
    a_pol_sto, _ = pol_sto(ts, obs, jax.random.key(0))
    pol_mode_err = float(np.max(np.abs(np.asarray(a_pol_det)[0, :8] - np.array(BASELINE_FIXTURE["mode0_first8"]))))
    pol_sample_err = float(np.max(np.abs(np.asarray(a_pol_sto)[0, :8] - np.array(BASELINE_FIXTURE["sample0_first8"]))))

    out = {
        "yaml_defaults": yaml_defaults,
        "yaml_defaults_ok": defaults_ok,
        "old_checkpoint_loads": old_ckpt_ok,
        "pi_is_distrax_multivariate_normal_diag": pi_is_distrax,
        "mode0_first8_max_abs_err": mode_err,
        "sample0_first8_max_abs_err": sample_err,
        "value_max_abs_err": value_err,
        "make_policy_fn_deterministic_max_abs_err": pol_mode_err,
        "make_policy_fn_stochastic_max_abs_err": pol_sample_err,
    }
    # Tolerances cover CPU-vs-GPU and eager-vs-jitted XLA fusion differences
    # (~6e-4 action units on CPU); an actual behaviour change is O(1).
    out["pass"] = bool(
        defaults_ok and old_ckpt_ok and pi_is_distrax
        and mode_err < 1e-3 and sample_err < 1e-3 and value_err < 1e-3
        and pol_mode_err < 1e-3 and pol_sample_err < 1e-3
    )
    return out


def _find_latest_checkpoint(root: Path) -> str | None:
    candidates = []
    for p in root.rglob("checkpoint_*"):
        if not p.is_dir() or not (p / "_CHECKPOINT_METADATA").exists():
            continue
        try:
            step = int(p.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        candidates.append((step, p))
    if not candidates:
        return None
    return str(max(candidates, key=lambda x: x[0])[1])


def _gpu_memory_monitor(stop_event, peak: dict, interval: float = 0.25):
    while not stop_event.is_set():
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2,
            )
            for line in r.stdout.strip().splitlines():
                peak["mb"] = max(peak["mb"], int(float(line.strip())))
                peak["samples"] += 1
        except Exception:
            pass
        time.sleep(interval)


def _initial_upper_bound_fraction() -> float:
    """Initial policy probability mass at a >= 0.99 for init_std=0.8."""
    from musclemimic.algorithms.common.networks import ActorCritic

    net = ActorCritic(
        action_dim=354,
        activation="silu",
        init_std=0.8,
        learnable_std=True,
        hidden_layer_dims=(512, 512),
        critic_hidden_layer_dims=(512, 512),
        use_layernorm=True,
        action_distribution="squashed_normal",
    )
    key = jax.random.key(0)
    obs = jnp.asarray(
        np.random.default_rng(0).normal(0.0, 1.0, size=(512, 2418)), dtype=jnp.float32
    )
    variables = net.init(key, obs)
    y, _ = net.apply(variables, obs, mutable=["run_stats"])
    pi, _ = y
    a = pi.sample(seed=jax.random.key(1))
    return float((np.asarray(a) >= 0.99).mean())


def test_local_smoke() -> dict:
    if SMOKE_DIR.exists():
        shutil.rmtree(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.pop("JAX_PLATFORMS", None)  # smoke subprocess uses default CUDA backend
    env["PYTHONPATH"] = f"{ROOT / 'external/MuscleMimic'}:{ROOT / 'scripts'}"
    env["JAX_ENABLE_X64"] = "0"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    train_args = [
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
        "experiment.total_timesteps=20480",
        "experiment.lr=4e-4",
        "experiment.n_seeds=1",
        "experiment.seeds=[0]",
        "experiment.validation.active=false",
        "experiment.validation.num=1",
        "experiment.action_distribution=squashed_normal",
        "+experiment.init_std=0.8",
        "experiment.ppo_config.init_std=0.8",
        "experiment.squashed_log_std_min=-3.0",
        "experiment.squashed_log_std_max=0.5",
        "experiment.auto_resume=false",
        "experiment.resume_from=null",
        "experiment.save_checkpoints=true",
        "experiment.max_checkpoints_to_keep=2",
        f"+experiment.task_factory.params.amass_dataset_conf.rel_dataset_path=[{MOTION}]",
        "experiment.task_factory.params.amass_dataset_conf.dataset_group=null",
        "+experiment.task_factory.params.amass_dataset_conf.retargeting_method=gmr",
        "+experiment.task_factory.params.amass_dataset_conf.gmr_config.offset_to_ground=false",
        "+experiment.task_factory.params.amass_dataset_conf.gmr_config.skip_body_data=true",
        f"experiment.checkpoint_root={SMOKE_DIR / 'checkpoints'}",
        f"hydra.run.dir={SMOKE_DIR / 'hydra'}",
    ]
    peak = {"mb": 0, "samples": 0}
    stop_event = threading.Event()
    monitor = threading.Thread(target=_gpu_memory_monitor, args=(stop_event, peak), daemon=True)
    monitor.start()
    t0 = time.time()
    log_path = SMOKE_DIR / "train.log"
    with log_path.open("w") as log:
        proc = subprocess.run(train_args, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    train_wall = time.time() - t0
    stop_event.set()
    monitor.join(timeout=2)
    train_log = log_path.read_text(errors="ignore")
    train_rc = int(proc.returncode)
    train_ok = train_rc == 0
    ckpt = _find_latest_checkpoint(SMOKE_DIR / "checkpoints") if train_ok else None
    if ckpt is None:
        return {
            "pass": False,
            "stage": "train",
            "returncode": train_rc,
            "train_wall_s": round(train_wall, 2),
            "log_tail": train_log[-3000:],
        }

    # Load the trained checkpoint and verify every parameter is finite.
    from musclemimic.runner.eval_utils import load_checkpoint as load_up_ckpt

    config, agent_state, _meta = load_up_ckpt(ckpt)
    params = agent_state.train_state.params
    params_finite = _all_finite(params)
    train_config = {
        "action_distribution": config.experiment.get("action_distribution"),
        "init_std": config.experiment.get("init_std"),
        "log_std_mean": float(np.mean(np.asarray(params["log_std"]))),
        "log_std_min": float(np.min(np.asarray(params["log_std"]))),
        "log_std_max": float(np.max(np.asarray(params["log_std"]))),
    }

    # Evaluate beta=0.0 and beta=1.0 with eval_walk.py (2 seconds each).
    eval_results = {}
    for beta, noise_scale in ((0.0, 0.0), (1.0, 1.0)):
        out_dir = SMOKE_DIR / f"eval_beta{int(beta)}"
        cmd = [
            sys.executable, str(ROOT / "scripts/eval_walk.py"),
            "--checkpoint", ckpt,
            "--motion_path", MOTION,
            "--mode", "stochastic",
            "--noise_scale", str(noise_scale),
            "--seeds", "0",
            "--seconds", "2.0",
            "--horizon", "200",
            "--start_step", "0",
            "--out_dir", str(out_dir),
        ]
        logf = SMOKE_DIR / f"eval_beta{int(beta)}.log"
        t_e0 = time.time()
        with logf.open("w") as log:
            p_eval = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
        rec = {"returncode": int(p_eval.returncode), "wall_s": round(time.time() - t_e0, 2)}
        json_path = out_dir / "stochastic" / "stochastic_seed0.json"
        npz_path = out_dir / "stochastic" / "stochastic_seed0.npz"
        if json_path.exists():
            r = json.loads(json_path.read_text())
            ctrl = np.asarray(np.load(npz_path)["ctrl"]) if npz_path.exists() else np.zeros((0, 1))
            rec.update({
                "reason": r.get("reason"),
                "duration_s": r.get("duration_s"),
                "ctrl_saturation_fraction": r.get("ctrl_saturation_fraction"),
                "muscle_lower_bound_fraction": r.get("muscle_lower_bound_fraction"),
                "muscle_upper_bound_fraction": r.get("muscle_upper_bound_fraction"),
                "muscle_boundary_fraction": r.get("muscle_boundary_fraction"),
                "ctrl_out_of_01_fraction": r.get("ctrl_out_of_01_fraction"),
                "mean_ctrl_abs": r.get("mean_ctrl_abs"),
                "ctrl_min": float(ctrl.min()) if ctrl.size else None,
                "ctrl_max": float(ctrl.max()) if ctrl.size else None,
                "ctrl_finite": bool(np.isfinite(ctrl).all()) if ctrl.size else False,
                "ctrl_strictly_open_01": bool((ctrl > 0.0).all() and (ctrl < 1.0).all()) if ctrl.size else False,
                "all_finite_json": bool(all(
                    np.isfinite(v) for v in [r.get("duration_s", 0.0), r.get("mean_ctrl_abs", 0.0)]
                ) and r.get("reason") not in ("numeric_anomaly", "numerical_error")),
            })
        else:
            rec["log_tail"] = logf.read_text(errors="ignore")[-1500:]
        eval_results[f"beta_{beta:g}"] = rec

    initial_upper = _initial_upper_bound_fraction()
    beta0 = eval_results.get("beta_0", {})
    beta1 = eval_results.get("beta_1", {})

    def eval_ok(e):
        return bool(
            e.get("returncode") == 0
            and e.get("ctrl_finite")
            and e.get("ctrl_strictly_open_01")
            and abs(float(e.get("ctrl_out_of_01_fraction", 1.0))) == 0.0
            and e.get("all_finite_json", False)
        )

    total_timesteps = 20480
    throughput = total_timesteps / max(train_wall, 1e-6)
    out = {
        "train_returncode": train_rc,
        "train_wall_s": round(train_wall, 2),
        "train_log_path": str(log_path),
        "checkpoint": ckpt,
        "checkpoint_params_finite": params_finite,
        "train_config": train_config,
        "peak_gpu_memory_used_mb": int(peak["mb"]),
        "peak_gpu_memory_used_gib": round(peak["mb"] / 1024.0, 3),
        "gpu_memory_samples": int(peak["samples"]),
        "throughput_steps_per_s_end_to_end": round(throughput, 1),
        "total_timesteps": total_timesteps,
        "initial_muscle_upper_bound_fraction": initial_upper,
        "eval": eval_results,
        "train_log_tail": train_log[-1500:],
    }
    out["pass"] = bool(
        train_ok
        and params_finite
        and train_config.get("action_distribution") == "squashed_normal"
        and abs(float(train_config.get("init_std", -1.0)) - 0.8) < 1e-6
        and initial_upper < 0.05
        and eval_ok(beta0)
        and eval_ok(beta1)
        and peak["mb"] / 1024.0 < 7.5
    )
    return out


def main() -> int:
    report = {}
    report["forward_compat"] = test_forward_compat()
    report["math_precision"] = test_math_precision()
    report["local_smoke"] = test_local_smoke()
    report["all_pass"] = bool(
        all(v["pass"] for k, v in report.items() if isinstance(v, dict))
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"[wrote] {OUT} all_pass={report['all_pass']}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
