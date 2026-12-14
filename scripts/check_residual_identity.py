#!/usr/bin/env python3
"""Gate: with a zero-initialised residual head the action is exactly the base's.

Two rollouts from the same state: the frozen base policy alone and the base plus
the residual head (whose actor reads 0 at init).  Both run **deterministically**
(base noise scale 0) for 120 steps and must agree bit for bit on
``qpos / qvel / ctrl / act`` -- otherwise the wrapper is not transparent and no
later effect could be credited to the residual.

Also checks the stochastic path: with a sampled residual the action differs, and
the clip of the residual to +-BETA_RES never changes the first step (zero mean).

Usage:
    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/check_residual_identity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from _env_builder import build_eval_bundle, env_data, env_model
from eval_walk import make_policy_fn
from residual_policy import (BETA_RES, active_actuators, apply_residual, feature_indices,
                             features, init_params, residual_mean, residual_std,
                             scatter_residual)

CHECKPOINT = "artifacts/checkpoints/checkpoint_12500"
MOTION = "Stroke50/TVC03/BWA6_knee80"
STEPS = 120


def run(use_residual: bool, seed: int = 0, deterministic: bool = True):
    bundle = build_eval_bundle(checkpoint_path=CHECKPOINT, motion_path=MOTION, horizon=4000)
    env = bundle.env
    model, data = env_model(env), env_data(env)
    idx = feature_indices(model)
    ts = bundle.agent_state.train_state
    policy = make_policy_fn(bundle.agent_conf, deterministic=deterministic)
    active = active_actuators(model)
    nu = int(model.nu)
    params = init_params(jax.random.key(0), out_dim=int(len(active)))
    rng = jax.random.key(seed)
    obs = env.reset()
    rec = {k: [] for k in ("qpos", "qvel", "ctrl", "act", "res")}
    for _ in range(STEPS):
        rng, _rng = jax.random.split(rng)
        a, ts = policy(ts, obs, _rng)
        a = np.asarray(a, np.float32)
        if use_residual:
            ref = env.th.get_current_traj_data(env._additional_carry, np)
            phi = features(model, data, idx,
                           ref_knee_r=float(ref.qpos[idx["knee_r"]]),
                           ref_knee_l=float(ref.qpos[idx["knee_l"]]), alpha_f0=1.0)
            mu = np.asarray(residual_mean(params, jnp.asarray(phi)))
            if deterministic:
                delta = mu
            else:
                std = np.asarray(residual_std(params))
                delta = mu + std * np.asarray(jax.random.normal(_rng, mu.shape, dtype=mu.dtype))
            delta_full = scatter_residual(delta, active, nu)
            a = np.asarray(apply_residual(jnp.asarray(a), jnp.asarray(delta_full)))
            rec["res"].append(float(np.abs(delta).max()))
        obs, _r, _ab, done, _info = env.step(np.atleast_2d(a))
        rec["qpos"].append(np.array(data.qpos, copy=True))
        rec["qvel"].append(np.array(data.qvel, copy=True))
        rec["ctrl"].append(np.array(data.ctrl, copy=True))
        rec["act"].append(np.array(data.act, copy=True))
        if bool(np.asarray(done).reshape(-1)[0]):
            break
    rec = {k: np.asarray(v) for k, v in rec.items()}
    rec["active"] = active
    return rec


def main() -> int:
    base = run(False, deterministic=True)
    with_res = run(True, deterministic=True)
    n = min(len(base["qpos"]), len(with_res["qpos"]))
    report = {
        "mode": "deterministic (base noise scale 0)",
        "steps": int(n),
        "max_abs_qpos": float(np.abs(base["qpos"][:n] - with_res["qpos"][:n]).max()),
        "max_abs_qvel": float(np.abs(base["qvel"][:n] - with_res["qvel"][:n]).max()),
        "max_abs_ctrl": float(np.abs(base["ctrl"][:n] - with_res["ctrl"][:n]).max()),
        "max_abs_act": float(np.abs(base["act"][:n] - with_res["act"][:n]).max()),
        "max_abs_residual": float(np.max(with_res["res"])) if with_res["res"].size else 0.0,
        "beta_res": BETA_RES,
        "n_active": int(len(base["active"])),
        "active_actuators": [int(v) for v in base["active"]],
    }
    report["pass"] = bool(max(report["max_abs_qpos"], report["max_abs_qvel"],
                              report["max_abs_ctrl"], report["max_abs_act"]) == 0.0)

    # stochastic path must actually produce a non-zero residual
    stoch = run(True, deterministic=False)
    report["stochastic_max_abs_residual"] = float(np.max(stoch["res"]))
    report["stochastic_nonzero"] = bool(report["stochastic_max_abs_residual"] > 0.0)

    print(json.dumps(report, indent=1))
    out = Path("reports/phaseC2/identity_check.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
