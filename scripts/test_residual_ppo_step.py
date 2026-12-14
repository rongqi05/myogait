#!/usr/bin/env python3
"""Unit test for the residual PPO step (Step 1 gate).

Asserts, on synthetic batches:
  * the importance ratio is exactly 1.0 (+-1e-6) on the first epoch, because the
    stored log-prob was computed from the very same mu/sd;
  * actor loss, critic loss and gradients are finite, and a step actually moves
    both the actor and the critic parameters;
  * the residual std stays inside [STD_MIN, STD_MAX] after updates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from residual_policy import (BETA_RES, FEATURE_DIM, STD_MAX, STD_MIN, gaussian_logp,
                             init_params, residual_mean, residual_std)

# the residual v2 acts on the 80 lower-limb muscles (40 left + 40 right), so the
# unit test uses that output width
OUT_DIM = 80
from residual_ppo import ppo_loss, ppo_update

N = 64


def main() -> int:
    key = jax.random.key(0)
    k1, k2, k3 = jax.random.split(key, 3)
    params = init_params(key, out_dim=OUT_DIM)
    phi = jax.random.normal(k1, (N, FEATURE_DIM))
    mu = residual_mean(params, phi)
    std = residual_std(params)
    eps = jax.random.normal(k2, mu.shape)
    delta = mu + std * eps
    logp_old = gaussian_logp(delta, mu, std)
    adv = jnp.asarray(np.random.default_rng(0).normal(0, 1, N).astype(np.float32))
    ret = jnp.asarray(np.random.default_rng(1).normal(0, 1, N).astype(np.float32))
    val_old = critic_val = jnp.zeros(N)
    batch = (phi, delta, logp_old, adv, ret, val_old)

    loss0, m0 = ppo_loss(params, batch)
    ratio0 = float(m0["ratio_mean"])
    report = {
        "ratio_first_epoch": ratio0,
        "ratio_ok": bool(abs(ratio0 - 1.0) < 1e-6),
        "initial_pg_loss": float(m0["pg_loss"]),
        "initial_vf_loss": float(m0["vf_loss"]),
        "finite": bool(np.isfinite(float(loss0))),
    }

    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(3e-4))
    opt_state = opt.init(params)
    params2, opt_state, m2 = ppo_update(params, opt, opt_state, batch)
    d_actor = float(jnp.abs(params2["w3"] - params["w3"]).max())
    d_critic = float(jnp.abs(params2["cw3"] - params["cw3"]).max())
    std2 = residual_std(params2)
    report.update({
        "actor_moved": d_actor,
        "critic_moved": d_critic,
        "loss_after": float(m2["loss"]),
        "finite_after": bool(np.isfinite(float(m2["loss"])) and np.isfinite(d_actor)
                             and np.isfinite(d_critic)),
        "std_min": float(std2.min()), "std_max": float(std2.max()),
        "std_in_bounds": bool(float(std2.min()) >= STD_MIN - 1e-9
                              and float(std2.max()) <= STD_MAX + 1e-9),
    })
    report["pass"] = bool(report["ratio_ok"] and report["finite"] and report["finite_after"]
                          and report["actor_moved"] > 0 and report["critic_moved"] > 0
                          and report["std_in_bounds"])

    print(json.dumps(report, indent=1))
    out = Path("reports/phaseC2/ppo_step_unit_test.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
