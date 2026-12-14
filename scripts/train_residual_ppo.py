#!/usr/bin/env python3
"""Minimal PPO trainer for the action-level residual head (Phase C2).

The base walking policy is frozen; only the residual MLP (256x128, ~50k params)
and its own log_std are updated, with a private Adam optimiser.  That side-steps
both problems seen earlier: whole-network finetuning forgets (Phase B) and Muon
dilutes a newly added input channel (Phase 2C, 0.45 % sensitivity).

Each update collects ``--n-steps`` environment steps on one MuJoCo environment,
computes GAE and does ``--epochs`` minibatch Adam steps on

    J = E[ min(r_t A_t, clip(r_t, 1-eps, 1+ eps) A_t) ] - c_e * E[H(pi)]

Training episodes sample the leg-strength multiplier ``alpha`` from
``--f0_set`` (default 1.0,0.85,0.70) so one head covers the weakness course.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/train_residual_ppo.py \
        --motion Stroke50/TVC03/BWA6_knee80 --updates 100 --out runs/phaseC/residual_head.npz
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from _env_builder import build_eval_bundle, env_data, env_model, scale_muscle_groups
from eval_walk import make_policy_fn
from residual_policy import BETA_RES, FEATURE_DIM, combine, feature_indices, features, init_params


def gae(rewards, values, dones, gamma=0.99, lam=0.95):
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_val = 0.0 if dones[t] else (values[t + 1] if t + 1 < len(values) else 0.0)
        delta = rewards[t] + gamma * next_val - values[t]
        last = delta + gamma * lam * (0.0 if dones[t] else last)
        adv[t] = last
    return adv, adv + values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", default="Stroke50/TVC03/BWA6_knee80")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--n_steps", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--f0_set", type=float, nargs="+", default=[1.0, 0.85, 0.70])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/phaseC/residual_head.npz")
    args = ap.parse_args()

    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.motion, horizon=4000)
    env = bundle.env
    model, data = env_model(env), env_data(env)
    idx = feature_indices(model)
    base_policy = make_policy_fn(bundle.agent_conf, deterministic=False)
    ts0 = bundle.agent_state.train_state
    orig_f0 = model.actuator_gainprm[:, 2].copy()

    params = init_params(jax.random.key(args.seed))
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(args.lr))
    opt_state = opt.init(params)
    log = [{"update": 0, "loss": None, "mean_return": None, "survival": None}]
    t0 = time.time()

    def _mlp(params, phi):
        x = jax.nn.relu(phi @ params["w1"] + params["b1"])
        x = jax.nn.relu(x @ params["w2"] + params["b2"])
        return x @ params["w3"] + params["b3"]

    mlp_jit = jax.jit(_mlp)

    @jax.jit
    def ppo_step(params, opt_state, phi, a_old, adv, logp_old, clip_eps=0.2, ent_coef=0.0):
        def loss_fn(p):
            mu = BETA_RES * jnp.tanh(_mlp(p, phi))
            std = jnp.exp(p["log_std"])
            logp = -0.5 * jnp.sum(((a_old - mu) / std) ** 2, axis=-1) - jnp.sum(jnp.log(std))
            ratio = jnp.exp(jnp.clip(logp - logp_old, -20.0, 20.0))
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            surr = jnp.minimum(ratio * adv_n, jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps) * adv_n)
            return -surr.mean()

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    rng = jax.random.key(args.seed)
    for update in range(1, args.updates + 1):
        # fresh episode (with a random alpha and a random start frame)
        env.reset()
        ts = ts0
        alpha = float(np.random.default_rng(args.seed + update).choice(args.f0_set))
        # restore the original F0 first: scale_muscle_groups multiplies in place
        model.actuator_gainprm[:, 2] = orig_f0
        if alpha != 1.0:
            scale_muscle_groups(model, left_lower=alpha, right_lower=1.0)
        obs = env.reset()
        buf = {k: [] for k in ("phi", "a", "logp", "r", "v", "done")}
        steps = 0
        episode_return = 0.0
        while steps < args.n_steps:
            rng, _rng = jax.random.split(rng)
            a_base, ts = base_policy(ts, obs, _rng)
            a_base = np.asarray(a_base, np.float32)
            ref = env.th.get_current_traj_data(env._additional_carry, np)
            phi = features(model, data, idx,
                           ref_knee_r=float(ref.qpos[idx["knee_r"]]),
                           ref_knee_l=float(ref.qpos[idx["knee_l"]]),
                           w_left=1.0, w_right=1.0, alpha_f0=alpha)
            mu_res = BETA_RES * np.asarray(mlp_jit(params, jnp.asarray(phi)))
            std = np.exp(np.asarray(params["log_std"]))
            eps = np.asarray(jax.random.normal(jax.random.fold_in(_rng, steps), mu_res.shape))
            residual_action = mu_res + std * eps
            a_full = a_base + residual_action
            # log-prob of the *residual* component
            logp = float(-0.5 * np.sum(((residual_action - mu_res) / std) ** 2)
                         - np.sum(np.log(std)))
            obs, reward, _ab, done, _info = env.step(np.atleast_2d(a_full))
            done = bool(np.asarray(done).reshape(-1)[0])
            buf["phi"].append(phi); buf["a"].append(residual_action); buf["logp"].append(logp)
            buf["r"].append(float(np.asarray(reward).reshape(-1)[0])); buf["v"].append(0.0)
            buf["done"].append(done)
            episode_return += buf["r"][-1]
            steps += 1
            if done:
                obs = env.reset()
                ts = ts0
        adv, _ret = gae(np.asarray(buf["r"], np.float32), np.zeros(len(buf["r"]), np.float32),
                        np.asarray(buf["done"], bool))
        phi_arr = jnp.asarray(np.asarray(buf["phi"], np.float32))
        a_arr = jnp.asarray(np.asarray(buf["a"], np.float32))
        adv_arr = jnp.asarray(adv.astype(np.float32))
        logp_arr = jnp.asarray(np.asarray(buf["logp"], np.float32))
        for _ in range(args.epochs):
            for i in range(0, len(buf["r"]), args.minibatch):
                sl = slice(i, i + args.minibatch)
                params, opt_state, loss = ppo_step(params, opt_state, phi_arr[sl], a_arr[sl],
                                                   adv_arr[sl], logp_arr[sl])
        log.append({"update": update, "loss": float(loss), "mean_return": float(episode_return)})
        if update % 10 == 0 or update == 1:
            print(f"update {update:4d}  loss {float(loss):8.3f}  ep_return {episode_return:8.1f}  "
                  f"t {time.time() - t0:6.1f}s", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **{k: np.asarray(v) for k, v in params.items()})
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {"args": vars(args), "log": log[-1], "wall_s": round(time.time() - t0, 1)}, indent=2))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
