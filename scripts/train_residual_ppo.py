#!/usr/bin/env python3
"""PPO trainer for the action-level residual head (Phase C2, CPU reference loop).

The frozen base walking policy produces ``u_base = pi(s)``; a small MLP and its
separate critic are trained with their own Adam optimiser.  That side-steps both
problems seen earlier: whole-network finetuning forgets (Phase B) and Muon
dilutes a newly added input channel (Phase 2C, 0.45 % sensitivity).

Contract with the environment (identical in rollout, PPO update and eval):

    mu(phi) = BETA_RES * tanh(mlp(phi))                  residual_policy.residual_mean
    delta   ~ N(mu, sigma^2)                             sampled in the unbounded space
    u       = clip(u_base + clip(delta, -BETA_RES, BETA_RES), -1, 1)

Log-probs are Gaussian log-probs of ``delta`` so ``ratio == 1`` on the first
epoch by construction; ``delta_clip_frac`` is logged to show how often the
[-BETA_RES, BETA_RES] clamp is active.

GAE distinguishes ``terminated`` (physical fall: bootstrap 0) from ``truncated``
(the rollout boundary: bootstrap V(s_T)).

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/train_residual_ppo.py \
        --motion Stroke50/TVC03/BWA6_knee80 --updates 50 --base_noise_scale 0.0 \
        --out-dir runs/residual_c2_cpu
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from _env_builder import build_eval_bundle, env_data, env_model, scale_muscle_groups
from eval_walk import make_policy_fn
from residual_policy import (BETA_RES, FEATURE_DIM, apply_residual, critic_value,
                             feature_indices, features, gaussian_logp, init_params,
                             residual_mean, residual_std)
from residual_ppo import CLIP_EPS, ppo_update


class RunningNorm:
    """Feature normaliser (RunningMeanStd) shared by rollout and PPO update."""

    def __init__(self, dim: int):
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, np.float64)
        if x.ndim == 1:
            x = x[None]
        b_mean = x.mean(axis=0)
        b_var = x.var(axis=0)
        b_n = x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_n
        self.mean += delta * b_n / tot
        m_a = self.var * self.count
        m_b = b_var * b_n
        self.var = (m_a + m_b + delta ** 2 * self.count * b_n / tot) / tot
        self.count = tot

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, np.float64) - self.mean) / np.sqrt(self.var + 1e-8)).astype(np.float32)


def gae(rewards, values, terminated, truncated_last, gamma=0.99, lam=0.95):
    """GAE with a proper terminal/truncation split.

    ``terminated`` marks a physical fall (bootstrap 0); ``truncated_last`` is the
    value of the state after the final step, used only if the rollout did not end
    in a termination (i.e. the episode was cut by the horizon).
    """
    n = len(rewards)
    adv = np.zeros(n, np.float64)
    last = 0.0
    for t in reversed(range(n)):
        if terminated[t]:
            next_val, not_done = 0.0, 0.0
        elif t + 1 < n:
            next_val, not_done = float(values[t + 1]), 1.0
        else:
            next_val, not_done = float(truncated_last), 1.0
        delta = rewards[t] + gamma * next_val - values[t]
        last = delta + gamma * lam * not_done * last
        adv[t] = last
    return adv, adv + np.asarray(values, np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", default="Stroke50/TVC03/BWA6_knee80")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--updates", type=int, default=50)
    ap.add_argument("--n_steps", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip_eps", type=float, default=CLIP_EPS)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--ent_coef", type=float, default=0.0)
    ap.add_argument("--beta_res", type=float, default=BETA_RES)
    ap.add_argument("--f0_set", type=float, nargs="+", default=[1.0, 0.85, 0.70])
    ap.add_argument("--base_noise_scale", type=float, default=0.0,
                    help="noise multiplier of the frozen base policy (0.0 = deterministic base)")
    ap.add_argument("--res_penalty", type=float, default=0.005,
                    help="reward penalty on mean(delta^2) of the applied residual")
    ap.add_argument("--res_smooth", type=float, default=0.002,
                    help="reward penalty on mean((delta_t - delta_{t-1})^2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=0, help="0 = only at the end")
    ap.add_argument("--out-dir", default="runs/residual_c2_cpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.motion, horizon=4000)
    env = bundle.env
    model, data = env_model(env), env_data(env)
    idx = feature_indices(model)
    base_policy = make_policy_fn(bundle.agent_conf,
                                 deterministic=args.base_noise_scale == 0.0,
                                 noise_scale=args.base_noise_scale)
    ts0 = bundle.agent_state.train_state
    orig_f0 = model.actuator_gainprm[:, 2].copy()

    params = init_params(jax.random.key(args.seed))
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(args.lr))
    opt_state = opt.init(params)
    norm = RunningNorm(FEATURE_DIM)

    _res_mean = jax.jit(lambda p, phi, b: residual_mean(p, phi, b))
    _res_std = jax.jit(residual_std)
    _critic = jax.jit(critic_value)
    _apply = jax.jit(lambda u, d, b: apply_residual(u, d, b))

    @jax.jit
    def _step(params, opt_state, batch):
        # `opt` and the scalar hyper-parameters are closed over, not traced
        return ppo_update(params, opt, opt_state, batch, clip_eps=args.clip_eps,
                          vf_coef=args.vf_coef, ent_coef=args.ent_coef,
                          beta_res=args.beta_res)

    def raw_features(alpha):
        ref = env.th.get_current_traj_data(env._additional_carry, np)
        return features(model, data, idx,
                        ref_knee_r=float(ref.qpos[idx["knee_r"]]),
                        ref_knee_l=float(ref.qpos[idx["knee_l"]]),
                        alpha_f0=alpha)

    rng = jax.random.key(args.seed)
    rows = []
    t0 = time.time()
    last_ckpt = 0

    for update in range(1, args.updates + 1):
        alpha = float(np.random.default_rng(args.seed * 1000 + update).choice(args.f0_set))
        model.actuator_gainprm[:, 2] = orig_f0
        if alpha != 1.0:
            scale_muscle_groups(model, left_lower=alpha, right_lower=1.0)
        obs = env.reset()
        ts = ts0

        buf = {k: [] for k in ("phi", "delta", "logp", "r", "v", "term", "phi_raw")}
        prev_delta = np.zeros(model.nu, np.float32)
        steps = 0
        episode_return = 0.0
        while steps < args.n_steps:
            rng, _rng = jax.random.split(rng)
            a_base, ts = base_policy(ts, obs, _rng)
            a_base = np.asarray(a_base, np.float32)

            phi_raw = raw_features(alpha)
            phi = norm(phi_raw)
            phi_j = jnp.asarray(phi)[None]
            mu = np.asarray(_res_mean(params, phi_j, args.beta_res))[0]
            std = np.asarray(_res_std(params))
            delta = mu + std * np.asarray(jax.random.normal(
                jax.random.fold_in(_rng, steps), shape=mu.shape))
            a_full = np.asarray(_apply(jnp.asarray(a_base), jnp.asarray(delta), args.beta_res))

            logp = float(jnp.asarray(gaussian_logp(jnp.asarray(delta), jnp.asarray(mu),
                                                   jnp.asarray(std))))
            value = float(np.asarray(_critic(params, phi_j))[0])

            obs, reward, _ab, done, _info = env.step(np.atleast_2d(a_full))
            r = float(np.asarray(reward).reshape(-1)[0])
            r -= args.res_penalty * float(np.mean(delta ** 2))
            r -= args.res_smooth * float(np.mean((delta - prev_delta) ** 2))
            prev_delta = delta
            terminated = bool(np.asarray(done).reshape(-1)[0])

            buf["phi"].append(phi); buf["phi_raw"].append(phi_raw)
            buf["delta"].append(delta); buf["logp"].append(logp)
            buf["r"].append(r); buf["v"].append(value); buf["term"].append(terminated)
            episode_return += r
            steps += 1
            if terminated:
                obs = env.reset()
                ts = ts0
                prev_delta = np.zeros(model.nu, np.float32)

        phi_arr = np.asarray(buf["phi"], np.float32)
        delta_arr = np.asarray(buf["delta"], np.float32)
        logp_arr = np.asarray(buf["logp"], np.float32)
        val_arr = np.asarray(buf["v"], np.float32)
        rew_arr = np.asarray(buf["r"], np.float32)
        term_arr = np.asarray(buf["term"], bool)

        # bootstrap value of the state after the last step (only used when truncated)
        truncated_last = 0.0
        if not term_arr[-1]:
            phi_end = norm(raw_features(alpha))
            truncated_last = float(np.asarray(_critic(params, jnp.asarray(phi_end)[None]))[0])

        adv, ret = gae(rew_arr, val_arr, term_arr, truncated_last, args.gamma, args.lam)
        norm.update(np.asarray(buf["phi_raw"], np.float64))

        batch = (jnp.asarray(phi_arr), jnp.asarray(delta_arr), jnp.asarray(logp_arr),
                 jnp.asarray(adv.astype(np.float32)), jnp.asarray(ret.astype(np.float32)),
                 jnp.asarray(val_arr))
        n = len(phi_arr)
        metrics = {}
        for _ in range(args.epochs):
            perm = np.random.default_rng(args.seed + update).permutation(n)
            for i in range(0, n, args.minibatch):
                sel = jnp.asarray(perm[i:i + args.minibatch])
                params, opt_state, metrics = _step(
                    params, opt_state, tuple(b[sel] for b in batch))

        row = {
            "update": update,
            "alpha": alpha,
            "ep_return": round(episode_return, 3),
            "terminated": int(term_arr.sum()),
            "loss": round(float(metrics["loss"]), 4),
            "pg_loss": round(float(metrics["pg_loss"]), 4),
            "vf_loss": round(float(metrics["vf_loss"]), 4),
            "approx_kl": round(float(metrics["approx_kl"]), 5),
            "clip_frac": round(float(metrics["clip_frac"]), 4),
            "ratio_mean": round(float(metrics["ratio_mean"]), 5),
            "explained_var": round(float(metrics["explained_var"]), 4),
            "delta_rms": round(float(np.sqrt(np.mean(delta_arr ** 2))), 5),
            "delta_clip_frac": round(float(np.mean(np.abs(delta_arr) > args.beta_res)), 4),
            "std_mean": round(float(np.mean(np.asarray(_res_std(params)))), 5),
            "wall_s": round(time.time() - t0, 1),
        }
        rows.append(row)
        if update == 1 or update % 5 == 0:
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)

        if args.save_every and update - last_ckpt >= args.save_every:
            last_ckpt = update
            np.savez(out_dir / f"residual_head_u{update}.npz",
                     **{k: np.asarray(v) for k, v in params.items()})

    np.savez(out_dir / "residual_head.npz", **{k: np.asarray(v) for k, v in params.items()})
    with open(out_dir / "train_curve.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "train_args.json").write_text(json.dumps(
        {"args": vars(args), "wall_s": round(time.time() - t0, 1)}, indent=2))
    print("wrote", out_dir / "residual_head.npz", f"({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
