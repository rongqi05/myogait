#!/usr/bin/env python3
"""Stage 1: from-scratch closed-loop PPO on MyoFullBody (MJX/warp).

No frozen base policy is loaded or used: only the upstream *environment config*
(checkpoint_12500 is used solely to construct the identical MyoFullBody/MJX
environment and reward/terminal handling).  The policy is a separate actor and
critic trained from randomly initialised weights.

Key properties:
  * full-body compact observation (583 dims) from ``hemi_mjx_env`` + clipped RunningNorm;
  * squashed Gaussian actions in (0, 1) mapped directly to the 354 muscle
    activations, with exact Jacobian-corrected log-prob and Gauss-Hermite
    entropy;
  * reconstructed reward (joint/velocity tracking, upright, heading, local
    pos/vel, contact phase alignment, alive height, activation energy and
    action smoothness penalties);
  * random initial phase (trajectory handler ``start_from_random_step``) and
    50 % mirrored-reference augmentation (or ``--mirror_prob 0/0.5/1``);
  * separate actor/critic networks, AdamW with weight decay mask, clipped value
    loss, absorbing/done-separated GAE, KL early stopping, and live stats for
    ``ctrl_saturation_fraction`` and ``||mu||_rms``.

Example local smoke::

    PYTHONPATH=external/MuscleMimic:scripts .venv-train/bin/python \\
      scripts/train_hemi_mjx.py --num_envs 64 --rollout_len 32 --updates 5 \\
      --save_every 5 --out_dir runs/stage1_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from hemi_mjx_env import (
    ClippedRunningNorm,
    DEFAULT_CHECKPOINT,
    DEFAULT_REWARD_WEIGHTS,
    N_MUSCLES,
    OBS_ACT,
    REWARD_TERM_NAMES,
    build_hemi_env,
    load_manifest_motions,
    normalise_jax,
    obs_layout,
)
from hemi_policy import (
    DEFAULT_INIT_BIAS,
    DEFAULT_LAMBDA_PRE,
    DEFAULT_STD_MAX,
    DEFAULT_STD_MIN,
    actor_mean,
    actor_std,
    build_optimizer,
    critic_value,
    init_params,
    ppo_update,
    save_checkpoint,
    squash_action,
    squashed_gaussian_logp,
)


def _gae(rew, val, done, absorbing, v_trunc, v_final, gamma, lam):
    """GAE with the absorbing / truncation split."""
    not_done = 1.0 - done.astype(jnp.float32)
    nxt = jnp.concatenate([val[1:], v_final[None]], axis=0)
    done_boot = jnp.where(absorbing, 0.0, v_trunc)
    next_val = jnp.where(done, done_boot, nxt)
    delta = rew + gamma * next_val - val

    def body(adv_next, xs):
        d, nd = xs
        adv = d + gamma * lam * nd * adv_next
        return adv, adv

    _, adv_rev = jax.lax.scan(body, jnp.zeros_like(val[0]), (delta[::-1], not_done[::-1]))
    adv = adv_rev[::-1]
    return adv, adv + val


def build_rollout(env, rollout_len: int, gamma: float, lam: float,
                  std_min: float, std_max: float):
    def rollout(params, norm_mean, norm_var, state, key):
        def body(carry, _):
            state, key = carry
            key, k_act = jax.random.split(key)
            obs_norm = normalise_jax(state.obs_raw, norm_mean, norm_var)
            mu = actor_mean(params, obs_norm)
            std = actor_std(params, std_min, std_max)
            u = mu + std * jax.random.normal(k_act, mu.shape, dtype=mu.dtype)
            a = squash_action(u)
            logp = squashed_gaussian_logp(u, mu, std)
            value = critic_value(params, obs_norm)

            _obs_new, reward, absorbing, done, info, next_state = env.step(state, a)
            trans_norm = normalise_jax(info["transition_obs"], norm_mean, norm_var)
            v_trunc = critic_value(params, trans_norm)

            sat_upper = jnp.mean((a >= 0.99).astype(jnp.float32), axis=-1)
            sat_lower = jnp.mean((a <= 0.01).astype(jnp.float32), axis=-1)
            sat = jnp.maximum(sat_upper, sat_lower)
            mu_sq = jnp.mean(mu ** 2, axis=-1)
            a_mean = jnp.mean(a, axis=-1)
            mu_action_mean = jnp.mean(squash_action(mu), axis=-1)

            out = (
                obs_norm, state.obs_raw, u, logp, value, reward,
                done.astype(jnp.float32), absorbing.astype(jnp.float32),
                v_trunc, info["episode_length_done"], info["reward_terms"],
                sat, sat_upper, sat_lower, mu_sq, a_mean, mu_action_mean,
            )
            return (next_state, key), out

        (state_f, key_f), out = jax.lax.scan(body, (state, key), None, rollout_len)
        (obs_norm, obs_raw, u, logp, value, rew, done, absorbing, v_trunc,
         ep_len_done, comps, sat, sat_upper, sat_lower, mu_sq, a_mean,
         mu_action_mean) = out

        obs_f = normalise_jax(state_f.obs_raw, norm_mean, norm_var)
        v_final = critic_value(params, obs_f)
        adv, ret = _gae(rew, value, done, absorbing, v_trunc, v_final, gamma, lam)

        aux = {
            "obs_norm": obs_norm, "obs_raw": obs_raw, "u": u, "logp": logp,
            "value": value, "rew": rew, "done": done, "absorbing": absorbing,
            "adv": adv, "ret": ret, "ep_len_done": ep_len_done, "reward_terms": comps,
            "sat": sat, "sat_upper": sat_upper, "sat_lower": sat_lower,
            "mu_sq": mu_sq, "a_mean": a_mean, "mu_action_mean": mu_action_mean,
        }
        return (state_f, key_f), aux

    return jax.jit(rollout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motions", nargs="*", default=None,
                    help="relative AMASS cache keys; default from the Stage-1 manifest slow_healthy set")
    ap.add_argument("--manifest", default="configs/stage1_dataset_manifest.json")
    ap.add_argument("--dataset", default="slow_healthy")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                    help="upstream checkpoint used only for the env config (no base policy is used)")
    ap.add_argument("--num_envs", type=int, default=64)
    ap.add_argument("--rollout_len", type=int, default=64)
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--anneal_lr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--grad_clip", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    # Joint (full 354-dim action) KL threshold; never divide this by 354.
    ap.add_argument("--kl_stop", type=float, default=0.06)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--ent_coef", type=float, default=0.0)
    ap.add_argument("--lambda_pre", type=float, default=DEFAULT_LAMBDA_PRE)
    ap.add_argument("--init_bias", type=float, default=DEFAULT_INIT_BIAS)
    ap.add_argument("--std_init", type=float, default=math.log(0.5))
    ap.add_argument("--std_min", type=float, default=DEFAULT_STD_MIN)
    ap.add_argument("--std_max", type=float, default=DEFAULT_STD_MAX)
    ap.add_argument("--actor_hidden", type=int, nargs="+", default=[512, 512])
    ap.add_argument("--critic_hidden", type=int, nargs="+", default=[512, 512])
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--mirror_prob", type=float, default=0.5)
    ap.add_argument("--backend", default="warp", choices=["warp", "jax"])
    ap.add_argument("--nconmax", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--out_dir", default="runs/stage1")
    ap.add_argument("--log_every", type=int, default=1)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.motions:
        motions = list(args.motions)
    else:
        motions = load_manifest_motions(args.manifest, args.dataset)
    print(f"[motions] {len(motions)} unique slow-healthy clips; mirror_prob={args.mirror_prob}", flush=True)
    for m in motions:
        print("  ", m, flush=True)

    t_build = time.time()
    env = build_hemi_env(
        motions, num_envs=args.num_envs, horizon=args.horizon, alpha=args.alpha,
        mirror_prob=args.mirror_prob, reward_weights=DEFAULT_REWARD_WEIGHTS,
        backend=args.backend, checkpoint_path=args.checkpoint,
        start_from_random_step=True, nconmax=args.nconmax,
    )
    print(f"[env] built in {time.time() - t_build:.1f}s: obs={env.obs_dim} act={env.act_dim} "
          f"expanded_motions={len(env.motions)}", flush=True)

    key = jax.random.key(args.seed)
    params = init_params(
        key, obs_dim=env.obs_dim, act_dim=env.act_dim,
        actor_hidden=tuple(args.actor_hidden), critic_hidden=tuple(args.critic_hidden),
        log_std_init=args.std_init, init_bias=args.init_bias,
    )
    n_trans = int(args.num_envs * args.rollout_len)
    mb_size = max(1, n_trans // args.minibatches)
    grad_steps_per_update = args.epochs * int(math.ceil(n_trans / mb_size))
    total_grad_steps = int(args.updates * grad_steps_per_update)
    opt = build_optimizer(params, args.lr, weight_decay=args.weight_decay,
                          clip_norm=args.grad_clip,
                          total_grad_steps=total_grad_steps, anneal_lr=args.anneal_lr)
    opt_state = opt.init(params)
    print(f"[optim] {args.lr} lr, wd={args.weight_decay}, {grad_steps_per_update} grad steps/update x "
          f"{args.updates} updates = {total_grad_steps}", flush=True)

    norm_mean = jnp.zeros(env.obs_dim, dtype=jnp.float32)
    norm_var = jnp.ones(env.obs_dim, dtype=jnp.float32)
    norm = ClippedRunningNorm(env.obs_dim)

    rollout_fn = build_rollout(env, args.rollout_len, args.gamma, args.lam,
                               args.std_min, args.std_max)

    @jax.jit
    def _step(params, opt_state, batch):
        return ppo_update(
            params, opt, opt_state, batch, clip_eps=args.clip_eps, vf_coef=args.vf_coef,
            ent_coef=args.ent_coef, lambda_pre=args.lambda_pre,
            std_min=args.std_min, std_max=args.std_max,
        )

    key, reset_key = jax.random.split(key)
    reset_keys = jax.random.split(reset_key, args.num_envs)
    obs0, state = env.reset(reset_keys)
    print(f"[reset] initial obs shape {obs0.shape}", flush=True)

    rows = []
    t0 = time.time()
    for update in range(1, args.updates + 1):
        key, k_roll = jax.random.split(key)
        (state, _kf), aux = rollout_fn(params, norm_mean, norm_var, state, k_roll)

        obs_norm = np.asarray(aux["obs_norm"]).reshape(n_trans, env.obs_dim)
        obs_raw = np.asarray(aux["obs_raw"]).reshape(n_trans, env.obs_dim)
        u_all = np.asarray(aux["u"]).reshape(n_trans, env.act_dim)
        logp_all = np.asarray(aux["logp"]).reshape(n_trans)
        val_all = np.asarray(aux["value"]).reshape(n_trans)
        adv_all = np.asarray(aux["adv"]).reshape(n_trans)
        ret_all = np.asarray(aux["ret"]).reshape(n_trans)
        rew_all = np.asarray(aux["rew"]).reshape(n_trans)
        done_all = np.asarray(aux["done"]).reshape(n_trans)
        absorbing_all = np.asarray(aux["absorbing"]).reshape(n_trans)
        sat = float(np.mean(np.asarray(aux["sat"])))
        sat_upper = float(np.mean(np.asarray(aux["sat_upper"])))
        sat_lower = float(np.mean(np.asarray(aux["sat_lower"])))
        mu_rms = float(np.sqrt(np.mean(np.asarray(aux["mu_sq"]))))
        a_mean = float(np.mean(np.asarray(aux["a_mean"])))
        action_mean_det = float(np.mean(np.asarray(aux["mu_action_mean"])))
        # Observed muscle activation state data.act from the raw observation.
        act_obs_all = obs_raw[:, OBS_ACT:OBS_ACT + N_MUSCLES]
        act_mean = float(np.mean(act_obs_all))
        act_p95 = float(np.percentile(act_obs_all, 95))
        ep_done = np.asarray(aux["ep_len_done"]).reshape(n_trans)
        done_mask = done_all > 0.5
        done_count = int(done_mask.sum())
        mean_ep_len = float(ep_done[done_mask].mean()) if done_count else 0.0
        comps = np.asarray(aux["reward_terms"]).reshape(n_trans, len(REWARD_TERM_NAMES))
        rew_mat = rew_all.reshape(args.rollout_len, args.num_envs)
        done_mat = done_all.reshape(args.rollout_len, args.num_envs)
        running_ret = np.zeros(args.num_envs, dtype=np.float64)
        episode_returns = []
        for t in range(args.rollout_len):
            running_ret += rew_mat[t]
            ended = done_mat[t] > 0.5
            if ended.any():
                episode_returns.extend(running_ret[ended].tolist())
                running_ret[ended] = 0.0
        episode_return = float(np.mean(episode_returns)) if episode_returns else 0.0

        norm.update(obs_raw)
        norm_mean = jnp.asarray(norm.mean, jnp.float32)
        norm_var = jnp.asarray(norm.var, jnp.float32)

        batch_full = (
            jnp.asarray(obs_norm, jnp.float32), jnp.asarray(u_all, jnp.float32),
            jnp.asarray(logp_all, jnp.float32), jnp.asarray(adv_all, jnp.float32),
            jnp.asarray(ret_all, jnp.float32), jnp.asarray(val_all, jnp.float32),
        )
        metrics = {}
        stop = False
        planned_minibatches = args.epochs * int(math.ceil(n_trans / mb_size))
        executed_minibatches = 0
        for ep in range(args.epochs):
            perm = np.random.default_rng([args.seed, update, ep]).permutation(n_trans)
            for i in range(0, n_trans, mb_size):
                sel = jnp.asarray(perm[i:i + mb_size])
                params, opt_state, metrics = _step(params, opt_state, tuple(x[sel] for x in batch_full))
                executed_minibatches += 1
                if float(metrics["approx_kl"]) > args.kl_stop:
                    stop = True
                    break
            if stop:
                break

        row = {
            "update": update,
            "loss": round(float(metrics.get("loss", float("nan"))), 4),
            "pg_loss": round(float(metrics.get("pg_loss", float("nan"))), 4),
            "vf_loss": round(float(metrics.get("vf_loss", float("nan"))), 4),
            "entropy_mean": round(float(metrics.get("entropy_mean", float("nan"))), 4),
            "pre_act_reg": round(float(metrics.get("pre_act_reg", float("nan"))), 5),
            "approx_kl": round(float(metrics.get("approx_kl", float("nan"))), 5),
            "clip_frac": round(float(metrics.get("clip_frac", float("nan"))), 4),
            "explained_var": round(float(metrics.get("explained_var", float("nan"))), 4),
            "mu_rms": round(mu_rms, 5),
            "param_mu_rms": round(float(metrics.get("mu_rms", float("nan"))), 5),
            "std_mean": round(float(metrics.get("std_mean", float("nan"))), 5),
            "ctrl_saturation_fraction": round(sat, 5),
            "ctrl_saturation_upper": round(sat_upper, 5),
            "ctrl_saturation_lower": round(sat_lower, 5),
            "action_mean": round(a_mean, 5),
            "action_mean_det": round(action_mean_det, 5),
            "act_mean": round(act_mean, 5),
            "act_p95": round(act_p95, 5),
            "episode_return": round(episode_return, 4),
            "executed_minibatches": int(executed_minibatches),
            "planned_minibatches": int(planned_minibatches),
            "kl_stop_triggered": bool(stop),
            "reward_mean": round(float(rew_all.mean()), 4),
            "termination_rate": round(float(done_all.mean()), 4),
            "terminated_rate": round(float(absorbing_all.mean()), 4),
            "episodes_done": done_count,
            "mean_episode_duration_s": round(mean_ep_len * 0.01, 3),
            "wall_s": round(time.time() - t0, 1),
        }
        for j, name in enumerate(REWARD_TERM_NAMES):
            row[f"reward_{name}"] = round(float(comps[:, j].mean()), 4)
        rows.append(row)
        if update == 1 or update % max(1, args.log_every) == 0 or update == args.updates:
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)

        if args.save_every and update % args.save_every == 0:
            meta = {
                "stage": "stage1", "update": update, "obs_layout": obs_layout(),
                "obs_dim": env.obs_dim, "act_dim": env.act_dim,
                "actor_hidden": list(args.actor_hidden), "critic_hidden": list(args.critic_hidden),
                "std_min": args.std_min, "std_max": args.std_max,
                "alpha": args.alpha, "mirror_prob": args.mirror_prob,
                "init_bias": args.init_bias,
                "motions": motions, "expanded_motions": env.motions,
                "reward_weights": DEFAULT_REWARD_WEIGHTS,
            }
            save_checkpoint(out_dir / f"hemi_policy_u{update}.npz", params, norm.state_dict(), meta)
            print(f"[ckpt] {out_dir / f'hemi_policy_u{update}.npz'} @ {time.time() - t0:.0f}s", flush=True)

    meta = {
        "stage": "stage1", "update": args.updates, "obs_layout": obs_layout(),
        "obs_dim": env.obs_dim, "act_dim": env.act_dim,
        "actor_hidden": list(args.actor_hidden), "critic_hidden": list(args.critic_hidden),
        "std_min": args.std_min, "std_max": args.std_max,
        "alpha": args.alpha, "mirror_prob": args.mirror_prob,
        "init_bias": args.init_bias,
        "motions": motions, "expanded_motions": env.motions,
        "reward_weights": DEFAULT_REWARD_WEIGHTS, "args": vars(args),
    }
    ckpt = save_checkpoint(out_dir / "hemi_policy.npz", params, norm.state_dict(), meta)
    if rows:
        with open(out_dir / "train_curve.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / "train_args.json").write_text(json.dumps({
        "args": vars(args), "wall_s": round(time.time() - t0, 1),
        "obs_layout": obs_layout(), "expanded_motions": env.motions,
    }, indent=2))
    print(f"wrote {ckpt} ({time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
