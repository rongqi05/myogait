"""Phase C2 Step 2: MJX (GPU) parallel PPO trainer for the action-level residual head.

Frozen base policy (``checkpoint_12500``) + residual MLP/critic trained with
their own Adam optimiser, exactly the same action contract as the CPU trainer:

    mu(phi) = beta_res * tanh(mlp(phi))
    delta   ~ N(mu, std^2)                  sampled in the unbounded residual space
    u       = clip(u_base + clip(delta, +-beta_res), -1, 1)

Rollouts run on the MJX GPU backend (``mujoco_warp``) with ``jax.vmap`` over
``num_envs`` and ``jax.lax.scan`` over ``rollout_len``.  Three ``alpha`` buckets
(left lower-limb F0 = 1.0 / 0.85 / 0.70, scaled in ``actuator_gainprm[:, 2]``)
are built as separate static MJX models and their transitions are concatenated
into one PPO batch.  Reference motions are sampled uniformly across the list of
``--motions`` (repeat a path to weight it).

Reward = env ``MimicReward`` (unchanged) plus the two residual regularisers

    -res_penalty * mean(delta^2) - res_smooth * mean((delta_t - delta_{t-1})^2)

Logs ``approx_kl``, ``clip_frac``, ``explained_var``, ``delta_rms``,
``delta_clip_frac``, ``std_mean`` and per-bucket reward to ``train_curve.csv``.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv-train/bin/python scripts/train_residual_mjx.py \
        --motions Stroke50/TVC03/BWA6_knee80 Stroke50/TVC33/BWA04 \
        --num_envs 24 --rollout_len 64 --updates 300 --base_noise_scale 1.0 \
        --out_dir runs/residual_c2_mjx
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

from mjx_env import (CHECKPOINT, build_mjx_env, make_features_jax, ref_qpos_from_carry,
                     unwrap_mjx_state)
from residual_policy import (BETA_RES, FEATURE_DIM, STD_MAX, STD_MIN, active_actuators,
                             apply_residual, critic_value, gaussian_logp, init_params, mlp_out,
                             normalise, residual_std, save_head, scatter_residual, RunningNorm)
from residual_ppo import ppo_update


def _gae(rew, val, done, absorbing, v_trunc, v_final, gamma, lam):
    """GAE over a (T, B) rollout with the ``absorbing`` / ``done`` split.

    done[t] & absorbing[t]  -> physical fall, bootstrap 0
    done[t] & ~absorbing[t] -> truncation (clip end / horizon), bootstrap v_trunc[t]
    not done                -> bootstrap val[t+1] (val[t+1] for t = T-1 is v_final)
    """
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


def build_rollout(env, feats_jax, base_apply, base_vars, th, alpha, beta_res,
                  base_noise_scale, gamma, lam, res_penalty, res_smooth, rollout_len, nuisance,
                  active_idx, std_lo, std_hi):
    """Return a jitted ``rollout(params, norm_mean, norm_var, env_state, obs, key)``."""

    def rollout(params, norm_mean, norm_var, env_state, obs, key):
        def body(carry, _):
            env_state, obs, key, prev_mu = carry
            key, k_act, k_res = jax.random.split(key, 3)

            (pi, _value), _upd = base_apply(base_vars, obs, mutable=["run_stats"])
            a_mean = pi.mean()
            if base_noise_scale == 0.0:
                a_base = a_mean
            elif base_noise_scale == 1.0:
                a_base = pi.sample(seed=k_act)
            else:
                a_base = a_mean + base_noise_scale * pi.stddev() * jax.random.normal(k_act, a_mean.shape)

            mjx_state = unwrap_mjx_state(env_state)
            ref_qpos = ref_qpos_from_carry(th, mjx_state.additional_carry)
            phi_raw = feats_jax(mjx_state.data, ref_qpos, alpha)
            phi = normalise(phi_raw, norm_mean, norm_var)

            mu = beta_res * jnp.tanh(mlp_out(params, phi))
            std = residual_std(params, std_lo, std_hi)
            delta = mu + std * jax.random.normal(k_res, mu.shape)
            logp = gaussian_logp(delta, mu, std)
            value = critic_value(params, phi)

            a = apply_residual(a_base, scatter_residual(delta, active_idx, nuisance), beta_res)
            # regularise the deterministic mean, not the exploration noise
            obs2, rew, absorbing, done, _info, env_state2, trans_state, _tobs = \
                env.step_with_transition(env_state, a)
            rew = rew - res_penalty * jnp.mean(mu ** 2, axis=-1)
            rew = rew - res_smooth * jnp.mean((mu - prev_mu) ** 2, axis=-1)
            prev_mu = jnp.where(done[:, None], 0.0, mu)

            # truncation bootstrap: V of the terminal state (pre-auto-reset)
            t_mjx = unwrap_mjx_state(trans_state)
            t_phi = feats_jax(t_mjx.data, ref_qpos_from_carry(th, t_mjx.additional_carry), alpha)
            v_trunc = critic_value(params, normalise(t_phi, norm_mean, norm_var))

            carry = (env_state2, obs2, key, prev_mu)
            out = (phi, phi_raw, delta, mu, logp, value, rew, done.astype(jnp.float32),
                   absorbing.astype(jnp.float32), v_trunc)
            return carry, out

        init = (env_state, obs, key, jnp.zeros((obs.shape[0], len(active_idx)), jnp.float32))
        (env_state_f, obs_f, key_f, _pm), out = jax.lax.scan(body, init, None, rollout_len)
        phi, phi_raw, delta, mu, logp, value, rew, done, absorbing, v_trunc = out

        # bootstrap value of the state after the rollout (used when the last step is not done)
        mjx_state = unwrap_mjx_state(env_state_f)
        phi_raw_f = feats_jax(mjx_state.data, ref_qpos_from_carry(th, mjx_state.additional_carry), alpha)
        phi_f = normalise(phi_raw_f, norm_mean, norm_var)
        v_final = critic_value(params, phi_f)

        adv, ret = _gae(rew, value, done, absorbing, v_trunc, v_final, gamma, lam)
        aux = {"phi_raw": phi_raw, "rew": rew, "done": done, "absorbing": absorbing,
               "delta": delta, "mu": mu, "value": value, "adv": adv, "ret": ret, "logp": logp}
        return (env_state_f, obs_f, key_f), aux

    return jax.jit(rollout)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motions", nargs="+",
                    default=["Stroke50/TVC03/BWA6_knee80", "Stroke50/TVC33/BWA04"])
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--num_envs", type=int, default=24, help="total; split evenly over alpha buckets")
    ap.add_argument("--rollout_len", type=int, default=64)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--anneal_lr", action="store_true")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--kl_stop", type=float, default=0.03)
    ap.add_argument("--vf_coef", type=float, default=0.5)
    ap.add_argument("--ent_coef", type=float, default=0.0)
    ap.add_argument("--beta_res", type=float, default=BETA_RES)
    ap.add_argument("--std_init", type=float, default=0.04)
    ap.add_argument("--std_min", type=float, default=STD_MIN)
    ap.add_argument("--std_max", type=float, default=STD_MAX)
    ap.add_argument("--f0_set", type=float, nargs="+", default=[1.0, 0.85, 0.70])
    ap.add_argument("--base_noise_scale", type=float, default=1.0)
    ap.add_argument("--res_penalty", type=float, default=0.005)
    ap.add_argument("--res_smooth", type=float, default=0.002)
    ap.add_argument("--horizon", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--out_dir", default="runs/residual_c2_mjx")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from musclemimic.algorithms import PPOJax
    from musclemimic.runner.eval_utils import load_checkpoint

    config, agent_state, _meta = load_checkpoint(args.checkpoint)
    base_vars = {"params": agent_state.train_state.params,
                 "run_stats": agent_state.train_state.run_stats}

    n_buckets = len(args.f0_set)
    per_bucket = max(1, args.num_envs // n_buckets)
    buckets = []
    for alpha in args.f0_set:
        env, consts = build_mjx_env(args.motions, num_envs=per_bucket, horizon=args.horizon,
                                    f0_left_lower=float(alpha), seed=args.seed)
        base_env = env
        for _ in range(10):
            if getattr(base_env, "mjx_enabled", False):
                break
            base_env = getattr(base_env, "env", None)
        buckets.append({"alpha": float(alpha), "env": env, "base_env": base_env})

    agent_conf = PPOJax.init_agent_conf(buckets[0]["base_env"], config)
    base_apply = agent_conf.network.apply
    feats_jax = make_features_jax(consts)
    th = buckets[0]["base_env"].th

    nu = int(buckets[0]["base_env"]._mdp_info.action_space.shape[0])
    active_idx = active_actuators(buckets[0]["base_env"]._model)
    n_active = int(len(active_idx))
    print(f"[action] residual acts on {n_active}/{nu} actuators (both lower limbs)", flush=True)
    params = init_params(jax.random.key(args.seed), feature_dim=FEATURE_DIM, out_dim=n_active,
                         std_init=args.std_init)
    # The optax schedule counts *gradient* (minibatch) steps, not PPO updates:
    # one update does `epochs * ceil(n_transitions / minibatches)` opt.update calls.
    n_trans = per_bucket * n_buckets * args.rollout_len
    mb_size = max(1, n_trans // args.minibatches)
    grad_steps_per_update = args.epochs * int(np.ceil(n_trans / mb_size))
    total_grad_steps = int(args.updates * grad_steps_per_update)
    lr_sched = (optax.linear_schedule(args.lr, args.lr * 0.1, total_grad_steps) if args.anneal_lr
                else args.lr)
    print(f"[lr] {args.lr} -> {args.lr * 0.1:.2e} over {total_grad_steps} grad steps "
          f"({grad_steps_per_update}/update x {args.updates})", flush=True)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr_sched))
    opt_state = opt.init(params)
    norm = RunningNorm(FEATURE_DIM)
    norm_mean = jnp.asarray(norm.mean, jnp.float32)
    norm_var = jnp.asarray(norm.var, jnp.float32)

    active_j = jnp.asarray(active_idx)
    rollouts = []
    for b in buckets:
        rollouts.append(build_rollout(b["env"], feats_jax, base_apply, base_vars, th, b["alpha"],
                                      args.beta_res, args.base_noise_scale, args.gamma, args.lam,
                                      args.res_penalty, args.res_smooth, args.rollout_len,
                                      nu, active_j, args.std_min, args.std_max))

    @jax.jit
    def _step(params, opt_state, batch):
        return ppo_update(params, opt, opt_state, batch, clip_eps=args.clip_eps,
                          vf_coef=args.vf_coef, ent_coef=args.ent_coef, beta_res=args.beta_res,
                          std_lo=args.std_min, std_hi=args.std_max)

    key = jax.random.key(args.seed)
    states, obss = [], []
    for b in buckets:
        key, k = jax.random.split(key)
        keys = jax.random.split(k, per_bucket)
        o, s = b["env"].reset(keys)
        obss.append(o)
        states.append(s)

    rows = []
    t0 = time.time()
    for update in range(1, args.updates + 1):
        phis, raw_phis, deltas, mus, logps, advs, rets, vals = [], [], [], [], [], [], [], []
        rew_means, done_means, abs_means = [], [], []
        for i, b in enumerate(buckets):
            key, k = jax.random.split(key)
            (states[i], obss[i], _kf), aux = rollouts[i](
                params, norm_mean, norm_var, states[i], obss[i], k)
            T, E = aux["rew"].shape
            raw_phis.append(aux["phi_raw"].reshape(T * E, -1))
            phis.append(normalise(aux["phi_raw"], norm_mean, norm_var).reshape(T * E, -1))
            deltas.append(aux["delta"].reshape(T * E, -1))
            mus.append(aux["mu"].reshape(T * E, -1))
            logps.append(aux["logp"].reshape(T * E))
            advs.append(aux["adv"].reshape(T * E))
            rets.append(aux["ret"].reshape(T * E))
            vals.append(aux["value"].reshape(T * E))
            rew_means.append(float(jnp.mean(aux["rew"])))
            done_means.append(float(jnp.mean(aux["done"])))
            abs_means.append(float(jnp.mean(aux["absorbing"])))

        mu_all = np.asarray(jnp.concatenate(mus, 0))
        phi_all = np.asarray(jnp.concatenate(phis, 0))
        delta_all = np.asarray(jnp.concatenate(deltas, 0))
        norm.update(np.asarray(jnp.concatenate(raw_phis, 0)))
        norm_mean = jnp.asarray(norm.mean, jnp.float32)
        norm_var = jnp.asarray(norm.var, jnp.float32)

        batch = (jnp.asarray(phi_all), jnp.asarray(delta_all),
                 jnp.asarray(jnp.concatenate(logps, 0)), jnp.asarray(jnp.concatenate(advs, 0)),
                 jnp.asarray(jnp.concatenate(rets, 0)), jnp.asarray(jnp.concatenate(vals, 0)))
        n = phi_all.shape[0]
        mb = max(1, n // args.minibatches)
        metrics = {}
        stop = False
        for ep in range(args.epochs):
            perm = np.random.default_rng([args.seed, update, ep]).permutation(n)
            for i in range(0, n, mb):
                sel = jnp.asarray(perm[i:i + mb])
                params, opt_state, metrics = _step(params, opt_state, tuple(x[sel] for x in batch))
                if float(metrics["approx_kl"]) > args.kl_stop:
                    stop = True
                    break
            if stop:
                break

        row = {
            "update": update,
            "loss": round(float(metrics["loss"]), 4),
            "pg_loss": round(float(metrics["pg_loss"]), 4),
            "vf_loss": round(float(metrics["vf_loss"]), 4),
            "approx_kl": round(float(metrics["approx_kl"]), 5),
            "clip_frac": round(float(metrics["clip_frac"]), 4),
            "explained_var": round(float(metrics["explained_var"]), 4),
            "delta_rms": round(float(np.sqrt(np.mean(delta_all ** 2))), 5),
            "delta_clip_frac": round(float(np.mean(np.abs(delta_all) > args.beta_res)), 4),
            "mu_rms": round(float(np.sqrt(np.mean(mu_all ** 2))), 5),
            "std_mean": round(float(np.mean(np.asarray(residual_std(params, args.std_min, args.std_max)))), 5),
            "reward_mean": round(float(np.mean(rew_means)), 4),
            "termination_rate": round(float(np.mean(done_means)), 4),
            "terminated_rate": round(float(np.mean(abs_means)), 4),
            "wall_s": round(time.time() - t0, 1),
        }
        for i, b in enumerate(buckets):
            row[f"reward_a{b['alpha']:g}"] = round(rew_means[i], 4)
        rows.append(row)
        if update == 1 or update % 5 == 0:
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
        if args.save_every and update % args.save_every == 0:
            save_head(out_dir / f"residual_head_u{update}.npz", params, norm, args.beta_res,
                      active_idx)
            print(f"[ckpt] u{update} @ {time.time() - t0:.0f}s", flush=True)

    save_head(out_dir / "residual_head.npz", params, norm, args.beta_res, active_idx)
    with open(out_dir / "train_curve.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "train_args.json").write_text(json.dumps(
        {"args": vars(args), "wall_s": round(time.time() - t0, 1),
         "git_head": None, "feature_dim": FEATURE_DIM}, indent=2))
    print("wrote", out_dir / "residual_head.npz", f"({time.time() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
