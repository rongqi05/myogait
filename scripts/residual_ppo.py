#!/usr/bin/env python3
"""PPO objective for the residual head (shared by the CPU and MJX trainers).

Kept in its own module so both the trainer and the unit test import exactly the
same code.  The residual is sampled in the *unbounded* space (delta ~ N(mu, sd^2))
with mu = BETA_RES * tanh(mlp(phi)); the applied action is
clip(u_base + clip(delta, -BETA_RES, BETA_RES), -1, 1).  Log-probs are exact
Gaussian log-probs of delta, so ``ratio == 1`` on the first epoch by construction.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from residual_policy import (BETA_RES, STD_MAX, STD_MIN, apply_residual, critic_value,
                             gaussian_logp, residual_mean, residual_std)

VF_COEF = 0.5
ENT_COEF = 0.0
CLIP_EPS = 0.2


def ppo_loss(params, batch, clip_eps: float = CLIP_EPS, vf_coef: float = VF_COEF,
             ent_coef: float = ENT_COEF, beta_res: float = BETA_RES,
             std_lo: float = STD_MIN, std_hi: float = STD_MAX):
    phi, delta, logp_old, adv, ret, val_old = batch
    mu = residual_mean(params, phi, beta_res)
    std = residual_std(params, std_lo, std_hi)
    logp = gaussian_logp(delta, mu, std)
    log_ratio = jnp.clip(logp - logp_old, -20.0, 20.0)
    ratio = jnp.exp(log_ratio)
    adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
    surr1 = ratio * adv_n
    surr2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_n
    pg_loss = -jnp.minimum(surr1, surr2).mean()
    v = critic_value(params, phi)
    v_clipped = val_old + jnp.clip(v - val_old, -clip_eps, clip_eps)
    vf_loss = 0.5 * jnp.maximum((v - ret) ** 2, (v_clipped - ret) ** 2).mean()
    loss = pg_loss + vf_coef * vf_loss - ent_coef * jnp.mean(logp)
    approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
    clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32))
    var_ret = jnp.var(ret) + 1e-8
    explained_var = 1.0 - jnp.var(ret - v) / var_ret
    return loss, {"pg_loss": pg_loss, "vf_loss": vf_loss, "approx_kl": approx_kl,
                  "clip_frac": clip_frac, "explained_var": explained_var,
                  "ratio_mean": jnp.mean(ratio), "v_mean": jnp.mean(v)}


def ppo_update(params, opt, opt_state, batch, **kw):
    import optax

    (loss, metrics), grads = jax.value_and_grad(ppo_loss, has_aux=True)(params, batch, **kw)
    updates, opt_state = opt.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    metrics = dict(metrics)
    metrics["loss"] = loss
    return params, opt_state, metrics


def evaluate_actions(params, phi, beta_res: float = BETA_RES,
                     std_lo: float = STD_MIN, std_hi: float = STD_MAX):
    """mu / std of the residual for a batch of features (used by trainers/eval)."""
    return residual_mean(params, phi, beta_res), residual_std(params, std_lo, std_hi)


def action_from_base(u_base, params, phi, seed=None, beta_res: float = BETA_RES,
                     std_lo: float = STD_MIN, std_hi: float = STD_MAX):
    """Sample (if seed is not None) and apply the residual; returns (a, delta, mu, std)."""
    mu, std = evaluate_actions(params, phi, beta_res, std_lo, std_hi)
    if seed is None:
        delta = mu
    else:
        delta = mu + std * jax.random.normal(seed, shape=mu.shape, dtype=mu.dtype)
    return apply_residual(u_base, delta, beta_res), delta, mu, std
