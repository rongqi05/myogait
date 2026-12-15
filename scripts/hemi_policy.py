#!/usr/bin/env python3
"""Stage 1 policy: separate actor/critic, squashed Gaussian actions, PPO loss.

Action distribution
-------------------
The actor outputs a pre-activation mean ``mu`` and a learnable per-actuator
standard deviation ``sigma`` (clipped to ``[std_min, std_max]``).  A sample
``u ~ N(mu, sigma^2)`` is squashed to a muscle activation in (0, 1):

    a = 0.5 * (tanh(u) + 1.0)

The exact change-of-variables log-density is implemented without ever
evaluating ``1 - tanh(u)^2`` directly:

    log |da/du| = log(0.5 * sech^2 u)
                = log 2 - 2|u| - 2 log(1 + exp(-2|u|))

which stays finite for arbitrarily large ``|u|`` (no ``0/0`` or ``log(0)``
NaN at the saturation boundary).  The differential entropy of the separable
squashed dimension is computed by Gauss-Hermite quadrature:

    H(a) = H(u) - sum_d E_{u_d ~ N(mu_d, sigma_d^2)}[log |da/du_d|].

Actor and critic are independent MLPs (no shared trunk).  The PPO objective
adds the clipped value loss, a dead-zone soft-bound regulariser
``lambda_pre * mean(relu(|mu| - 2.5)^2)`` on the pre-activation mean (zero for
``|mu| <= 2.5``, so muscles are free to relax and only extreme saturation is
penalised), and an optional entropy bonus, plus a weight-decay mask so AdamW
only decays weight matrices.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax

# Gauss-Hermite nodes/weights for E_{x~N(0,1)}[f(x)] via 8-point quadrature.
_GH_N, _GH_W = np.polynomial.hermite.hermgauss(8)
_GH_NODES = jnp.asarray(_GH_N * np.sqrt(2.0), dtype=jnp.float32)
_GH_WEIGHTS = jnp.asarray(_GH_W / np.sqrt(np.pi), dtype=jnp.float32)

DEFAULT_ACTOR_HIDDEN = (512, 512)
DEFAULT_CRITIC_HIDDEN = (512, 512)
DEFAULT_LOG_STD_INIT = math.log(0.5)
DEFAULT_STD_MIN = 0.05
DEFAULT_STD_MAX = 2.0
DEFAULT_INIT_BIAS = -1.0
DEFAULT_LAMBDA_PRE = 0.01
PRE_ACT_BOUND_THRESHOLD = 2.5


def _glorot(shape, key):
    lim = jnp.sqrt(6.0 / (shape[0] + shape[1]))
    return jax.random.uniform(key, shape, minval=-lim, maxval=lim)


def init_params(key, obs_dim: int, act_dim: int,
                actor_hidden=DEFAULT_ACTOR_HIDDEN, critic_hidden=DEFAULT_CRITIC_HIDDEN,
                log_std_init: float = DEFAULT_LOG_STD_INIT,
                init_bias: float = DEFAULT_INIT_BIAS):
    """Separate actor/critic MLPs.

    The critic's last layer is zero (V == 0 at init).  The actor's last layer
    weight is small-initialised and its output bias defaults to ``init_bias =
    -1.0``, giving an initial excitation of ``a ~ 0.119`` (local sensitivity
    ``da/du ~ 0.21``): far from the co-contraction midpoint 0.5 while still
    sensitive to exploration noise (unlike -1.5, which is too desensitised at
    startup).
    """
    keys = jax.random.split(key, 10)
    actor = {}
    prev = obs_dim
    for i, h in enumerate(actor_hidden):
        actor[f"w{i+1}"] = _glorot((prev, h), keys[i])
        actor[f"b{i+1}"] = jnp.zeros((h,))
        prev = h
    actor[f"w{len(actor_hidden)+1}"] = 0.01 * jax.random.normal(
        keys[len(actor_hidden)], (prev, act_dim), dtype=jnp.float32)
    actor[f"b{len(actor_hidden)+1}"] = jnp.full((act_dim,), float(init_bias), dtype=jnp.float32)
    actor["log_std"] = jnp.full((act_dim,), float(log_std_init), dtype=jnp.float32)

    critic = {}
    prev = obs_dim
    base = 5
    for i, h in enumerate(critic_hidden):
        critic[f"w{i+1}"] = _glorot((prev, h), keys[base + i])
        critic[f"b{i+1}"] = jnp.zeros((h,))
        prev = h
    critic[f"w{len(critic_hidden)+1}"] = jnp.zeros((prev, 1), dtype=jnp.float32)
    critic[f"b{len(critic_hidden)+1}"] = jnp.zeros((1,), dtype=jnp.float32)
    return {"actor": actor, "critic": critic}


def _mlp(p, x, n_layers):
    """MLP with SiLU hidden activations and a linear output layer."""
    h = x
    for i in range(1, n_layers):
        h = jax.nn.silu(h @ p[f"w{i}"] + p[f"b{i}"])
    return h @ p[f"w{n_layers}"] + p[f"b{n_layers}"]


def _actor_layers(params):
    return sum(1 for k in params["actor"] if k.startswith("w"))


def _critic_layers(params):
    return sum(1 for k in params["critic"] if k.startswith("w"))


def actor_mean(params, obs_norm):
    p = params["actor"]
    return _mlp(p, obs_norm, _actor_layers(params))


def actor_std(params, std_min: float = DEFAULT_STD_MIN, std_max: float = DEFAULT_STD_MAX):
    return jnp.clip(jnp.exp(params["actor"]["log_std"]), std_min, std_max)


def critic_value(params, obs_norm):
    p = params["critic"]
    return _mlp(p, obs_norm, _critic_layers(params))[..., 0]


def squash_action(u):
    return 0.5 * (jnp.tanh(u) + 1.0)


def squash_log_det(u):
    """Stable per-dimension log |da/du| for a = 0.5*(tanh(u)+1)."""
    abs_u = jnp.abs(u)
    return math.log(2.0) - 2.0 * abs_u - 2.0 * jnp.log1p(jnp.exp(-2.0 * abs_u))


def gaussian_logp(x, mu, std):
    z = (x - mu) / std
    return -0.5 * jnp.sum(z * z, axis=-1) - jnp.sum(jnp.log(std), axis=-1)


def squashed_gaussian_logp(u, mu, std):
    """Exact log density of a = squash(u) (with u the pre-activation sample)."""
    return gaussian_logp(u, mu, std) - jnp.sum(squash_log_det(u), axis=-1)


def gaussian_entropy(std):
    return jnp.sum(jnp.log(std) + 0.5 * math.log(2.0 * math.pi * math.e), axis=-1)


def squashed_gaussian_entropy(mu, std):
    """Differential entropy of the separable squashed Gaussian (quadrature)."""
    mu_e = mu[..., None, :]
    std_e = std[..., None, :]
    u = mu_e + std_e * _GH_NODES[:, None]                       # (..., Q, D)
    logdet = squash_log_det(u)                                  # (..., Q, D)
    expected_logdet = jnp.sum(logdet * _GH_WEIGHTS[:, None], axis=-2)  # (..., D)
    # p_a(a) = p_u(u) / |da/du|  =>  H(a) = H(u) + E[log |da/du|]
    return gaussian_entropy(std) + jnp.sum(expected_logdet, axis=-1)


def pre_activation_energy(mu, std):
    """E[u^2] under u ~ N(mu, sigma^2), mean over dimensions and batch."""
    return jnp.mean(mu ** 2 + std ** 2)


def pre_activation_bound_loss(mu, threshold: float = PRE_ACT_BOUND_THRESHOLD):
    """Dead-zone soft boundary penalty on the pre-activation mean.

    ``mean(relu(|mu| - threshold)^2)`` is exactly zero for ``|mu| <= 2.5``
    (covering ``a in [0.007, 0.993]``) and grows quadratically beyond it,
    preventing extreme saturation without penalising relaxed muscles.
    """
    excess = jax.nn.relu(jnp.abs(mu) - float(threshold))
    return jnp.mean(excess ** 2)


def sample_action(params, obs_norm, key=None, beta: float = 1.0,
                  std_min: float = DEFAULT_STD_MIN, std_max: float = DEFAULT_STD_MAX):
    """Return (a, u, logp, mu, std).

    ``beta == 0`` is deterministic (u = mu); ``beta == 1`` samples from the
    policy distribution.  Intermediate beta scales the exploration noise.
    """
    mu = actor_mean(params, obs_norm)
    std = actor_std(params, std_min, std_max)
    if key is None or beta == 0.0:
        u = mu
    else:
        u = mu + (float(beta) * std) * jax.random.normal(key, mu.shape, dtype=mu.dtype)
    a = squash_action(u)
    logp = squashed_gaussian_logp(u, mu, std)
    return a, u, logp, mu, std


def weight_decay_mask(params):
    """True for weight matrices only (not biases / log_std)."""
    mask = {}
    for g, tree in params.items():
        mask[g] = {}
        for k, v in tree.items():
            mask[g][k] = bool(getattr(v, "ndim", 0) >= 2 and k.startswith("w"))
    return mask


def make_optimizer(lr, weight_decay: float = 1e-4, clip_norm: float = 0.5,
                   total_grad_steps: int | None = None, anneal_lr: bool = False):
    if anneal_lr and total_grad_steps:
        lr_sched = optax.linear_schedule(lr, lr * 0.1, max(1, int(total_grad_steps)))
    else:
        lr_sched = lr
    # The mask is filled in by make_optimizer_for_params once params exist.
    return lr_sched, clip_norm, float(weight_decay)


def build_optimizer(params, lr, weight_decay: float = 1e-4, clip_norm: float = 0.5,
                    total_grad_steps: int | None = None, anneal_lr: bool = False):
    lr_sched = (optax.linear_schedule(lr, lr * 0.1, max(1, int(total_grad_steps)))
                if (anneal_lr and total_grad_steps) else lr)
    mask = weight_decay_mask(params)
    return optax.chain(
        optax.clip_by_global_norm(clip_norm),
        optax.adamw(lr_sched, weight_decay=weight_decay, mask=mask),
    )


def ppo_loss(params, batch, clip_eps: float = 0.2, vf_coef: float = 0.5,
             ent_coef: float = 0.0, lambda_pre: float = DEFAULT_LAMBDA_PRE,
             std_min: float = DEFAULT_STD_MIN, std_max: float = DEFAULT_STD_MAX,
             bound_threshold: float = PRE_ACT_BOUND_THRESHOLD):
    obs, u, logp_old, adv, ret, val_old = batch
    mu = actor_mean(params, obs)
    std = actor_std(params, std_min, std_max)
    logp = squashed_gaussian_logp(u, mu, std)
    log_ratio = jnp.clip(logp - logp_old, -20.0, 20.0)
    ratio = jnp.exp(log_ratio)
    adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
    surr1 = ratio * adv_n
    surr2 = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_n
    pg_loss = -jnp.minimum(surr1, surr2).mean()

    v = critic_value(params, obs)
    v_clipped = val_old + jnp.clip(v - val_old, -clip_eps, clip_eps)
    vf_loss = 0.5 * jnp.maximum((v - ret) ** 2, (v_clipped - ret) ** 2).mean()

    bound_loss = pre_activation_bound_loss(mu, bound_threshold)
    if ent_coef != 0.0:
        entropy = jnp.mean(squashed_gaussian_entropy(mu, std))
    else:
        entropy = jnp.array(0.0, dtype=mu.dtype)
    loss = pg_loss + vf_coef * vf_loss + lambda_pre * bound_loss - ent_coef * entropy

    approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
    clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32))
    var_ret = jnp.var(ret) + 1e-8
    explained_var = 1.0 - jnp.var(ret - v) / var_ret
    mu_rms = jnp.sqrt(jnp.mean(mu ** 2) + 1e-12)
    metrics = {
        "pg_loss": pg_loss, "vf_loss": vf_loss, "entropy_mean": entropy,
        "pre_act_reg": lambda_pre * bound_loss, "bound_loss": bound_loss,
        "approx_kl": approx_kl, "clip_frac": clip_frac, "explained_var": explained_var,
        "ratio_mean": jnp.mean(ratio), "mu_rms": mu_rms,
        "std_mean": jnp.mean(std), "v_mean": jnp.mean(v),
    }
    return loss, metrics


def ppo_update(params, opt, opt_state, batch, **kw):
    (loss, metrics), grads = jax.value_and_grad(ppo_loss, has_aux=True)(params, batch, **kw)
    updates, opt_state = opt.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    metrics = dict(metrics)
    metrics["loss"] = loss
    return params, opt_state, metrics


# ---------------------------------------------------------------------------
# checkpoint I/O
# ---------------------------------------------------------------------------
def save_checkpoint(path, params, norm_state: dict, metadata: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for group, tree in params.items():
        for k, v in tree.items():
            arrays[f"param__{group}__{k}"] = np.asarray(v)
    for k, v in (norm_state or {}).items():
        arrays[k] = np.asarray(v)
    arrays["metadata"] = np.array(json.dumps(metadata or {}))
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return path


def load_checkpoint(path):
    path = Path(path)
    d = np.load(path, allow_pickle=False)
    params = {"actor": {}, "critic": {}}
    norm = {}
    meta = {}
    for k in d.files:
        if k.startswith("param__"):
            parts = k.split("__", 2)
            if len(parts) == 3 and parts[1] in params:
                params[parts[1]][parts[2]] = jnp.asarray(d[k])
        elif k == "metadata":
            try:
                meta = json.loads(str(d[k]))
            except Exception:
                meta = {}
        elif k.startswith("norm_"):
            norm[k] = np.asarray(d[k])
    return params, norm, meta
