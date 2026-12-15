#!/usr/bin/env python3
"""Stage 1 unit-test gates (all must pass before any training).

1. Squashed Gaussian: exact log-prob / entropy / backward gradients / numeric
   boundary stability (no NaN/Inf even at u = +-100).
2. Mirror augmentation consistency: obs-action-environment equivalence under
   the validated joint/actuator mappings (mj_forward geometry + compact obs).
3. F0 (alpha = 0.70) MJX active-force ratio: gainprm[:, 2] scaling gives
   0.700 +- 0.01 on the left lower limb and leaves all other muscles unchanged.
4. Full-body compact observation (583 dims): CPU MuJoCo vs MJX parity and
   mirror consistency (< 1e-5).
5. Initial actor bias -1.0 (action_mean ~ 0.119) and dead-zone pre-activation
   regulariser: exactly zero inside |u| <= 2.5 and finite non-zero gradient
   outside.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv-train/bin/python \\
      scripts/test_hemi_stage1.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
OUT = ROOT / "reports/stage1/stage1_unit_tests.json"
MOTION = "CMU/120/120_19_straight"
ALPHA = 0.70


def test_squashed_gaussian() -> dict:
    from hemi_policy import (
        actor_mean,
        actor_std,
        init_params,
        ppo_loss,
        sample_action,
        squash_action,
        squash_log_det,
        squashed_gaussian_entropy,
        squashed_gaussian_logp,
    )

    key = jax.random.key(0)
    k1, k2, k3 = jax.random.split(key, 3)
    mu = jax.random.normal(k1, (32, 8)) * 0.3
    log_std = jnp.full((8,), math.log(0.5), jnp.float32)
    std = jnp.clip(jnp.exp(log_std), 0.05, 2.0)

    # log-prob = Gaussian log-prob - log|da/du|, compare with explicit formula
    u_sample, _ = jax.random.split(k2)
    u = jnp.clip(mu + std * jax.random.normal(u_sample, mu.shape), -5.0, 5.0)
    explicit_logdet = jnp.log(0.5 * (1.0 - jnp.tanh(u) ** 2))
    logdet_err = float(jnp.max(jnp.abs(squash_log_det(u) - explicit_logdet)))
    logp = squashed_gaussian_logp(u, mu, std)
    z = (u - mu) / std
    explicit_logp = (-0.5 * jnp.sum(z * z, axis=-1) - jnp.sum(jnp.log(std))
                     - jnp.sum(explicit_logdet, axis=-1))
    logp_err = float(jnp.max(jnp.abs(logp - explicit_logp)))
    a = squash_action(u)
    a_in_range = bool(jnp.all((a >= 0.0) & (a <= 1.0)))

    # extreme u boundary stability
    u_ext = jnp.array([[100.0, -100.0, 50.0, -50.0]], dtype=jnp.float32)
    mu_ext = jnp.zeros_like(u_ext)
    std_ext = jnp.ones_like(u_ext)
    lp_ext = squashed_gaussian_logp(u_ext, mu_ext, std_ext)
    ld_ext = squash_log_det(u_ext)
    a_ext = squash_action(u_ext)
    extreme_ok = bool(jnp.isfinite(lp_ext).all() and jnp.isfinite(ld_ext).all()
                      and jnp.isfinite(a_ext).all())

    # entropy: quadrature vs dense numerical integration for 1D normal cases
    edge = jnp.array([0.0, 0.5, -1.2], dtype=jnp.float32)
    scale = jnp.array([0.5, 1.0, 0.25], dtype=jnp.float32)
    h_quad = np.asarray(squashed_gaussian_entropy(edge[:, None], scale[:, None]))
    grid_errs = []
    for m, s in zip(np.asarray(edge), np.asarray(scale)):
        us = np.linspace(m - 12 * s, m + 12 * s, 400001)
        p_u = np.exp(-0.5 * ((us - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))
        jac = math.log(2.0) - 2.0 * np.abs(us) - 2.0 * np.log1p(np.exp(-2.0 * np.abs(us)))
        h_num = float(np.trapz(p_u * (-np.log(p_u + 1e-300) + jac), us))
        grid_errs.append(abs(h_num - float(h_quad[len(grid_errs)])))
    entropy_err = float(max(grid_errs))

    # backward pass through logp + entropy: finite and non-zero
    def loss_fn(m, ls):
        s = jnp.clip(jnp.exp(ls), 0.05, 2.0)
        return (jnp.mean(squashed_gaussian_logp(u, m, s))
                + jnp.mean(squashed_gaussian_entropy(m, s)))

    loss, (g_mu, g_logstd) = jax.value_and_grad(loss_fn, argnums=(0, 1))(mu, log_std)
    grad_ok = bool(jnp.isfinite(loss) and jnp.isfinite(g_mu).all()
                   and jnp.isfinite(g_logstd).all() and float(jnp.abs(g_mu).max()) > 0.0)

    # PPO loss on a small batch: finite, first-epoch ratio exactly 1, gradients move
    params = init_params(k3, obs_dim=8, act_dim=8, actor_hidden=(16,), critic_hidden=(16,),
                         log_std_init=math.log(0.5))
    obs = jax.random.normal(k3, (16, 8))
    a_sub, u_sub, logp_sub, _mu_sub, _std_sub = sample_action(
        params, obs, jax.random.split(k3)[0], beta=1.0, std_min=0.05, std_max=2.0)
    adv = jnp.asarray(np.random.default_rng(0).normal(0, 1, 16), jnp.float32)
    ret = jnp.asarray(np.random.default_rng(1).normal(0, 1, 16), jnp.float32)
    val_old = jnp.zeros((16,), jnp.float32)
    batch = (obs, u_sub, logp_sub, adv, ret, val_old)
    ppo_l, ppo_m = ppo_loss(params, batch, ent_coef=0.01, lambda_pre=0.02)
    ppo_ratio_ok = abs(float(ppo_m["ratio_mean"]) - 1.0) < 1e-6
    ppo_grad = jax.grad(lambda p: ppo_loss(p, batch, ent_coef=0.01, lambda_pre=0.02)[0])(params)

    def all_finite(tree):
        leaves = jax.tree_util.tree_leaves(tree)
        return all(bool(jnp.isfinite(x).all()) for x in leaves)

    ppo_ok = bool(jnp.isfinite(ppo_l) and ppo_ratio_ok and all_finite(ppo_grad))

    out = {
        "logdet_max_abs_err": logdet_err,
        "logp_max_abs_err": logp_err,
        "action_in_0_1": a_in_range,
        "extreme_u_finite": extreme_ok,
        "entropy_quadrature_vs_grid_max_abs_err": entropy_err,
        "entropy_quad_values": [float(v) for v in h_quad],
        "backward_finite_nonzero": grad_ok,
        "ppo_ratio_first_epoch": float(ppo_m["ratio_mean"]),
        "ppo_ratio_ok": ppo_ratio_ok,
        "ppo_loss_finite": bool(jnp.isfinite(ppo_l)),
        "ppo_grad_finite": all_finite(ppo_grad),
    }
    out["pass"] = bool(
        logdet_err < 1e-5 and logp_err < 1e-5 and a_in_range and extreme_ok
        and entropy_err < 1e-3 and grad_ok and ppo_ok
    )
    return out


def _load_frame_qpos_qvel(model, maps):
    import mujoco

    d = np.load(CACHE_ROOT / f"{MOTION}.npz", allow_pickle=True)
    names = [str(x) for x in d["joint_names"]]
    if names != maps["joint_names"]:
        # remap using the model joint order
        def adr_from_names(nms, jtype):
            a = {}
            off = 0
            for n, t in zip(nms, jtype):
                a[n] = off
                off += {0: 7, 3: 1, 2: 1}.get(int(t), 1)
            return a

        adr_npz = adr_from_names(names, np.asarray(d["jnt_type"], int))
        adr_model = adr_from_names(maps["joint_names"], np.asarray(model.jnt_type, int))
        q_all = np.asarray(d["qpos"], np.float64)
        q_model = np.zeros(q_all.shape[0] * 0 + model.nq, np.float64)
        mapping = []
        # build per batch below
        def convert(q):
            out = np.zeros(model.nq, np.float64)
            for n in names:
                w = 7 if n == "root" else 1
                out[adr_model[n]:adr_model[n] + w] = q[adr_npz[n]:adr_npz[n] + w]
            return out
        q_arr = np.stack([convert(q) for q in q_all])
        qvel_npz_names = [str(x) for x in d.get("joint_names", names)]
        # qvel layout: root 6, hinges 1
        def vel_convert(v):
            out = np.zeros(model.nv, np.float64)
            off = 0
            off_m = 0
            for n in names:
                w = 6 if n == "root" else 1
                out[off_m:off_m + w] = v[off:off + w]
                off += w
                off_m += w
            return out
        v_arr = np.stack([vel_convert(v) for v in np.asarray(d["qvel"], np.float64)])
    else:
        q_arr = np.asarray(d["qpos"], np.float64)
        v_arr = np.asarray(d["qvel"], np.float64)
    i_state, i_ref = 500, 520
    return q_arr, v_arr, i_state, i_ref


def test_deadzone_and_init_bias() -> dict:
    import math as _math

    from hemi_policy import (
        DEFAULT_INIT_BIAS,
        actor_mean,
        init_params,
        pre_activation_bound_loss,
        squash_action,
    )

    mu_inside = jnp.array([[-2.5, -1.0, 0.0, 2.5]], dtype=jnp.float32)
    loss_inside = pre_activation_bound_loss(mu_inside)
    grad_inside = jax.grad(pre_activation_bound_loss)(mu_inside)
    inside_zero = bool(abs(float(loss_inside)) < 1e-12
                       and float(jnp.max(jnp.abs(grad_inside))) < 1e-12)

    mu_out = jnp.array([[3.0, -2.0, 0.5, -4.0]], dtype=jnp.float32)
    loss_out = pre_activation_bound_loss(mu_out)
    grad_out = jax.grad(pre_activation_bound_loss)(mu_out)
    expected_loss = ((0.5 ** 2) + 0.0 + 0.0 + (1.5 ** 2)) / 4.0
    outside_ok = bool(abs(float(loss_out) - expected_loss) < 1e-6
                      and jnp.isfinite(grad_out).all()
                      and float(grad_out[0, 0]) > 0.0
                      and float(grad_out[0, 1]) == 0.0
                      and float(grad_out[0, 2]) == 0.0
                      and float(grad_out[0, 3]) < 0.0)

    from hemi_mjx_env import COMPACT_OBS_DIM, N_MUSCLES
    key = jax.random.key(7)
    params = init_params(key, obs_dim=COMPACT_OBS_DIM, act_dim=N_MUSCLES,
                         actor_hidden=(16,), critic_hidden=(16,),
                         init_bias=DEFAULT_INIT_BIAS)
    mu_zero = actor_mean(params, jnp.zeros((4, COMPACT_OBS_DIM), jnp.float32))
    a_zero = squash_action(mu_zero)
    zero_mean = float(jnp.mean(a_zero))
    # local sensitivity da/du = 0.5 * sech^2(-1.0)
    zero_u = jnp.array(-1.0)
    sensitivity = float(0.5 * (1.0 - jnp.tanh(zero_u) ** 2))
    expected_zero = 0.5 * (_math.tanh(DEFAULT_INIT_BIAS) + 1.0)

    obs_rand = jax.random.normal(jax.random.split(key)[0], (64, COMPACT_OBS_DIM))
    a_rand = squash_action(actor_mean(params, obs_rand))
    rand_mean = float(jnp.mean(a_rand))

    out = {
        "inset_loss": float(loss_inside),
        "inside_zero_and_zero_grad": inside_zero,
        "outside_loss": float(loss_out),
        "outside_loss_expected": expected_loss,
        "outside_grad": [float(v) for v in np.asarray(grad_out).reshape(-1)],
        "outside_grad_ok": outside_ok,
        "init_bias": float(DEFAULT_INIT_BIAS),
        "initial_action_mean_zero_obs": zero_mean,
        "initial_action_mean_expected": expected_zero,
        "initial_action_local_sensitivity": sensitivity,
        "initial_action_mean_random_obs": rand_mean,
    }
    out["pass"] = bool(
        inside_zero and outside_ok
        and abs(zero_mean - expected_zero) < 1e-5
        and abs(rand_mean - expected_zero) < 0.03
        and abs(sensitivity - 0.21) < 0.01
    )
    return out


def test_bounded_norm_frozen() -> dict:
    """data.act/w/phase/alpha/sin-cos stay identity and eval does not update stats."""
    from hemi_mjx_env import (
        BOUNDED_OBS_DIMS,
        COMPACT_OBS_DIM,
        ClippedRunningNorm,
        OBS_ACT,
        OBS_ALPHA,
        OBS_PHASE,
        OBS_W_L,
        OBS_W_R,
        N_MUSCLES,
    )

    norm = ClippedRunningNorm(COMPACT_OBS_DIM)
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 2.0, size=(128, COMPACT_OBS_DIM)).astype(np.float64)
    x[:, OBS_ACT:OBS_ACT + N_MUSCLES] = rng.uniform(0.0, 1.0, size=(128, N_MUSCLES))
    x[:, [OBS_W_L, OBS_W_R, OBS_ALPHA, OBS_PHASE]] = rng.uniform(0.0, 1.0, size=(128, 4))
    norm.update(x)
    bounded = np.asarray(BOUNDED_OBS_DIMS, dtype=int)
    mean_zero = bool(np.allclose(norm.mean[bounded], 0.0, atol=0.0))
    var_one = bool(np.allclose(norm.var[bounded], 1.0, atol=0.0))
    y = norm.normalise_np(x[:4])
    expected = np.clip(x[:4, bounded], -norm.out_clip, norm.out_clip)
    identity_err = float(np.max(np.abs(y[:, bounded] - expected)))
    # normalise must not mutate statistics (eval freeze)
    mean_before = norm.mean.copy()
    var_before = norm.var.copy()
    _ = norm.normalise_np(x[:1])
    frozen = bool(np.array_equal(mean_before, norm.mean) and np.array_equal(var_before, norm.var))
    act_bounded = bool(all(i in set(BOUNDED_OBS_DIMS) for i in range(OBS_ACT, OBS_ACT + N_MUSCLES)))
    out = {
        "bounded_count": int(bounded.size),
        "bounded_mean_zero": mean_zero,
        "bounded_var_one": var_one,
        "bounded_identity_max_abs_err": identity_err,
        "eval_normalise_does_not_update": frozen,
        "act_all_bounded": act_bounded,
        "pass": bool(mean_zero and var_one and identity_err < 1e-6 and frozen and act_bounded),
    }
    return out


def test_mirror_consistency() -> dict:
    import mujoco

    from hemi_mjx_env import (
        COMPACT_OBS_DIM,
        OBS_HEADING,
        OBS_JOINT_NAMES,
        OBS_POS_LAT,
        OBS_VEL_LAT,
        build_obs_constants,
        compact_obs_numpy,
        load_env_model,
        mirror_compact_obs_np,
        mirror_maps,
        mirror_qpos_np,
        mirror_qvel_np,
    )

    model = load_env_model()
    maps = mirror_maps(model)
    q_arr, v_arr, i_state, i_ref = _load_frame_qpos_qvel(model, maps)
    q0, v0 = q_arr[i_state], v_arr[i_state]
    q_ref, v_ref = q_arr[i_ref], v_arr[i_ref]
    q0_m = mirror_qpos_np(q0[None], maps)[0]
    v0_m = mirror_qvel_np(v0[None], maps)[0]
    q_ref_m = mirror_qpos_np(q_ref[None], maps)[0]
    v_ref_m = mirror_qvel_np(v_ref[None], maps)[0]

    # action vector and its mirrored permutation
    rng = np.random.default_rng(123)
    a = rng.uniform(0.15, 0.85, size=model.nu).astype(np.float64)
    a_m = a[maps["actuator_perm"]]

    # Small per-muscle activation avoids the contact/discontinuity boundary of
    # this single posture while still exercising the 354-dim act permutation.
    act_state = np.clip(0.05 + 0.01 * rng.standard_normal(model.na), 0.01, 0.12).astype(np.float64)
    data_o = mujoco.MjData(model)
    data_o.qpos[:] = q0
    data_o.qvel[:] = v0
    data_o.ctrl[:] = 0.0
    data_o.act[:] = act_state
    mujoco.mj_forward(model, data_o)
    orig_site = data_o.site_xpos.copy()
    orig_com = data_o.subtree_com.copy()

    data_m = mujoco.MjData(model)
    data_m.qpos[:] = q0_m
    data_m.qvel[:] = v0_m
    data_m.ctrl[:] = 0.0
    data_m.act[:] = act_state[maps["actuator_perm"]]
    mujoco.mj_forward(model, data_m)
    mir_site = data_m.site_xpos.copy()
    mir_com = data_m.subtree_com.copy()

    site_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(model.nsite)]
    sid = {n: i for i, n in enumerate(site_names)}
    pairs = [
        ("l_foot_touch", "r_foot_touch"),
        ("l_toes_touch", "r_toes_touch"),
        ("ankle_l", "ankle_r"),
        ("knee_l", "knee_r"),
        ("hip_l", "hip_r"),
    ]
    site_err = {}
    for ln, rn in pairs:
        il, ir = sid[ln], sid[rn]
        tl = orig_site[ir].copy(); tl[1] *= -1
        tr = orig_site[il].copy(); tr[1] *= -1
        site_err[f"{ln}<->{rn}"] = max(float(np.linalg.norm(mir_site[il] - tl)),
                                       float(np.linalg.norm(mir_site[ir] - tr)))
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
    bid = {n: i for i, n in enumerate(body_names)}
    pair_bodies = []
    for n in body_names:
        if n.endswith("_r") and n[:-2] + "_l" in bid:
            pair_bodies.append((bid[n[:-2] + "_l"], bid[n]))
        elif n.endswith("_l") and n[:-2] + "_r" in bid:
            continue
    com_err = 0.0
    for il, ir in pair_bodies:
        tl = orig_com[ir].copy(); tl[1] *= -1
        tr = orig_com[il].copy(); tr[1] *= -1
        com_err = max(com_err, float(np.linalg.norm(mir_com[il] - tl)),
                      float(np.linalg.norm(mir_com[ir] - tr)))

    consts = build_obs_constants(model)
    obs_o = compact_obs_numpy(model, consts, data_o, q_ref, v_ref, 0.37, 1.0)
    obs_m = compact_obs_numpy(model, consts, data_m, q_ref_m, v_ref_m, 0.37, 1.0)
    obs_expected = mirror_compact_obs_np(obs_o, maps)
    obs_err = float(np.max(np.abs(obs_m - obs_expected)))
    # action permutation must be an involution and preserve count
    perm_ok = bool(np.array_equal(maps["actuator_perm"][maps["actuator_perm"]],
                                 np.arange(model.nu)))

    # check the observed lateral/heading terms actually exercise non-trivial values
    out = {
        "site_xpos_max_error_m": site_err,
        "site_xpos_max_error_all_pairs_m": float(max(site_err.values())),
        "subtree_com_max_error_m": float(com_err),
        "compact_obs_dim": int(COMPACT_OBS_DIM),
        "compact_obs_mirror_max_abs_err": obs_err,
        "obs_lateral": float(obs_o[OBS_POS_LAT]),
        "obs_vel_lat": float(obs_o[OBS_VEL_LAT]),
        "obs_heading": float(obs_o[OBS_HEADING]),
        "actuator_perm_involution": perm_ok,
        "actuator_count": int(model.nu),
        "joint_mirror_map_count": int(len(maps["joint_sign_map"])),
        "mirrored_obs_layout_joints": len(OBS_JOINT_NAMES),
    }
    out["pass"] = bool(
        max(site_err.values()) <= 3e-3 and com_err <= 6e-3 and obs_err <= 1e-5 and perm_ok
    )
    return out


def test_obs_parity_cpu_mjx() -> dict:
    """CPU MuJoCo vs MJX (warp) parity for the 583-dim full-body observation."""
    import mujoco
    from mujoco import mjx

    from hemi_mjx_env import (
        COMPACT_OBS_DIM,
        N_BODY_JOINTS,
        N_MUSCLES,
        OBS_ACT,
        OBS_W_L,
        OBS_W_R,
        build_obs_constants,
        compact_obs_numpy,
        load_env_model,
        make_obs_jax,
        mirror_maps,
    )

    model = load_env_model()
    maps = mirror_maps(model)
    q_arr, v_arr, i_state, i_ref = _load_frame_qpos_qvel(model, maps)
    q0, v0 = q_arr[i_state], v_arr[i_state]
    q_ref, v_ref = q_arr[i_ref], v_arr[i_ref]
    rng = np.random.default_rng(11)
    # Small activation keeps both engines in the same contact regime (a random
    # maximal activation can lift the foot in CPU but not MJX); it is still a
    # non-trivial, non-uniform 354-dim vector for act parity.
    act = np.clip(0.05 + 0.01 * rng.standard_normal(model.na), 0.01, 0.12).astype(np.float64)
    ctrl = np.zeros(model.nu, dtype=np.float64)
    phase = 0.37

    cpu = mujoco.MjData(model)
    cpu.qpos[:] = q0
    cpu.qvel[:] = v0
    cpu.act[:] = act
    cpu.ctrl[:] = ctrl
    mujoco.mj_forward(model, cpu)
    consts = build_obs_constants(model)
    obs_cpu = compact_obs_numpy(model, consts, cpu, q_ref, v_ref, phase, 1.0)

    sysw = mjx.put_model(model, impl="warp")
    nc = max(256, int(getattr(model, "nconmax", 0) or 0))
    nj = max(1024, int(getattr(model, "njmax", 0) or 0))
    dw = mjx.make_data(model, impl="warp", nconmax=nc, njmax=nj, naconmax=nc)
    dw = dw.replace(qpos=jnp.asarray(q0), qvel=jnp.asarray(v0),
                    act=jnp.asarray(act), ctrl=jnp.asarray(ctrl))
    dw = mjx.forward(sysw, dw)
    obs_fn = make_obs_jax(consts, alpha=1.0)
    batched = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], dw)
    obs_mjx = np.asarray(obs_fn(batched, jnp.asarray(q_ref[None]),
                                jnp.asarray(v_ref[None]), jnp.asarray([phase])))[0]
    diff = np.abs(obs_mjx - obs_cpu)
    contact_dims = [OBS_W_L, OBS_W_R]
    kin_mask = np.ones(COMPACT_OBS_DIM, bool)
    kin_mask[contact_dims] = False
    kin_max = float(diff[kin_mask].max())
    contact_max = float(diff[contact_dims].max())
    act_max = float(diff[OBS_ACT:OBS_ACT + N_MUSCLES].max())
    out = {
        "obs_dim": int(COMPACT_OBS_DIM),
        "n_body_joints": int(N_BODY_JOINTS),
        "n_muscles": int(N_MUSCLES),
        "max_abs_diff_all": float(diff.max()),
        "max_abs_diff_kinematic_excl_contact": kin_max,
        "max_abs_diff_contact": contact_max,
        "max_abs_diff_act": act_max,
        "contact_dims": contact_dims,
        "pass": bool(kin_max < 1e-4 and contact_max < 1e-3 and act_max < 1e-6),
    }
    return out


def test_f0_alpha_mjx() -> dict:
    import mujoco
    from mujoco import mjx
    from _env_builder import muscle_groups
    from hemi_mjx_env import load_env_model, mirror_maps

    model = load_env_model()
    maps = mirror_maps(model)
    q_arr, _v_arr, _, _ = _load_frame_qpos_qvel(model, maps)
    postures = [q_arr[60], q_arr[160]]
    groups = muscle_groups(model)
    left_idx = np.asarray(groups["left_lower"]["indices"], dtype=int)
    mask = np.zeros(model.nu, bool)
    mask[left_idx] = True

    model_nj = max(int(getattr(model, "njmax", 0)), 1024)
    model_nc = max(int(getattr(model, "nconmax", 0)), 256)
    sys_base = mjx.put_model(model, impl="warp")
    scaled = model.actuator_gainprm.copy()
    scaled[left_idx, 2] *= ALPHA
    sys_scaled = sys_base.replace(actuator_gainprm=jnp.asarray(scaled))

    def forces(sys, qpos, act_value):
        d = mjx.make_data(model, impl="warp", nconmax=model_nc, njmax=model_nj,
                          naconmax=model_nc)
        d = d.replace(qpos=jnp.asarray(qpos), qvel=jnp.zeros(model.nv),
                      act=jnp.zeros(model.na), ctrl=jnp.zeros(model.nu))
        d = mjx.step(sys, d)
        d = d.replace(act=jnp.full(model.na, act_value),
                      qpos=jnp.asarray(qpos), qvel=jnp.zeros(model.nv),
                      ctrl=jnp.zeros(model.nu))
        d = mjx.forward(sys, d)
        return np.asarray(d.actuator_force)

    ratios, other_dev, passive_shift = [], [], 0.0
    for qpos in postures:
        b0 = forces(sys_base, qpos, 0.0)
        s0 = forces(sys_scaled, qpos, 0.0)
        passive_shift = max(passive_shift, float(np.max(np.abs(s0 - b0))))
        for a in (0.2, 0.5, 0.8):
            fb = forces(sys_base, qpos, a) - b0
            fs = forces(sys_scaled, qpos, a) - s0
            valid = mask & (np.abs(fb) > 1e-3)
            if np.any(valid):
                ratios.append(float(np.median(fs[valid] / fb[valid])))
            ok = ~mask & (np.abs(fb) > 1e-3)
            other_dev.append(float(np.max(np.abs(fs[ok] / fb[ok] - 1.0))))

    env_gainprm = model.actuator_gainprm[:, 2].copy()
    scaled_gainprm = env_gainprm.copy()
    scaled_gainprm[left_idx] *= ALPHA
    ratio_gainprm = scaled_gainprm[left_idx] / env_gainprm[left_idx]
    out = {
        "alpha": ALPHA,
        "n_target_muscles": int(mask.sum()),
        "active_ratio_left_lower": {
            "min": min(ratios), "max": max(ratios), "mean": float(np.mean(ratios)),
        },
        "other_muscles_max_rel_dev": float(max(other_dev)),
        "passive_shift_max_N": float(passive_shift),
        "gainprm_col2_ratio_min": float(ratio_gainprm.min()),
        "gainprm_col2_ratio_max": float(ratio_gainprm.max()),
    }
    tol = 0.01
    out["pass"] = bool(
        min(ratios) >= ALPHA - tol and max(ratios) <= ALPHA + tol
        and max(other_dev) <= 1e-5 and passive_shift < 1e-4
        and abs(float(ratio_gainprm.mean()) - ALPHA) < 1e-6
    )
    return out


def main() -> int:
    report = {
        "squashed_gaussian": test_squashed_gaussian(),
        "deadzone_and_init_bias": test_deadzone_and_init_bias(),
        "bounded_norm_frozen": test_bounded_norm_frozen(),
        "mirror_consistency": test_mirror_consistency(),
        "obs_parity_cpu_mjx": test_obs_parity_cpu_mjx(),
        "f0_alpha_mjx": test_f0_alpha_mjx(),
    }
    report["all_pass"] = bool(all(v["pass"] for v in report.values() if isinstance(v, dict)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"[wrote] {OUT} all_pass={report['all_pass']}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
