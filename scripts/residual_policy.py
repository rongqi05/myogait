#!/usr/bin/env python3
"""Action-level residual policy on top of a frozen base walking policy (Phase C2).

The frozen base (``checkpoint_12500`` or a Phase B/C checkpoint) produces
``u_base = pi(s)``.  A small MLP adds a bounded correction

    u = clip(u_base + beta_res * tanh(Delta_u(phi)), -1, 1)

with ``phi`` a compact, interpretable feature vector (not the 2418-dim policy
observation):

    0-5    knee / hip / ankle angle, left then right (rad)
    6-11   the same joints' velocities (rad/s)
    12     d_y   stance-foot lateral offset of the whole-body COM (m, heading frame)
    13     v_y   its time derivative (m/s)
    14-15  w_L, w_R  left / right foot vertical load share (sums to 1)
    16-17  knee target error, right then left (rad, sim minus reference)
    18     alpha  leg-strength multiplier currently applied (F0 factor)

The last layer is zero-initialised, so with ``beta_res`` > 0 the initial action
is exactly ``u_base``: ``scripts/check_residual_identity.py`` proves that a
120-step rollout with the residual is bit-identical to the base policy.

Why this exists: whole-network finetuning forgets (Phase B: TVC03 5/8 -> 0/8)
and Muon dilutes a newly added input channel (Phase 2C: 0.45 % sensitivity).
A separate residual head with its own Adam optimiser has neither problem.
"""
from __future__ import annotations

import numpy as np

FEATURE_DIM = 19
HIDDEN = (256, 128)
BETA_RES = 0.10


def init_params(key, hidden=HIDDEN, out_dim=354, feature_dim=FEATURE_DIM):
    """LeCun-style init, with a zero last layer so the residual starts at 0."""
    import jax.random as jr
    import jax.numpy as jnp

    k1, k2, k3, k4 = jr.split(key, 4)
    def glorot(shape, k):
        lim = jnp.sqrt(6.0 / (shape[0] + shape[1]))
        return jr.uniform(k, shape, minval=-lim, maxval=lim)
    params = {
        "w1": glorot((feature_dim, hidden[0]), k1), "b1": jnp.zeros(hidden[0]),
        "w2": glorot((hidden[0], hidden[1]), k2), "b2": jnp.zeros(hidden[1]),
        "w3": jnp.zeros((hidden[1], out_dim)), "b3": jnp.zeros(out_dim),  # zero-init head
        "log_std": jnp.full((out_dim,), jnp.log(0.35)),
    }
    return params


def residual(params, phi):
    import jax
    import jax.numpy as jnp
    x = jax.nn.relu(phi @ params["w1"] + params["b1"])
    x = jax.nn.relu(x @ params["w2"] + params["b2"])
    return jnp.tanh(x @ params["w3"] + params["b3"])


def combine(u_base, params, phi, beta_res: float = BETA_RES):
    """Add the bounded residual to the base action.

    No clip here: the MuJoCo actuator already has ``ctrlrange = [-1, 1]`` and the
    env clips, so clipping inside the wrapper would change the action even when
    the residual is exactly zero (the sampled base action does exceed 1
    sometimes) and would break the bit-identical Gate.
    """
    return u_base + beta_res * residual(params, phi)


# ---------------------------------------------------------------------------
# feature extraction (numpy, from live MjData)
# ---------------------------------------------------------------------------
JOINT_NAMES = ("knee_angle_l", "knee_angle_r", "hip_flexion_l", "hip_flexion_r",
               "ankle_angle_l", "ankle_angle_r")


def feature_indices(model):
    import mujoco
    qadr, vadr = [], []
    for n in JOINT_NAMES:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        qadr.append(int(model.jnt_qposadr[j]))
        vadr.append(int(model.jnt_dofadr[j]))
    rk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_r")
    lk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_l")
    return {
        "qadr": np.asarray(qadr), "vadr": np.asarray(vadr),
        "root_q": np.arange(0, 7), "root_v": np.arange(0, 6),
        "knee_r": int(model.jnt_qposadr[rk]), "knee_l": int(model.jnt_qposadr[lk]),
        "com_body": 1,  # whole-body subtree root
    }


def features(model, data, idx, ref_knee_r: float, ref_knee_l: float,
             w_left: float, w_right: float, alpha_f0: float, prev_vy: float = 0.0) -> np.ndarray:
    """Build the 19-dim feature vector from the current MuJoCo state."""
    import mujoco

    q = np.asarray(data.qpos, float)
    v = np.asarray(data.qvel, float)
    angles = q[idx["qadr"]]
    vels = v[idx["vadr"]]

    # heading frame: rotate the world offset into the body's yaw-only frame
    quat = q[3:7]
    w, x, y, z = quat
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(yaw), np.sin(yaw)

    com = np.asarray(data.subtree_com[idx["com_body"]], float)
    # stance foot = the foot currently carrying more vertical load
    foot_y = np.array([data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f)].copy()
                       for f in ("left_toes_mimic", "right_toes_mimic")])
    stance = 0 if w_left >= w_right else 1
    d = com[:2] - foot_y[stance][:2]
    d_y = -s * d[0] + c * d[1]
    vy_world = v[1]
    v_y = -s * v[0] + c * v[1]

    dk_r = q[idx["knee_r"]] - ref_knee_r
    dk_l = q[idx["knee_l"]] - ref_knee_l
    return np.concatenate([
        angles, vels,
        [d_y, v_y],
        [w_left / max(w_left + w_right, 1e-6), w_right / max(w_left + w_right, 1e-6)],
        [dk_r, dk_l, alpha_f0],
    ]).astype(np.float32)
