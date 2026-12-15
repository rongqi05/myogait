#!/usr/bin/env python3
"""Action-level residual policy on top of a frozen base walking policy (Phase C2).

The frozen base (``checkpoint_12500`` or a Phase B/C checkpoint) produces
``u_base = pi(s)``.  A small MLP adds a bounded correction

    delta   ~ N(mu(phi), sigma^2)             sampled in the unbounded residual space
    mu(phi) = BETA_RES * tanh(mlp_out(phi))   the mean, bounded to [-BETA_RES, BETA_RES]
    u       = clip(u_base + clip(delta, -BETA_RES, BETA_RES), -1, 1)

with ``phi`` a compact, interpretable feature vector (not the 2418-dim policy
observation):

    0-5    knee / hip / ankle angle, left then right (rad)
    6-11   the same joints' velocities (rad/s)
    12     d_lat stance-foot lateral offset of the whole-body COM (m, body frame,
                  positive towards the body's anatomical left)
    13     v_lat lateral velocity of the root in the same frame (m/s)
    14-15  w_L, w_R  left / right foot vertical load share, from the four foot
                     touch sensors (0, 0 while both feet are in the air)
    16-17  knee target error, right then left (rad, sim minus reference)
    18     alpha  leg-strength multiplier currently applied (F0 factor)

Both lateral quantities are projections on column 0 of the free-joint body's
``xmat``.  For MyoFullBody that body frame has local x = anatomical *left* and
local y = *backward* (the pelvis body, which carries the anatomical facing, sits
at ``euler="1.57 -1.57 0"`` relative to it), so the old hand-rolled
``-sin(yaw) dx + cos(yaw) dy`` projection was the fore-aft axis, not the lateral
one.  See ``scripts/check_c2_features.py`` (pure-forward / pure-left velocity
gate) for the proof of the axis and its sign.

The last actor layer is zero-initialised, so at initialisation ``mu == 0`` and
``scripts/check_residual_identity.py`` proves a 120-step deterministic rollout is
bit-identical to the base policy.

A separate critic MLP (same features) and separate Adam optimiser live in the
same parameter tree under the ``c`` prefix; they never touch the base policy.

Why this exists: whole-network finetuning forgets (Phase B: TVC03 5/8 -> 0/8)
and Muon dilutes a newly added input channel (Phase 2C: 0.45 % sensitivity).
A separate residual head with its own Adam optimiser has neither problem.
"""
from __future__ import annotations

import numpy as np

FEATURE_DIM = 19
HIDDEN = (256, 128)
BETA_RES = 0.10
STD_INIT = 0.04
STD_MIN = 0.02
STD_MAX = 0.35
TOUCH_SENSORS = ("l_foot", "l_toes", "r_foot", "r_toes")
FLIGHT_FORCE_N = 5.0

# dims that are already bounded (w_L, w_R in [0,1]; alpha in [0.7, 1.0]) are left
# out of the running statistics so their scale is not stretched by a tiny std.
BOUNDED_DIMS = (14, 15, 18)
NORM_STD_FLOOR = 1e-2
NORM_CLIP = 10.0




def _glorot(shape, key):
    import jax.numpy as jnp
    import jax.random as jr

    lim = jnp.sqrt(6.0 / (shape[0] + shape[1]))
    return jr.uniform(key, shape, minval=-lim, maxval=lim)


def init_params(key, hidden=HIDDEN, out_dim=354, feature_dim=FEATURE_DIM, std_init=STD_INIT):
    """Actor + critic init.  Both heads' last layers are zero (residual == 0, V == 0)."""
    import jax.numpy as jnp
    import jax.random as jr

    keys = jr.split(key, 8)
    return {
        # actor
        "w1": _glorot((feature_dim, hidden[0]), keys[0]), "b1": jnp.zeros(hidden[0]),
        "w2": _glorot((hidden[0], hidden[1]), keys[1]), "b2": jnp.zeros(hidden[1]),
        "w3": jnp.zeros((hidden[1], out_dim)), "b3": jnp.zeros(out_dim),
        "log_std": jnp.full((out_dim,), jnp.log(std_init)),
        # critic (separate network, same features)
        "cw1": _glorot((feature_dim, hidden[0]), keys[2]), "cb1": jnp.zeros(hidden[0]),
        "cw2": _glorot((hidden[0], hidden[1]), keys[3]), "cb2": jnp.zeros(hidden[1]),
        "cw3": jnp.zeros((hidden[1], 1)), "cb3": jnp.zeros(1),
    }


def mlp_out(params, phi):
    import jax
    import jax.numpy as jnp

    x = jax.nn.relu(phi @ params["w1"] + params["b1"])
    x = jax.nn.relu(x @ params["w2"] + params["b2"])
    return x @ params["w3"] + params["b3"]


def residual_mean(params, feat, beta_res: float = BETA_RES):
    """THE single definition of the residual mean; rollout, PPO and eval all use it."""
    import jax.numpy as jnp

    return beta_res * jnp.tanh(mlp_out(params, feat))


def residual_std(params, lo: float = STD_MIN, hi: float = STD_MAX):
    """Exploration std of the *unbounded* residual, clipped to [lo, hi]."""
    import jax.numpy as jnp

    return jnp.clip(jnp.exp(params["log_std"]), lo, hi)


def critic_value(params, feat):
    import jax
    import jax.numpy as jnp

    x = jax.nn.relu(feat @ params["cw1"] + params["cb1"])
    x = jax.nn.relu(x @ params["cw2"] + params["cb2"])
    return (x @ params["cw3"] + params["cb3"])[..., 0]


def apply_residual(u_base, delta, beta_res: float = BETA_RES):
    """Bounded residual on top of the *clamped* base action.

    The base mean action reaches |a| = 1.84 and the env clips at +-1, so adding
    the residual to the unclamped value leaves a dead zone on every saturated
    muscle.  Clamping the base first lets a negative/positive residual pull a
    saturated membrane back::

        u = clip( clip(u_base, -1, 1) + clip(delta, -beta_res, beta_res), -1, 1)

    With ``delta == 0`` this equals ``clip(u_base)``, which the env produces
    anyway (DefaultControl clips to the actuator range), so the zero-residual
    rollout stays bit-identical to the base.
    """
    import jax.numpy as jnp

    return jnp.clip(jnp.clip(u_base, -1.0, 1.0) + jnp.clip(delta, -beta_res, beta_res), -1.0, 1.0)


def scatter_residual(delta, active_idx, nu: int):
    """Embed an active-dim residual into the full action vector (zeros elsewhere)."""
    import numpy as _np

    if isinstance(delta, _np.ndarray):
        out = _np.zeros(delta.shape[:-1] + (nu,), dtype=delta.dtype)
        out[..., _np.asarray(active_idx, int)] = delta
        return out
    import jax.numpy as jnp

    z = jnp.zeros(delta.shape[:-1] + (nu,), dtype=delta.dtype)
    return z.at[..., jnp.asarray(active_idx)].set(delta)


def active_actuators(model):
    """Actuator indices the residual may move: both lower limbs, sorted.

    Uses the anatomical groups already validated by the Phase A F0 gate
    (``_env_builder.muscle_groups``) instead of a hard-coded dimension.  Every
    other actuator keeps a residual of exactly 0.
    """
    from _env_builder import muscle_groups

    groups = muscle_groups(model)
    idx = np.concatenate([np.asarray(groups[k]["indices"], dtype=int)
                          for k in ("left_lower", "right_lower")])
    idx = np.unique(idx)
    if idx.size == 0:
        raise RuntimeError("no lower-limb actuators found")
    if not np.all((idx >= 0) & (idx < model.nu)):
        raise RuntimeError("lower-limb actuator index out of range")
    return idx.astype(np.int32)


def gaussian_logp(delta, mu, std):
    import jax.numpy as jnp

    return -0.5 * jnp.sum(((delta - mu) / std) ** 2, axis=-1) - jnp.sum(jnp.log(std), axis=-1)


# ---------------------------------------------------------------------------
# feature extraction (numpy, from live MjData)
# ---------------------------------------------------------------------------
JOINT_NAMES = ("knee_angle_l", "knee_angle_r", "hip_flexion_l", "hip_flexion_r",
               "ankle_angle_l", "ankle_angle_r")


def free_root_body(model) -> int:
    """Body id of the free joint: the subtree root that carries the whole mass.

    ``subtree_com`` of that body is the whole-body CoM and its ``xmat`` column 0
    is the body's anatomical-left axis.  Derived from the model (never hard-coded
    and never the ``pelvis`` body, whose subtree only holds pelvis + legs).
    """
    import mujoco

    free = np.flatnonzero(np.asarray(model.jnt_type) == int(mujoco.mjtJoint.mjJNT_FREE))
    if free.size != 1:
        raise RuntimeError(f"expected exactly one free joint, found {int(free.size)}")
    body = int(model.jnt_bodyid[int(free[0])])
    mass = float(model.body_subtreemass[body])
    total = float(model.body_subtreemass[0])
    if abs(mass - total) > 1e-6 * max(total, 1.0):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body)
        raise RuntimeError(f"free-joint body '{name}' carries {mass:.2f} kg of {total:.2f} kg, "
                           "it is not the whole-body subtree root")
    return body


def feature_indices(model):
    """Precompute the model indices the feature builder needs (once per model)."""
    import mujoco

    qadr, vadr = [], []
    for n in JOINT_NAMES:
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        qadr.append(int(model.jnt_qposadr[j]))
        vadr.append(int(model.jnt_dofadr[j]))
    rk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_r")
    lk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_l")
    root_body = free_root_body(model)
    sens = {}
    for name in TOUCH_SENSORS:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise RuntimeError(f"touch sensor {name} not found in the model")
        sens[name] = int(model.sensor_adr[sid])
    return {
        "qadr": np.asarray(qadr), "vadr": np.asarray(vadr),
        "root_q": np.arange(0, 7), "root_v": np.arange(0, 6),
        "knee_r": int(model.jnt_qposadr[rk]), "knee_l": int(model.jnt_qposadr[lk]),
        "root_body": root_body,
        "sens": sens,
        "sites": np.asarray([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f)
                             for f in ("left_toes_mimic", "right_toes_mimic")]),
    }


def foot_forces(model, data, idx):
    """(Fz_left, Fz_right) in newtons from the four foot touch sensors."""
    sd = np.asarray(data.sensordata, float)
    s = idx["sens"]
    fz_l = sd[s["l_foot"]] + sd[s["l_toes"]]
    fz_r = sd[s["r_foot"]] + sd[s["r_toes"]]
    return float(fz_l), float(fz_r)


def load_shares(fz_left: float, fz_right: float):
    """Continuous left/right load share; (0, 0) when both feet are off the ground."""
    total = fz_left + fz_right
    if total < FLIGHT_FORCE_N:
        return 0.0, 0.0
    return fz_left / (total + 1e-6), fz_right / (total + 1e-6)


def lateral_axis_xy(data, idx) -> np.ndarray:
    """Unit horizontal vector of the body's anatomical-left axis.

    Column 0 of the free-joint body's ``xmat`` is its local x axis, which for
    MyoFullBody points to the anatomical left.  Only the xy part is used (the
    lateral direction in the horizontal plane), renormalised so a rolled or
    pitched trunk still gives a unit vector; if the body lies exactly on its
    side the local y axis is used instead, and (1, 0) as a last resort.
    """
    xm = np.asarray(data.xmat[idx["root_body"]], float).reshape(3, 3)
    for col in (0, 1):
        axis = xm[:2, col]
        n = float(np.hypot(axis[0], axis[1]))
        if n >= 1e-6:
            return axis / n
    return np.array([1.0, 0.0])


def features(model, data, idx, ref_knee_r: float, ref_knee_l: float, alpha_f0: float) -> np.ndarray:
    """Build the 19-dim feature vector from the live MuJoCo state (no fake constants)."""
    q = np.asarray(data.qpos, float)
    v = np.asarray(data.qvel, float)
    angles = q[idx["qadr"]]
    vels = v[idx["vadr"]]

    fz_l, fz_r = foot_forces(model, data, idx)
    w_l, w_r = load_shares(fz_l, fz_r)

    com = np.asarray(data.subtree_com[idx["root_body"]], float)
    feet = np.asarray([data.site_xpos[i] for i in idx["sites"]], float)  # (2,3) L, R
    if w_l + w_r > 0.0:
        stance = 0 if w_l >= w_r else 1
    else:
        # both feet airborne: the lower foot is the one about to take the load
        stance = int(np.argmin(feet[:, 2]))
    lat = lateral_axis_xy(data, idx)
    d_lat = float(lat @ (com[:2] - feet[stance][:2]))
    v_lat = float(lat @ v[:2])

    dk_r = q[idx["knee_r"]] - ref_knee_r
    dk_l = q[idx["knee_l"]] - ref_knee_l
    return np.concatenate([
        angles, vels, [d_lat, v_lat], [w_l, w_r], [dk_r, dk_l, alpha_f0],
    ]).astype(np.float32)


# ---------------------------------------------------------------------------
# checkpoint I/O (single format for the CPU trainer, the MJX trainer and eval)
# ---------------------------------------------------------------------------
NORM_KEYS = ("norm_mean", "norm_var", "norm_count", "beta_res", "active_actuators")


class RunningNorm:
    """Feature normaliser (RunningMeanStd) shared by rollout, PPO update and eval.

    Bounded dims (``BOUNDED_DIMS``) keep mean 0 / var 1, i.e. pass through
    untouched; every other dim is standardised with a std floor of
    ``NORM_STD_FLOOR`` and clipped to +-``NORM_CLIP`` (see :func:`normalise`).
    """

    def __init__(self, dim: int, skip=BOUNDED_DIMS):
        self.skip = tuple(skip)
        self.mean = np.zeros(dim, np.float64)
        self.var = np.ones(dim, np.float64)
        self.count = 1e-4

    def update(self, x) -> None:
        x = np.asarray(x, np.float64)
        if x.ndim == 1:
            x = x[None]
        b_mean = x.mean(axis=0)
        b_var = x.var(axis=0)
        b_n = x.shape[0]
        d = b_mean - self.mean
        tot = self.count + b_n
        new_mean = self.mean + d * b_n / tot
        new_var = (self.var * self.count + b_var * b_n + d ** 2 * self.count * b_n / tot) / tot
        if self.skip:
            idx = np.asarray([i for i in range(len(self.mean)) if i not in self.skip], dtype=int)
            self.mean[idx] = new_mean[idx]
            self.var[idx] = new_var[idx]
        else:
            self.mean, self.var = new_mean, new_var
        self.count = tot

    def __call__(self, x):
        return normalise(x, self.mean, self.var)

    def state_dict(self) -> dict:
        return {"norm_mean": np.asarray(self.mean, np.float32),
                "norm_var": np.asarray(self.var, np.float32),
                "norm_count": np.asarray(self.count, np.float32)}


def normalise(phi, norm_mean, norm_var):
    """The one normalisation used at train time and at eval time.

    Identical in numpy and jax: std floored at NORM_STD_FLOOR (var >= 1e-4) and
    the output clipped to +-NORM_CLIP, so a rare feature can never blow up the
    MLP input.
    """
    import numpy as _np

    if isinstance(phi, _np.ndarray) and isinstance(norm_mean, _np.ndarray):
        den = _np.sqrt(_np.maximum(norm_var, NORM_STD_FLOOR ** 2) + 1e-8)
        return _np.clip((phi - norm_mean) / den, -NORM_CLIP, NORM_CLIP).astype(_np.float32)
    import jax.numpy as jnp

    den = jnp.sqrt(jnp.maximum(norm_var, NORM_STD_FLOOR ** 2) + 1e-8)
    return jnp.clip((phi - norm_mean) / den, -NORM_CLIP, NORM_CLIP)


def save_head(path, params, norm=None, beta_res: float = BETA_RES,
              active_actuators=None) -> None:
    """Write actor+critic params, the feature normaliser and beta_res to one npz.

    ``norm`` is a :class:`RunningNorm` (or its ``state_dict``).  The normaliser is
    stored under ``NORM_KEYS`` so :func:`load_head` can split it back out.
    """
    payload = {k: np.asarray(v) for k, v in params.items()}
    if norm is not None:
        payload.update(norm.state_dict() if hasattr(norm, "state_dict") else dict(norm))
    payload["beta_res"] = np.asarray(beta_res, np.float32)
    if active_actuators is not None:
        payload["active_actuators"] = np.asarray(active_actuators, np.int32)
    np.savez(path, **payload)


def load_head(path):
    """Return (params, norm_dict, beta_res, active_actuators).

    Legacy 354-dim heads have no ``active_actuators`` key: they default to the
    full action vector, i.e. ``np.arange(params["w3"].shape[1])``.
    """
    raw = np.load(path)
    params = {k: raw[k] for k in raw.files if k not in NORM_KEYS}
    norm = {k: raw[k] for k in ("norm_mean", "norm_var", "norm_count") if k in raw.files}
    beta = float(raw["beta_res"]) if "beta_res" in raw.files else BETA_RES
    if "active_actuators" in raw.files:
        active = np.asarray(raw["active_actuators"], dtype=np.int64)
    else:
        active = np.arange(int(np.asarray(params["w3"]).shape[1]), dtype=np.int64)
    return params, norm, beta, active
