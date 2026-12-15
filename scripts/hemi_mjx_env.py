#!/usr/bin/env python3
"""Stage 1 compact-observation / reconstructed-reward MyoFullBody MJX environment.

This module is intentionally independent of the Phase C2 residual modules.  It
reuses only the validated physical conventions:

* the local anatomical-left axis is column 0 of the free-joint body's ``xmat``
  (``residual_policy.lateral_axis_xy``); forward is ``-column 1`` because for
  MyoFullBody the free-root body frame has local x = anatomical left and local
  y = backward;
* the whole-body CoM body is resolved with ``residual_policy.free_root_body``;
* muscle weakness scales ``actuator_gainprm[:, 2]`` (F0), never column 0.

The environment keeps the upstream MJX dynamics / trajectory handler / terminal
handler, but replaces the observation with a compact state and replaces the
reward with the reconstructed Stage-1 objective:

    observation (583 dims, see ``obs_layout``):
      82 absolute q of all non-root/non-finger joints (upper + lower limbs + trunk)
      82 absolute dq of all non-root/non-finger joints
      20 key joint position errors (q_ref - q) over lower limbs + trunk
      20 key joint velocity errors (dq_ref - dq)
      1  root height (z)
      1  root height error (z_ref - z)
      3  local gravity direction (xmat^T @ world [0, 0, -1])
      3  root linear velocity in the root-local frame
      3  root local angular velocity (qvel[3:6])
      1  root tilt
      2  local lateral / forward position error
      2  local lateral / forward velocity error
      3  heading error (angle, sin, cos)
      2  foot touch load shares w_L, w_R
      1  condition scalar alpha (fixed 1.0 in Stage 1)
      3  reference phase (phase, sin, cos)
      354 current muscle activations ``data.act`` (eliminates act-dynamics latency)

    reward:
      joint position / velocity tracking, upright torso, heading tracking,
      local position / velocity tracking, foot-contact phase alignment,
      alive height reward, muscle activation squared penalty and action smooth
      penalty.

Mirror augmentation uses the joint / actuator mappings validated by
``scripts/check_mirror_symmetry.py``.  Mirrored trajectories are generated as
cache files (``Stage1Mirror/...``) and sampled uniformly together with the
originals, so ``mirror_prob=0.5`` gives exactly 50 % mirrored episodes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

from _env_builder import muscle_groups, scale_muscle_groups
from residual_policy import free_root_body

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = "artifacts/checkpoints/checkpoint_12500"
CACHE_ROOT = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
DEFAULT_MANIFEST = ROOT / "configs/stage1_dataset_manifest.json"
DEFAULT_STAGE0_MANIFEST = ROOT / "configs/stage0_dataset_manifest.json"

TOUCH_SENSORS = ("l_foot", "l_toes", "r_foot", "r_toes")
FLIGHT_FORCE_N = 5.0

# Joints covered by the compact observation.  Lower-limb hip/knee/ankle plus
# pelvis/spine joints; symmetric names are paired for mirror augmentation.
OBS_JOINT_NAMES = (
    "hip_flexion_l", "hip_flexion_r",
    "hip_adduction_l", "hip_adduction_r",
    "hip_rotation_l", "hip_rotation_r",
    "knee_angle_l", "knee_angle_r",
    "ankle_angle_l", "ankle_angle_r",
    "subtalar_angle_l", "subtalar_angle_r",
    "mtp_angle_l", "mtp_angle_r",
    "flex_extension", "lat_bending", "axial_rotation",
    "Abs_t1", "Abs_t2", "Abs_r3",
)
N_OBS_JOINTS = len(OBS_JOINT_NAMES)
J = N_OBS_JOINTS
# MyoFullBody 1.0.5 with disable_fingers=True has 82 non-root joints / 354 actuators.
N_BODY_JOINTS = 82
N_MUSCLES = 354

# observation offsets (total dimension = 583)
OBS_Q_ALL = 0
OBS_DQ_ALL = OBS_Q_ALL + N_BODY_JOINTS
OBS_Q_ERR = OBS_DQ_ALL + N_BODY_JOINTS
OBS_DQ_ERR = OBS_Q_ERR + J
OBS_ROOT_Z = OBS_DQ_ERR + J
OBS_ROOT_Z_ERR = OBS_ROOT_Z + 1
OBS_GRAVITY_LOCAL = OBS_ROOT_Z_ERR + 1
OBS_ROOT_LINVEL_LOCAL = OBS_GRAVITY_LOCAL + 3
OBS_ROOT_ANGVEL_LOCAL = OBS_ROOT_LINVEL_LOCAL + 3
OBS_ROOT_TILT = OBS_ROOT_ANGVEL_LOCAL + 3
OBS_POS_LAT = OBS_ROOT_TILT + 1
OBS_POS_FWD = OBS_POS_LAT + 1
OBS_VEL_LAT = OBS_POS_FWD + 1
OBS_VEL_FWD = OBS_VEL_LAT + 1
OBS_HEADING = OBS_VEL_FWD + 1
OBS_HEADING_SIN = OBS_HEADING + 1
OBS_HEADING_COS = OBS_HEADING_SIN + 1
OBS_W_L = OBS_HEADING_COS + 1
OBS_W_R = OBS_W_L + 1
OBS_ALPHA = OBS_W_R + 1
OBS_PHASE = OBS_ALPHA + 1
OBS_PHASE_SIN = OBS_PHASE + 1
OBS_PHASE_COS = OBS_PHASE_SIN + 1
OBS_ACT = OBS_PHASE_COS + 1
COMPACT_OBS_DIM = OBS_ACT + N_MUSCLES

# Bounded features that must not be stretched by the running normaliser.
# Activations, foot load shares, phase, alpha and sin/cos stay in their natural
# ranges; the normaliser treats them as identity.
BOUNDED_OBS_DIMS = (
    OBS_HEADING_SIN, OBS_HEADING_COS,
    OBS_W_L, OBS_W_R, OBS_ALPHA,
    OBS_PHASE, OBS_PHASE_SIN, OBS_PHASE_COS,
) + tuple(range(OBS_ACT, OBS_ACT + N_MUSCLES))


def obs_layout() -> dict:
    return {
        "dim": COMPACT_OBS_DIM,
        "n_joints": N_OBS_JOINTS,
        "n_body_joints": N_BODY_JOINTS,
        "n_muscles": N_MUSCLES,
        "joint_names": list(OBS_JOINT_NAMES),
        "q_all": [OBS_Q_ALL, OBS_Q_ALL + N_BODY_JOINTS],
        "dq_all": [OBS_DQ_ALL, OBS_DQ_ALL + N_BODY_JOINTS],
        "q_err": [OBS_Q_ERR, OBS_Q_ERR + J],
        "dq_err": [OBS_DQ_ERR, OBS_DQ_ERR + J],
        "root_z": OBS_ROOT_Z,
        "root_z_err": OBS_ROOT_Z_ERR,
        "gravity_local": [OBS_GRAVITY_LOCAL, OBS_GRAVITY_LOCAL + 3],
        "root_linvel_local": [OBS_ROOT_LINVEL_LOCAL, OBS_ROOT_LINVEL_LOCAL + 3],
        "root_angvel_local": [OBS_ROOT_ANGVEL_LOCAL, OBS_ROOT_ANGVEL_LOCAL + 3],
        "root_tilt": OBS_ROOT_TILT,
        "pos_lat": OBS_POS_LAT,
        "pos_fwd": OBS_POS_FWD,
        "vel_lat": OBS_VEL_LAT,
        "vel_fwd": OBS_VEL_FWD,
        "heading": OBS_HEADING,
        "heading_sin": OBS_HEADING_SIN,
        "heading_cos": OBS_HEADING_COS,
        "w_L": OBS_W_L,
        "w_R": OBS_W_R,
        "alpha": OBS_ALPHA,
        "phase": OBS_PHASE,
        "phase_sin": OBS_PHASE_SIN,
        "phase_cos": OBS_PHASE_COS,
        "act": [OBS_ACT, OBS_ACT + N_MUSCLES],
        "bounded_dims": list(BOUNDED_OBS_DIMS),
    }


# ---------------------------------------------------------------------------
# reward weights (all terms documented in the module docstring)
# ---------------------------------------------------------------------------
DEFAULT_REWARD_WEIGHTS = {
    "joint_pos": 0.40,
    "joint_vel": 0.20,
    "upright": 0.15,
    "heading": 0.10,
    "local_pos": 0.10,
    "local_vel": 0.10,
    "contact": 0.15,
    "alive_height": 0.15,
    "act_sq": 0.02,
    "act_smooth": 0.005,
    "sigma_joint_pos": 0.25,
    "sigma_joint_vel": 1.5,
    "sigma_tilt": 0.25,
    "sigma_heading": 0.35,
    "sigma_pos": 0.30,
    "sigma_vel": 0.50,
    "sigma_contact": 0.25,
    "sigma_z": 0.12,
    "alive_height_min_m": 0.50,
    "alive_height_width_m": 0.05,
}
REWARD_TERM_NAMES = (
    "joint_pos", "joint_vel", "upright", "heading", "local_pos", "local_vel",
    "contact", "alive_height", "penalty_act_sq", "penalty_act_smooth",
)


# ---------------------------------------------------------------------------
# compact running normaliser (clipped, checkpointable)
# ---------------------------------------------------------------------------
class ClippedRunningNorm:
    """Running mean/variance normaliser with input/output clipping.

    Bounded dimensions listed in ``skip`` keep mean 0 / var 1 (identity).
    Raw inputs are clipped to ``+-raw_clip`` before updating the statistics and
    the normalised output is clipped to ``+-out_clip`` with a std floor, so a
    rare jump can never create a huge policy input at train or eval time.
    """

    def __init__(self, dim: int, skip=BOUNDED_OBS_DIMS,
                 raw_clip: float = 10.0, std_floor: float = 1e-2, out_clip: float = 10.0):
        self.dim = int(dim)
        self.skip = tuple(int(i) for i in skip)
        self.raw_clip = float(raw_clip)
        self.std_floor = float(std_floor)
        self.out_clip = float(out_clip)
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.var = np.ones(self.dim, dtype=np.float64)
        self.count = 1e-4

    def _mask(self):
        m = np.ones(self.dim, dtype=bool)
        if self.skip:
            m[list(self.skip)] = False
        return m

    def update(self, x) -> None:
        x = np.asarray(x, np.float64)
        if x.ndim == 1:
            x = x[None]
        x = np.clip(x, -self.raw_clip, self.raw_clip)
        b_mean = x.mean(axis=0)
        b_var = x.var(axis=0)
        b_n = x.shape[0]
        d = b_mean - self.mean
        tot = self.count + b_n
        new_mean = self.mean + d * b_n / tot
        new_var = (self.var * self.count + b_var * b_n + d ** 2 * self.count * b_n / tot) / tot
        mask = self._mask()
        self.mean[mask] = new_mean[mask]
        self.var[mask] = new_var[mask]
        self.count = tot

    def normalise_np(self, x):
        return normalise_np(x, self.mean, self.var,
                            std_floor=self.std_floor, out_clip=self.out_clip)

    def normalise_jax(self, x, mean=None, var=None):
        m = self.mean if mean is None else mean
        v = self.var if var is None else var
        return normalise_jax(x, m, v, std_floor=self.std_floor, out_clip=self.out_clip)

    def state_dict(self) -> dict:
        return {"norm_mean": np.asarray(self.mean, np.float32),
                "norm_var": np.asarray(self.var, np.float32),
                "norm_count": np.asarray(self.count, np.float32)}

    def load_state_dict(self, d) -> None:
        self.mean = np.asarray(d["norm_mean"], np.float64).reshape(-1)
        self.var = np.asarray(d["norm_var"], np.float64).reshape(-1)
        self.count = float(np.asarray(d["norm_count"]).reshape(-1)[0])
        if self.mean.size != self.dim:
            raise ValueError(f"norm dim mismatch: {self.mean.size} vs {self.dim}")


def normalise_np(x, mean, var, std_floor: float = 1e-2, out_clip: float = 10.0):
    import numpy as _np

    x = _np.asarray(x, dtype=_np.float64)
    m = _np.asarray(mean, dtype=_np.float64)
    v = _np.asarray(var, dtype=_np.float64)
    std = _np.maximum(_np.sqrt(_np.maximum(v, 1e-12)), std_floor)
    y = (x - m) / std
    return _np.clip(y, -out_clip, out_clip).astype(_np.float32)


def normalise_jax(x, mean, var, std_floor: float = 1e-2, out_clip: float = 10.0):
    m = jnp.asarray(mean, dtype=jnp.float32)
    v = jnp.asarray(var, dtype=jnp.float32)
    std = jnp.maximum(jnp.sqrt(jnp.maximum(v, 1e-12)), std_floor)
    y = (jnp.asarray(x, jnp.float32) - m) / std
    return jnp.clip(y, -out_clip, out_clip)


# ---------------------------------------------------------------------------
# model / index constants
# ---------------------------------------------------------------------------
def build_obs_constants(model) -> dict:
    """Index constants for the compact-observation builder (from an MjModel)."""
    import mujoco

    def jid(name):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            raise RuntimeError(f"joint {name} not found in model")
        return j

    def sid(name):
        s = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if s < 0:
            raise RuntimeError(f"sensor {name} not found in model")
        return s

    sensor_adr = []
    for name in TOUCH_SENSORS:
        s = sid(name)
        if int(model.sensor_dim[s]) != 1:
            raise RuntimeError(f"expected scalar touch sensor {name}, got dim {model.sensor_dim[s]}")
        sensor_adr.append(int(model.sensor_adr[s]))

    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
                   for i in range(model.njnt)]
    body_joint_names = [n for n in joint_names if n != "root"]
    if len(body_joint_names) != N_BODY_JOINTS:
        raise RuntimeError(
            f"expected {N_BODY_JOINTS} non-root joints in MyoFullBody 1.0.5, "
            f"got {len(body_joint_names)}")
    if int(model.na) != N_MUSCLES:
        raise RuntimeError(f"expected {N_MUSCLES} muscle activations, got {int(model.na)}")
    return {
        "root_body": int(free_root_body(model)),
        "qadr": np.asarray([model.jnt_qposadr[jid(n)] for n in OBS_JOINT_NAMES], np.int32),
        "vadr": np.asarray([model.jnt_dofadr[jid(n)] for n in OBS_JOINT_NAMES], np.int32),
        "qadr_all": np.asarray([model.jnt_qposadr[jid(n)] for n in body_joint_names], np.int32),
        "vadr_all": np.asarray([model.jnt_dofadr[jid(n)] for n in body_joint_names], np.int32),
        "body_joint_names": body_joint_names,
        "sens": np.asarray(sensor_adr, np.int32),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "na": int(model.na),
    }


def make_terms_jax(consts: dict):
    """Pure-JAX state terms used by both the observation and the reward.

    All fields have a leading batch dimension ``B``.  Errors are ``ref - sim``
    in the model's local frame.  Lateral/forward axes come from ``xmat``
    column 0 / -column 1 of the free-joint body (anatomical left / forward).
    """
    root_body = int(consts["root_body"])
    qadr = jnp.asarray(consts["qadr"])
    vadr = jnp.asarray(consts["vadr"])
    qadr_all = jnp.asarray(consts["qadr_all"])
    vadr_all = jnp.asarray(consts["vadr_all"])
    s_lf, s_lt, s_rf, s_rt = [int(v) for v in consts["sens"]]
    two_pi = 2.0 * jnp.pi

    def terms(data, ref_qpos, ref_qvel, phase):
        q = data.qpos
        v = data.qvel
        q_all = q[:, qadr_all]
        dq_all = v[:, vadr_all]

        q_err = ref_qpos[:, qadr] - q[:, qadr]
        dq_err = ref_qvel[:, vadr] - v[:, vadr]

        root_z = q[:, 2]
        ref_root_z = ref_qpos[:, 2]
        rz_err = ref_root_z - root_z

        xm = data.xmat[:, root_body, :, :]          # (B, 3, 3)
        # xm maps root-local -> world.  Local gravity is R^T @ [0, 0, -1]
        # (= minus the third row of R); local linear velocity is R^T v_world.
        gravity_local = -xm[:, 2, :]
        linvel_local = jnp.einsum("bri,br->bi", xm, v[:, :3])
        angvel_local = v[:, 3:6]

        lat_raw = xm[:, :2, 0]
        fwd_raw = -xm[:, :2, 1]
        lat_n = jnp.linalg.norm(lat_raw, axis=-1, keepdims=True)
        fwd_n = jnp.linalg.norm(fwd_raw, axis=-1, keepdims=True)
        lat_ok = lat_n >= 1e-6
        fwd_ok = fwd_n >= 1e-6
        lat = jnp.where(lat_ok, lat_raw / jnp.maximum(lat_n, 1e-6),
                        jnp.array([1.0, 0.0], dtype=q.dtype))
        fwd = jnp.where(fwd_ok, fwd_raw / jnp.maximum(fwd_n, 1e-6),
                        jnp.array([1.0, 0.0], dtype=q.dtype))

        # reference root orientation from the free-joint quaternion (w, x, y, z)
        rq = ref_qpos[:, 3:7]
        w, x, y, z = rq[:, 0], rq[:, 1], rq[:, 2], rq[:, 3]
        ref_lat = jnp.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z)], axis=-1)
        ref_fwd = -jnp.stack([2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z)], axis=-1)
        rn = jnp.linalg.norm(ref_fwd, axis=-1, keepdims=True)
        ref_fwd = jnp.where(rn >= 1e-6, ref_fwd / jnp.maximum(rn, 1e-6),
                            jnp.array([1.0, 0.0], dtype=q.dtype))

        dxy = ref_qpos[:, :2] - q[:, :2]
        dv = ref_qvel[:, :2] - v[:, :2]
        pos_lat = jnp.sum(dxy * lat, axis=-1)
        pos_fwd = jnp.sum(dxy * fwd, axis=-1)
        vel_lat = jnp.sum(dv * lat, axis=-1)
        vel_fwd = jnp.sum(dv * fwd, axis=-1)

        heading_sin = fwd[:, 0] * ref_fwd[:, 1] - fwd[:, 1] * ref_fwd[:, 0]
        heading_cos = jnp.sum(fwd * ref_fwd, axis=-1)
        heading = jnp.arctan2(heading_sin, heading_cos)

        # body +z axis in world coordinates = third column of xmat
        cos_tilt = jnp.clip(xm[:, 2, 2], -1.0, 1.0)
        tilt = jnp.arccos(cos_tilt)

        sd = data.sensordata
        fz_l = sd[:, s_lf] + sd[:, s_lt]
        fz_r = sd[:, s_rf] + sd[:, s_rt]
        total = fz_l + fz_r
        loaded = total >= FLIGHT_FORCE_N
        w_l = jnp.where(loaded, fz_l / (total + 1e-6), 0.0)
        w_r = jnp.where(loaded, fz_r / (total + 1e-6), 0.0)

        phase = jnp.clip(phase, 0.0, 1.0)
        return {
            "q_all": q_all,
            "dq_all": dq_all,
            "q_err": q_err,
            "dq_err": dq_err,
            "root_z": root_z,
            "ref_root_z": ref_root_z,
            "rz_err": rz_err,
            "gravity_local": gravity_local,
            "linvel_local": linvel_local,
            "angvel_local": angvel_local,
            "tilt": tilt,
            "pos_lat": pos_lat,
            "pos_fwd": pos_fwd,
            "vel_lat": vel_lat,
            "vel_fwd": vel_fwd,
            "heading": heading,
            "heading_sin": jnp.sin(heading),
            "heading_cos": jnp.cos(heading),
            "w_l": w_l,
            "w_r": w_r,
            "act": data.act,
            "phase": phase,
            "phase_sin": jnp.sin(two_pi * phase),
            "phase_cos": jnp.cos(two_pi * phase),
        }

    return terms


def obs_from_terms_jax(terms: dict, alpha: float):
    batch = terms["q_err"].shape[0]
    alpha_arr = jnp.full((batch,), float(alpha), dtype=terms["q_err"].dtype)
    return jnp.concatenate([
        terms["q_all"],
        terms["dq_all"],
        terms["q_err"],
        terms["dq_err"],
        jnp.stack([terms["root_z"], terms["rz_err"]], axis=-1),
        terms["gravity_local"],
        terms["linvel_local"],
        terms["angvel_local"],
        terms["tilt"][:, None],
        jnp.stack([terms["pos_lat"], terms["pos_fwd"], terms["vel_lat"], terms["vel_fwd"]], axis=-1),
        jnp.stack([terms["heading"], terms["heading_sin"], terms["heading_cos"]], axis=-1),
        jnp.stack([terms["w_l"], terms["w_r"]], axis=-1),
        alpha_arr[:, None],
        jnp.stack([terms["phase"], terms["phase_sin"], terms["phase_cos"]], axis=-1),
        terms["act"],
    ], axis=-1)


def make_obs_jax(consts: dict, alpha: float = 1.0):
    terms_fn = make_terms_jax(consts)

    def obs_fn(data, ref_qpos, ref_qvel, phase):
        return obs_from_terms_jax(terms_fn(data, ref_qpos, ref_qvel, phase), alpha)

    return obs_fn


def make_reward_jax(consts: dict, weights: dict | None = None, alpha: float = 1.0):
    w = dict(DEFAULT_REWARD_WEIGHTS)
    if weights:
        w.update({k: float(v) for k, v in weights.items()})
    terms_fn = make_terms_jax(consts)

    def reward_fn(data, ref_qpos, ref_qvel, phase, ref_contact, action, prev_action):
        t = terms_fn(data, ref_qpos, ref_qvel, phase)
        q_err = t["q_err"]
        dq_err = t["dq_err"]

        r_pos = jnp.exp(-jnp.mean(q_err ** 2, axis=-1) / (w["sigma_joint_pos"] ** 2))
        r_vel = jnp.exp(-jnp.mean(dq_err ** 2, axis=-1) / (w["sigma_joint_vel"] ** 2))
        r_upright = jnp.exp(-(t["tilt"] / w["sigma_tilt"]) ** 2)
        r_heading = jnp.exp(-(t["heading"] / w["sigma_heading"]) ** 2)
        r_lpos = jnp.exp(-(t["pos_lat"] ** 2 + t["pos_fwd"] ** 2) / (w["sigma_pos"] ** 2))
        r_lvel = jnp.exp(-(t["vel_lat"] ** 2 + t["vel_fwd"] ** 2) / (w["sigma_vel"] ** 2))

        w_sim = jnp.stack([t["w_l"], t["w_r"]], axis=-1)
        r_contact = jnp.exp(-jnp.mean((w_sim - ref_contact) ** 2, axis=-1) / (w["sigma_contact"] ** 2))

        alive = jax.nn.sigmoid((t["root_z"] - w["alive_height_min_m"]) / w["alive_height_width_m"])
        r_alive = jnp.exp(-(t["rz_err"] / w["sigma_z"]) ** 2) * alive

        e_act = jnp.mean(action ** 2, axis=-1)
        e_smooth = jnp.mean((action - prev_action) ** 2, axis=-1)

        reward = (
            w["joint_pos"] * r_pos
            + w["joint_vel"] * r_vel
            + w["upright"] * r_upright
            + w["heading"] * r_heading
            + w["local_pos"] * r_lpos
            + w["local_vel"] * r_lvel
            + w["contact"] * r_contact
            + w["alive_height"] * r_alive
            - w["act_sq"] * e_act
            - w["act_smooth"] * e_smooth
        )
        comps = jnp.stack([
            r_pos, r_vel, r_upright, r_heading, r_lpos, r_lvel,
            r_contact, r_alive, e_act, e_smooth,
        ], axis=-1)
        return reward, comps

    return reward_fn


# ---------------------------------------------------------------------------
# numpy compact observation (for CPU evaluation and tests)
# ---------------------------------------------------------------------------
def _rot_cols_from_quat_wxyz(q):
    w, x, y, z = [float(v) for v in q]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return np.array([[r00, r01, 0.0], [r10, r11, 0.0], [r20, r21, r22]])


def compact_obs_numpy(model, consts, data, ref_qpos, ref_qvel, phase, alpha, contact_weights=None):
    """Numpy implementation matching ``make_obs_jax`` (for eval and unit tests)."""
    q = np.asarray(data.qpos, float).reshape(-1)
    v = np.asarray(data.qvel, float).reshape(-1)
    ref_qpos = np.asarray(ref_qpos, float).reshape(-1)
    ref_qvel = np.asarray(ref_qvel, float).reshape(-1)
    qadr_all = np.asarray(consts["qadr_all"], int)
    vadr_all = np.asarray(consts["vadr_all"], int)
    qadr = np.asarray(consts["qadr"], int)
    vadr = np.asarray(consts["vadr"], int)

    q_all = q[qadr_all]
    dq_all = v[vadr_all]
    q_err = ref_qpos[qadr] - q[qadr]
    dq_err = ref_qvel[vadr] - v[vadr]
    rz_err = float(ref_qpos[2] - q[2])

    xm = np.asarray(data.xmat, float).reshape(-1, 3, 3)[int(consts["root_body"])]
    gravity_local = -xm[2, :]
    linvel_local = xm.T @ v[:3]
    angvel_local = v[3:6]

    lat_raw = xm[:2, 0]
    fwd_raw = -xm[:2, 1]
    if np.linalg.norm(lat_raw) >= 1e-6:
        lat = lat_raw / np.linalg.norm(lat_raw)
    else:
        lat = np.array([1.0, 0.0])
    if np.linalg.norm(fwd_raw) >= 1e-6:
        fwd = fwd_raw / np.linalg.norm(fwd_raw)
    else:
        fwd = np.array([1.0, 0.0])

    R = _rot_cols_from_quat_wxyz(ref_qpos[3:7])
    ref_fwd = -R[:2, 1]
    n = np.linalg.norm(ref_fwd)
    ref_fwd = ref_fwd / max(n, 1e-6) if n >= 1e-6 else np.array([1.0, 0.0])

    dxy = ref_qpos[:2] - q[:2]
    dv = ref_qvel[:2] - v[:2]
    pos_lat = float(lat @ dxy)
    pos_fwd = float(fwd @ dxy)
    vel_lat = float(lat @ dv)
    vel_fwd = float(fwd @ dv)
    heading = float(np.arctan2(fwd[0] * ref_fwd[1] - fwd[1] * ref_fwd[0], float(fwd @ ref_fwd)))
    tilt = float(np.arccos(np.clip(xm[2, 2], -1.0, 1.0)))

    sd = np.asarray(data.sensordata, float)
    s_lf, s_lt, s_rf, s_rt = [int(x) for x in consts["sens"]]
    fz_l = sd[s_lf] + sd[s_lt]
    fz_r = sd[s_rf] + sd[s_rt]
    total = fz_l + fz_r
    if total >= FLIGHT_FORCE_N:
        w_l, w_r = fz_l / (total + 1e-6), fz_r / (total + 1e-6)
    else:
        w_l = w_r = 0.0

    act = getattr(data, "act", None)
    if act is None:
        act = np.zeros(N_MUSCLES, dtype=np.float64)
    else:
        act = np.asarray(act, float).reshape(-1)
    if act.size >= N_MUSCLES:
        act = act[:N_MUSCLES]
    else:
        act = np.pad(act, (0, N_MUSCLES - act.size))

    ph = float(np.clip(phase, 0.0, 1.0))
    out = np.concatenate([
        q_all, dq_all, q_err, dq_err,
        [q[2], rz_err],
        gravity_local, linvel_local, angvel_local,
        [tilt],
        [pos_lat, pos_fwd, vel_lat, vel_fwd],
        [heading, np.sin(heading), np.cos(heading)],
        [w_l, w_r],
        [float(alpha)],
        [ph, np.sin(2.0 * np.pi * ph), np.cos(2.0 * np.pi * ph)],
        act,
    ]).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# reference contact-phase weights and trajectory sampling helpers
# ---------------------------------------------------------------------------
def compute_reference_contact_weights(base_env_or_th) -> np.ndarray:
    """Per-frame reference foot load shares from the reference foot heights.

    The trajectory materialiser stores the 17 mimic sites including
    ``left_toes_mimic`` / ``right_toes_mimic``.  A foot close to the trajectory's
    lowest foot height is treated as loaded; the share is a soft comparison of
    the two foot heights.  The output has shape ``(n_frames, 2)`` and is indexed
    by the same concatenated frame index used by the trajectory handler.
    """
    th = getattr(base_env_or_th, "th", base_env_or_th)
    site_names = list(th.traj.info.site_names)
    li = site_names.index("left_toes_mimic")
    ri = site_names.index("right_toes_mimic")
    sx = np.asarray(th.traj.data.site_xpos, float)
    if sx.size == 0:
        raise RuntimeError("trajectory has no site_xpos; load with the standard full cache")
    qpos = np.asarray(th.traj.data.qpos, float)
    sp = np.asarray(th.traj.data.split_points, int)
    out = np.zeros((qpos.shape[0], 2), dtype=np.float32)
    n_traj = len(sp) - 1
    for ti in range(n_traj):
        a, b = int(sp[ti]), int(sp[ti + 1])
        z_l = sx[a:b, li, 2]
        z_r = sx[a:b, ri, 2]
        floor = float(min(z_l.min(), z_r.min()))
        h = np.minimum(z_l, z_r) - floor
        load = 1.0 / (1.0 + np.exp((h - 0.04) / 0.015))
        share = 1.0 / (1.0 + np.exp(-(z_r - z_l) / 0.03))
        out[a:b, 0] = load * share
        out[a:b, 1] = load * (1.0 - share)
    return out


def make_ref_batch_fn(th, ref_contact):
    sp = jnp.asarray(th.traj.data.split_points)
    qpos_all = th.traj.data.qpos
    qvel_all = th.traj.data.qvel
    contact_all = jnp.asarray(ref_contact)

    def ref_batch(carry):
        ts = carry.traj_state
        start = sp[ts.traj_no]
        end = sp[ts.traj_no + 1]
        ind = start + ts.subtraj_step_no
        init_ind = start + ts.subtraj_step_no_init
        ref_qpos = qpos_all[ind]
        # The trajectory handler places the simulation root xy at the origin by
        # subtracting the episode's initial reference xy (MimicReward convention).
        init_xy = qpos_all[init_ind, :2]
        ref_qpos = ref_qpos.at[:, :2].set(ref_qpos[:, :2] - init_xy)
        ref_qvel = qvel_all[ind]
        length = jnp.maximum(end - start - 1, 1)
        phase = ts.subtraj_step_no / length.astype(jnp.float32)
        contact = contact_all[ind]
        return ref_qpos, ref_qvel, phase, contact

    return ref_batch


# ---------------------------------------------------------------------------
# mirror utilities (validated mappings)
# ---------------------------------------------------------------------------
def load_env_model(model_dir: str | None = None):
    """Compile the MyoFullBody env model (354 actuators, fingers disabled)."""
    if model_dir:
        import mujoco
        xml = Path(model_dir).expanduser().resolve() / "model/body/myofullbody.xml"
        return mujoco.MjModel.from_xml_path(str(xml))
    from musclemimic.environments.humanoids.myofullbody import MyoFullBody
    env = MyoFullBody(headless=True, disable_fingers=True)
    return env._model


def mirror_maps(model) -> dict:
    """Joint qpos/qvel mirror maps and actuator permutation from the model."""
    import mujoco
    from check_mirror_symmetry import analyse_model_symmetry, joint_qpos_map

    sym = analyse_model_symmetry(model)
    sign_map = sym["sign_map"]
    joint_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    adr = joint_qpos_map(joint_names, model.jnt_type)

    qpos_perm = np.arange(model.nq, dtype=np.int32)
    qpos_sign = np.ones(model.nq, dtype=np.float64)
    qvel_perm = np.arange(model.nv, dtype=np.int32)
    qvel_sign = np.ones(model.nv, dtype=np.float64)
    # root free joint: position y negated; local angular velocity y/z negated
    qpos_sign[1] = -1.0
    qvel_sign[1] = -1.0
    qvel_sign[4] = -1.0
    qvel_sign[5] = -1.0
    for name in joint_names[1:]:
        a_q = int(adr[name])
        a_v = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        partner = None
        if name.endswith("_r") or name.endswith("_l"):
            other = name[:-2] + ("_l" if name.endswith("_r") else "_r")
            if other in adr:
                partner = other
        sign = float(sign_map.get(name, 1.0))
        if partner is not None:
            b_q = int(adr[partner])
            b_v = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, partner)])
            # mirrored value at this target position comes from the partner
            qpos_perm[a_q] = b_q
            qvel_perm[a_v] = b_v
        else:
            qpos_perm[a_q] = a_q
            qvel_perm[a_v] = a_v
        qpos_sign[a_q] = sign
        qvel_sign[a_v] = sign

    # actuator permutation (muscle activations are positive scalars: swap only)
    groups = muscle_groups(model)
    act_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    name_to_idx = {n: i for i, n in enumerate(act_names)}
    act_perm = np.arange(model.nu, dtype=np.int32)
    paired = 0
    for left, right in (("left_lower", "right_lower"), ("left_trunk", "right_trunk"),
                        ("left_upper", "right_upper")):
        ln, rn = groups[left]["names"], groups[right]["names"]
        if left == "left_upper":
            pairs = [(l, l[:-5]) for l in ln if l[:-5] in rn]
        else:
            pairs = [(l, l[:-2] + "_r") for l in ln if l[:-2] + "_r" in rn]
        if len(pairs) != len(ln) or len(pairs) != len(rn):
            raise RuntimeError(f"incomplete muscle mirror pairing in {left}/{right}: {len(pairs)} of {len(ln)}")
        for l, r in pairs:
            il, ir = name_to_idx[l], name_to_idx[r]
            act_perm[il] = ir
            act_perm[ir] = il
            paired += 2
    if not np.all(act_perm[act_perm] == np.arange(model.nu)):
        raise RuntimeError("actuator mirror permutation is not an involution")
    if paired != model.nu:
        raise RuntimeError(f"unpaired actuators: {model.nu - paired}")
    body_joint_names = [n for n in joint_names if n != "root"]
    body_qadr = np.asarray(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
         for n in body_joint_names], np.int32)
    body_vadr = np.asarray(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
         for n in body_joint_names], np.int32)
    return {
        "joint_names": joint_names,
        "body_joint_names": body_joint_names,
        "body_qadr": body_qadr,
        "body_vadr": body_vadr,
        "joint_sign_map": sign_map,
        "qpos_perm": qpos_perm,
        "qpos_sign": qpos_sign,
        "qvel_perm": qvel_perm,
        "qvel_sign": qvel_sign,
        "actuator_perm": act_perm,
    }


def mirror_qpos_np(qpos: np.ndarray, maps: dict) -> np.ndarray:
    """Mirror a batch of qpos frames using the model-derived maps.

    Root quaternion uses ``R' = S_world R S_local`` with
    ``S_world = diag(1,-1,1)`` and ``S_local = diag(-1,1,1)``; joint values are
    swapped/sign-mapped and consecutive quaternions keep a continuous sign.
    """
    from scipy.spatial.transform import Rotation

    qpos = np.asarray(qpos, dtype=np.float64)
    out = qpos[:, maps["qpos_perm"]] * maps["qpos_sign"][None, :]
    out[:, 1] = -qpos[:, 1]
    S_world = np.diag([1.0, -1.0, 1.0])
    S_local = np.diag([-1.0, 1.0, 1.0])
    prev = None
    for t in range(qpos.shape[0]):
        w, x, y, z = qpos[t, 3:7]
        R = Rotation.from_quat([x, y, z, w]).as_matrix()
        q = Rotation.from_matrix(S_world @ R @ S_local).as_quat()
        q_new = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)
        q_new /= max(np.linalg.norm(q_new), 1e-12)
        if prev is not None and np.dot(q_new, prev) < 0:
            q_new = -q_new
        out[t, 3:7] = q_new
        prev = q_new
    return out


def mirror_qvel_np(qvel: np.ndarray, maps: dict) -> np.ndarray:
    qvel = np.asarray(qvel, dtype=np.float64)
    out = qvel[:, maps["qvel_perm"]] * maps["qvel_sign"][None, :]
    out[:, 1] = -qvel[:, 1]
    out[:, 4] = -qvel[:, 4]
    out[:, 5] = -qvel[:, 5]
    return out


def mirror_motion_npz(src: Path, dst: Path, maps: dict) -> Path:
    """Write a mirrored copy of a trajectory npz into the cache."""
    d = np.load(src, allow_pickle=True)
    payload = {k: d[k] for k in d.files if k not in ("qpos", "qvel")}
    payload["qpos"] = mirror_qpos_np(np.asarray(d["qpos"], float), maps).astype(np.float32)
    if "qvel" in d.files and np.asarray(d["qvel"]).size:
        payload["qvel"] = mirror_qvel_np(np.asarray(d["qvel"], float), maps).astype(np.float32)
    else:
        payload["qvel"] = np.zeros((payload["qpos"].shape[0], len(maps["qvel_perm"])), np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(dst)
    return dst


READY_PREFIX = "Stage1Ready"
READY_MIRROR_PREFIX = "Stage1ReadyMirror"
_TRAJ_INFO_KEYS = (
    "joint_names", "frequency", "body_names", "site_names", "metadata", "njnt",
    "jnt_type", "nbody", "body_rootid", "body_weldid", "body_mocapid", "body_pos",
    "body_quat", "body_ipos", "body_iquat", "nsite", "site_bodyid", "site_pos",
    "site_quat",
)
_EMPTY_DATA_KEYS = (
    "xpos", "xquat", "cvel", "subtree_com", "site_xpos", "site_xmat",
    "cvel_parent", "subtree_com_root",
)


def _choose_template_npz(motions: list[str], cache_root: Path):
    """Prefer a sparse-metadata (CMU-style) file as the common TrajectoryInfo.

    CMU retargets store only qpos/qvel with ``body_names=None``/``site_names=None``
    while some KIT files materialised full body/site names; concatenation
    requires identical static info.  Reusing a sparse template for every Stage-1
    ready copy keeps the mixed slow-healthy set concatenable; the trajectory
    handler recomputes site positions for the env's 17 mimic sites anyway.
    """
    fallback = None
    for key in motions:
        src = cache_root / f"{key}.npz"
        if not src.exists():
            raise FileNotFoundError(f"motion not found: {src}")
        if fallback is None:
            fallback = src
        try:
            with np.load(src, allow_pickle=True) as d:
                bn = d["body_names"] if "body_names" in d.files else None
                sn = d["site_names"] if "site_names" in d.files else None
                if (bn is None or np.asarray(bn).size == 0) and (sn is None or np.asarray(sn).size == 0):
                    return src
        except Exception:
            continue
    return fallback


def _write_ready_npz(src: Path, dst: Path, template: dict, maps: dict | None = None) -> Path:
    d = np.load(src, allow_pickle=True)
    qpos = np.asarray(d["qpos"], np.float32)
    qvel = np.asarray(d["qvel"], np.float32)
    split_points = np.asarray(d["split_points"], np.int32) if "split_points" in d.files else np.array([0, len(qpos)], np.int32)
    payload = dict(template)
    if maps is not None:
        qpos = mirror_qpos_np(qpos, maps).astype(np.float32)
        qvel = mirror_qvel_np(qvel, maps).astype(np.float32)
    payload["qpos"] = qpos
    payload["qvel"] = qvel
    payload["split_points"] = split_points
    for k in _EMPTY_DATA_KEYS:
        payload[k] = np.empty(0, np.float32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(dst)
    return dst


def _make_template(src: Path) -> dict:
    d = np.load(src, allow_pickle=True)
    template = {}
    for k in _TRAJ_INFO_KEYS:
        if k in d.files:
            template[k] = np.asarray(d[k]) if np.asarray(d[k]).dtype != object else np.array(d[k], dtype=object)
    return template


def prepare_ready_motions(motions: list[str], model=None, cache_root: Path = CACHE_ROOT):
    """Create normalised Stage1Ready originals and mirrors; return (orig, mirror) keys."""
    template = _make_template(_choose_template_npz(motions, cache_root))
    maps = None
    orig_keys, mirror_keys = [], []
    for key in motions:
        src = cache_root / f"{key}.npz"
        orig_rel = f"{READY_PREFIX}/{key}"
        mirror_rel = f"{READY_MIRROR_PREFIX}/{key}"
        dst_o = cache_root / f"{orig_rel}.npz"
        dst_m = cache_root / f"{mirror_rel}.npz"
        _write_ready_npz(src, dst_o, template, maps=None)
        if maps is None:
            if model is None:
                model = load_env_model()
            maps = mirror_maps(model)
        _write_ready_npz(src, dst_m, template, maps=maps)
        orig_keys.append(orig_rel)
        mirror_keys.append(mirror_rel)
    return orig_keys, mirror_keys


def ensure_mirrored_motions(motions: list[str], model=None, cache_root: Path = CACHE_ROOT) -> list[str]:
    """Create/stage mirrored cache files for the given motion keys."""
    _orig, mirrors = prepare_ready_motions(motions, model=model, cache_root=cache_root)
    return mirrors


def expand_motions_with_mirror(motions: list[str], mirror_prob: float, model=None,
                               cache_root: Path = CACHE_ROOT) -> list[str]:
    """Return the ready motion list passed to the env for a mirror probability.

    ``mirror_prob`` 0.0 -> originals only, 0.5 -> originals + mirrors (uniform
    sampling = 50 % mirrored), 1.0 -> mirrors only.  Every returned file is a
    normalised ready copy with compatible TrajectoryInfo.
    """
    if not (0.0 <= mirror_prob <= 1.0):
        raise ValueError(f"mirror_prob must be in [0,1], got {mirror_prob}")
    originals, mirrors = prepare_ready_motions(motions, model=model, cache_root=cache_root)
    if mirror_prob == 0.0:
        return originals
    if mirror_prob == 1.0:
        return mirrors
    if abs(mirror_prob - 0.5) < 1e-9:
        out = []
        for a, b in zip(originals, mirrors):
            out.extend([a, b])
        return out
    raise ValueError("only mirror_prob in {0.0, 0.5, 1.0} is supported by the trajectory-list sampler")


def mirror_compact_obs_np(obs: np.ndarray, maps: dict) -> np.ndarray:
    """Transform a full-body compact observation under the left/right mirror.

    Models the validated joint / actuator reflection:

    * absolute q, dq and the 20 key tracking errors swap left/right joints and
      apply the model-derived joint sign map;
    * root height and tilt are invariant; local gravity and local linear
      velocity negate their local x component; local angular velocity negates
      its local y/z components (axial-vector reflection);
    * lateral errors and heading negate; forward terms, phase and alpha are
      invariant; foot load shares w_L/w_R swap;
    * the 354-dim muscle activation state is permuted by ``actuator_perm``.
    """
    obs = np.asarray(obs, dtype=np.float64).copy()
    out = obs.copy()
    sign_map = maps["joint_sign_map"]

    # All non-root joints (absolute q and dq) from the model-derived root/joint maps.
    body_qadr = np.asarray(maps["body_qadr"], dtype=int)
    body_vadr = np.asarray(maps["body_vadr"], dtype=int)
    qadr_to_idx = {int(a): j for j, a in enumerate(body_qadr)}
    vadr_to_idx = {int(a): j for j, a in enumerate(body_vadr)}
    qpos_perm = np.asarray(maps["qpos_perm"], dtype=int)
    qpos_sign = np.asarray(maps["qpos_sign"], dtype=float)
    qvel_perm = np.asarray(maps["qvel_perm"], dtype=int)
    qvel_sign = np.asarray(maps["qvel_sign"], dtype=float)
    for j, a in enumerate(body_qadr):
        src = qadr_to_idx.get(int(qpos_perm[int(a)]), j)
        out[OBS_Q_ALL + j] = qpos_sign[int(a)] * obs[OBS_Q_ALL + src]
    for j, a in enumerate(body_vadr):
        src = vadr_to_idx.get(int(qvel_perm[int(a)]), j)
        out[OBS_DQ_ALL + j] = qvel_sign[int(a)] * obs[OBS_DQ_ALL + src]

    # 20 key tracking errors.
    name_to_idx = {n: i for i, n in enumerate(OBS_JOINT_NAMES)}
    for i, name in enumerate(OBS_JOINT_NAMES):
        partner = None
        if name.endswith("_r") or name.endswith("_l"):
            other = name[:-2] + ("_l" if name.endswith("_r") else "_r")
            if other in name_to_idx:
                partner = other
        j = name_to_idx[partner] if partner is not None else i
        s = float(sign_map.get(name, 1.0))
        out[OBS_Q_ERR + i] = s * obs[OBS_Q_ERR + j]
        out[OBS_DQ_ERR + i] = s * obs[OBS_DQ_ERR + j]

    # Root-local frame reflects local x; axial angular velocity flips y/z.
    out[OBS_ROOT_Z] = obs[OBS_ROOT_Z]
    out[OBS_ROOT_Z_ERR] = obs[OBS_ROOT_Z_ERR]
    out[OBS_GRAVITY_LOCAL:OBS_GRAVITY_LOCAL + 3] = obs[OBS_GRAVITY_LOCAL:OBS_GRAVITY_LOCAL + 3] * np.array([-1.0, 1.0, 1.0])
    out[OBS_ROOT_LINVEL_LOCAL:OBS_ROOT_LINVEL_LOCAL + 3] = obs[OBS_ROOT_LINVEL_LOCAL:OBS_ROOT_LINVEL_LOCAL + 3] * np.array([-1.0, 1.0, 1.0])
    out[OBS_ROOT_ANGVEL_LOCAL:OBS_ROOT_ANGVEL_LOCAL + 3] = obs[OBS_ROOT_ANGVEL_LOCAL:OBS_ROOT_ANGVEL_LOCAL + 3] * np.array([1.0, -1.0, -1.0])
    out[OBS_ROOT_TILT] = obs[OBS_ROOT_TILT]

    out[OBS_POS_LAT] = -obs[OBS_POS_LAT]
    out[OBS_POS_FWD] = obs[OBS_POS_FWD]
    out[OBS_VEL_LAT] = -obs[OBS_VEL_LAT]
    out[OBS_VEL_FWD] = obs[OBS_VEL_FWD]
    out[OBS_HEADING] = -obs[OBS_HEADING]
    out[OBS_HEADING_SIN] = -obs[OBS_HEADING_SIN]
    out[OBS_HEADING_COS] = obs[OBS_HEADING_COS]
    out[OBS_W_L] = obs[OBS_W_R]
    out[OBS_W_R] = obs[OBS_W_L]
    out[OBS_ALPHA] = obs[OBS_ALPHA]
    out[OBS_PHASE] = obs[OBS_PHASE]
    out[OBS_PHASE_SIN] = obs[OBS_PHASE_SIN]
    out[OBS_PHASE_COS] = obs[OBS_PHASE_COS]

    act_perm = np.asarray(maps["actuator_perm"], dtype=int)
    out[OBS_ACT:OBS_ACT + N_MUSCLES] = obs[OBS_ACT + act_perm]
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# environment wrapper
# ---------------------------------------------------------------------------
class HemiEnvState(NamedTuple):
    env_state: Any
    obs_raw: jnp.ndarray
    prev_action: jnp.ndarray
    ep_step: jnp.ndarray


def _unwrap_base_env(wrapped):
    cur = wrapped
    for _ in range(16):
        if getattr(cur, "mjx_enabled", False):
            return cur
        nxt = getattr(cur, "env", None)
        if nxt is None:
            break
        cur = nxt
    raise RuntimeError("could not find the underlying MJX env")


def _build_base_mjx_env(motions: list[str], num_envs: int = 8, horizon: int = 1000,
                        alpha: float = 1.0, backend: str = "warp",
                        checkpoint_path: str = DEFAULT_CHECKPOINT,
                        start_from_random_step: bool = True,
                        nconmax: int | None = None, njmax: int | None = None,
                        eval_terminal: bool = False):
    """Build the upstream MJX MyoFullBody env with explicit trajectory list."""
    from loco_mujoco.task_factories import TaskFactory
    from musclemimic.core.wrappers import AutoResetWrapper, LogWrapper, VecEnv
    from musclemimic.runner.eval_utils import apply_temporal_params, load_checkpoint
    from omegaconf import OmegaConf

    config, _agent_state, _metadata = load_checkpoint(checkpoint_path)
    OmegaConf.set_struct(config, False)
    apply_temporal_params(config)

    env_params = OmegaConf.to_container(config.experiment.env_params, resolve=True)
    env_params.update(env_name="MjxMyoFullBody", headless=True, horizon=int(horizon),
                      num_envs=int(num_envs), mjx_backend=backend)
    if nconmax is not None:
        env_params["nconmax"] = int(nconmax)
    if njmax is not None:
        env_params["njmax"] = int(njmax)
    env_params.setdefault("th_params", {})
    env_params["th_params"]["start_from_random_step"] = bool(start_from_random_step)
    if eval_terminal:
        from fullbody._eval_terminal import apply_eval_terminal_defaults
        apply_eval_terminal_defaults(env_params, config, strict_termination=False)

    task_params = OmegaConf.to_container(config.experiment.task_factory.params, resolve=True)
    task_params["amass_dataset_conf"]["rel_dataset_path"] = list(motions)
    task_params["amass_dataset_conf"]["dataset_group"] = None

    factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
    env = factory.make(**env_params, **task_params)
    if not getattr(env, "mjx_enabled", False):
        raise RuntimeError("expected an MJX environment (env name MjxMyoFullBody)")
    env.th.to_jax()

    if alpha != 1.0:
        scale_muscle_groups(env._model, left_lower=float(alpha), right_lower=1.0)
        env.sys = env.sys.replace(actuator_gainprm=jnp.asarray(env._model.actuator_gainprm))

    wrapped = VecEnv(env)
    wrapped = LogWrapper(wrapped)
    wrapped = AutoResetWrapper(wrapped)
    return wrapped


class HemiMjxEnv:
    """Compact-observation, reconstructed-reward wrapper around MJX MyoFullBody."""

    def __init__(self, wrapped_env, base_env, consts: dict, alpha: float = 1.0,
                 reward_weights: dict | None = None, motions: list[str] | None = None,
                 mirror_prob: float = 0.0):
        self.env = wrapped_env
        self.base_env = base_env
        self.model = base_env._model
        self.consts = consts
        self.alpha = float(alpha)
        self.motions = list(motions or [])
        self.mirror_prob = float(mirror_prob)
        self.num_envs = int(base_env.num_envs) if hasattr(base_env, "num_envs") else None
        self.act_dim = int(self.model.nu)
        self.obs_dim = COMPACT_OBS_DIM
        self.terms_fn = make_terms_jax(consts)
        self.obs_fn = make_obs_jax(consts, alpha=self.alpha)
        self.reward_fn = make_reward_jax(consts, reward_weights, alpha=self.alpha)
        self.ref_contact = compute_reference_contact_weights(base_env)
        self.ref_batch_fn = make_ref_batch_fn(base_env.th, self.ref_contact)

    def _obs_from_inner(self, inner):
        ref_qpos, ref_qvel, phase, _ = self.ref_batch_fn(inner.additional_carry)
        return self.obs_fn(inner.data, ref_qpos, ref_qvel, phase)

    def reset(self, rng_keys):
        from mjx_env import unwrap_mjx_state
        _up_obs, env_state = self.env.reset(rng_keys)
        inner = unwrap_mjx_state(env_state)
        obs = self._obs_from_inner(inner)
        batch = obs.shape[0]
        state = HemiEnvState(
            env_state=env_state,
            obs_raw=obs,
            prev_action=jnp.full((batch, self.act_dim), 0.5, dtype=jnp.float32),
            ep_step=jnp.zeros((batch,), dtype=jnp.int32),
        )
        return obs, state

    def step(self, state: HemiEnvState, action):
        from mjx_env import unwrap_mjx_state

        (_up_obs, _rew_up, absorbing, done, _info_up, updated_state,
         transition_state, _transition_up_obs) = self.env.step_with_transition(state.env_state, action)

        inner_tr = unwrap_mjx_state(transition_state)
        ref_qpos_tr, ref_qvel_tr, phase_tr, contact_tr = self.ref_batch_fn(inner_tr.additional_carry)
        terms_tr = self.terms_fn(inner_tr.data, ref_qpos_tr, ref_qvel_tr, phase_tr)
        reward, comps = self.reward_fn(
            inner_tr.data, ref_qpos_tr, ref_qvel_tr, phase_tr, contact_tr,
            action, state.prev_action,
        )
        trans_obs = obs_from_terms_jax(terms_tr, self.alpha)

        inner_new = unwrap_mjx_state(updated_state)
        obs_new = self._obs_from_inner(inner_new)

        ep_len = state.ep_step + 1
        episode_length_done = jnp.where(done, ep_len, jnp.zeros_like(ep_len))
        next_ep_step = jnp.where(done, jnp.zeros_like(ep_len), ep_len)
        prev_action = jnp.where(done[:, None], 0.5, action)

        next_state = HemiEnvState(
            env_state=updated_state,
            obs_raw=obs_new,
            prev_action=prev_action,
            ep_step=next_ep_step,
        )
        info = {
            "reward_terms": comps,
            "episode_length_done": episode_length_done,
            "transition_obs": trans_obs,
        }
        return obs_new, reward, absorbing, done, info, next_state

    def step_with_transition(self, state: HemiEnvState, action):
        obs_new, reward, absorbing, done, info, next_state = self.step(state, action)
        return (obs_new, info["transition_obs"], reward, absorbing, done, info, next_state)


def build_hemi_env(motions: list[str], num_envs: int = 8, horizon: int = 1000,
                   alpha: float = 1.0, mirror_prob: float = 0.5,
                   reward_weights: dict | None = None,
                   backend: str = "warp",
                   checkpoint_path: str = DEFAULT_CHECKPOINT,
                   start_from_random_step: bool = True,
                   nconmax: int | None = 160, njmax: int | None = None,
                   eval_terminal: bool = False,
                   cache_root: Path = CACHE_ROOT) -> HemiMjxEnv:
    """Build a Stage-1 env with compact obs, reconstructed reward and optional mirror augmentation."""
    model = load_env_model()
    expanded = expand_motions_with_mirror(motions, mirror_prob, model=model, cache_root=cache_root)
    wrapped = _build_base_mjx_env(
        expanded, num_envs=num_envs, horizon=horizon, alpha=alpha, backend=backend,
        checkpoint_path=checkpoint_path, start_from_random_step=start_from_random_step,
        nconmax=nconmax, njmax=njmax, eval_terminal=eval_terminal,
    )
    base = _unwrap_base_env(wrapped)
    consts = build_obs_constants(base._model)
    return HemiMjxEnv(
        wrapped_env=wrapped, base_env=base, consts=consts, alpha=alpha,
        reward_weights=reward_weights, motions=expanded, mirror_prob=mirror_prob,
    )


# ---------------------------------------------------------------------------
# dataset / manifest helpers
# ---------------------------------------------------------------------------
def load_manifest_motions(path: str | Path | None = None, dataset: str = "slow_healthy") -> list[str]:
    """Return the unique motion keys from the Stage-1 manifest (or Stage-0 fallback)."""
    p = Path(path) if path else (DEFAULT_MANIFEST if DEFAULT_MANIFEST.exists() else DEFAULT_STAGE0_MANIFEST)
    if not p.exists():
        raise FileNotFoundError(f"manifest not found: {p}")
    m = json.loads(p.read_text())
    if dataset == "slow_healthy":
        clips = m.get("slow_healthy_clips", [])
        if clips and isinstance(clips[0], dict) and "duplicate_variant" in clips[0]:
            return [c["key"] for c in clips if not c.get("duplicate_variant", False)]
        if clips and isinstance(clips[0], dict) and "key" in clips[0]:
            seen, out = set(), []
            for c in clips:
                if c["key"] not in seen:
                    seen.add(c["key"])
                    out.append(c["key"])
            return out
        return list(m.get("slow_healthy_unique_motions", []))
    if dataset == "patients_train":
        d = m.get("train_subject_details", [])
        return [x["key"] for x in d if not x.get("excluded", False)]
    raise ValueError(f"unknown dataset {dataset}")
