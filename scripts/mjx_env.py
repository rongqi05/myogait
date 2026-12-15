"""MJX (GPU, vmap'd) environment + pure-JAX residual features (Phase C2, Step 2).

Mirrors the eval construction in ``_env_builder.build_eval_bundle`` but keeps
the ``MjxMyoFullBody`` env name so the environment runs on the MJX GPU backend
(``mujoco_warp``), and adds:

* a list of reference motions (uniform sampling, or weighted by repeating a
  path), and
* a left lower-limb F0 bucket: ``scale_muscle_groups(model, left_lower=alpha)``
  written into ``actuator_gainprm[:, 2]`` of both the CPU template model and the
  MJX model (see ``check_mjx_features.py`` for the physical 0.7000x gate).

The residual features are recomputed here in pure JAX from the MJX ``Data`` so
they can live inside ``jax.lax.scan``; ``check_mjx_features.py`` proves they
match ``residual_policy.features()`` on the CPU state to < 1e-5.
"""
from __future__ import annotations

import numpy as np
from omegaconf import OmegaConf

from _env_builder import muscle_groups, scale_muscle_groups
from residual_policy import free_root_body

CHECKPOINT = "artifacts/checkpoints/checkpoint_12500"
JOINT_NAMES = ("knee_angle_l", "knee_angle_r", "hip_flexion_l", "hip_flexion_r",
               "ankle_angle_l", "ankle_angle_r")
TOUCH_SENSORS = ("l_foot", "l_toes", "r_foot", "r_toes")
FOOT_SITES = ("left_toes_mimic", "right_toes_mimic")
FLIGHT_FORCE_N = 5.0


def mjx_index_constants(model) -> dict:
    """Index constants for the JAX feature builder, taken from the CPU mjModel."""
    import mujoco

    def jid(name):
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))

    def sid(name):
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name))

    def site(name):
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name))

    root_body = free_root_body(model)
    return {
        "root_body": root_body,
        "qadr": np.asarray([model.jnt_qposadr[jid(n)] for n in JOINT_NAMES], np.int32),
        "vadr": np.asarray([model.jnt_dofadr[jid(n)] for n in JOINT_NAMES], np.int32),
        "knee_r": int(model.jnt_qposadr[jid("knee_angle_r")]),
        "knee_l": int(model.jnt_qposadr[jid("knee_angle_l")]),
        "sens": np.asarray([model.sensor_adr[sid(n)] for n in TOUCH_SENSORS], np.int32),
        "sites": np.asarray([site(n) for n in FOOT_SITES], np.int32),
    }


def make_features_jax(consts: dict):
    """Return ``features_jax(data, ref_qpos, alpha)`` (batched over a leading axis).

    Bit-for-bit the same definition as ``residual_policy.features``: 6 joint
    angles, 6 joint velocities, the lateral (whole-body CoM minus stance foot)
    offset and the lateral root velocity (both projected on the free-joint
    body's xmat column 0, i.e. the anatomical-left axis), (w_L, w_R) real foot
    load shares from the four touch sensors, knee target errors (right, left)
    and alpha.
    """
    import jax.numpy as jnp

    qadr = jnp.asarray(consts["qadr"])
    root_body = int(consts["root_body"])
    vadr = jnp.asarray(consts["vadr"])
    knee_r, knee_l = consts["knee_r"], consts["knee_l"]
    s_lfoot, s_ltoes, s_rfoot, s_rtoes = [int(v) for v in consts["sens"]]
    site_l, site_r = [int(v) for v in consts["sites"]]

    def features_jax(data, ref_qpos, alpha):
        q = data.qpos
        v = data.qvel
        angles = q[:, qadr]
        vels = v[:, vadr]

        sd = data.sensordata
        fz_l = sd[:, s_lfoot] + sd[:, s_ltoes]
        fz_r = sd[:, s_rfoot] + sd[:, s_rtoes]
        total = fz_l + fz_r
        loaded = total >= FLIGHT_FORCE_N
        w_l = jnp.where(loaded, fz_l / (total + 1e-6), 0.0)
        w_r = jnp.where(loaded, fz_r / (total + 1e-6), 0.0)

        com = data.subtree_com[:, root_body, :2]
        feet = jnp.stack([data.site_xpos[:, site_l, :], data.site_xpos[:, site_r, :]], axis=1)
        stance = jnp.where(loaded, jnp.where(w_l >= w_r, 0, 1), jnp.argmin(feet[:, :, 2], axis=1))
        idx = stance[:, None, None]
        foot_xy = jnp.take_along_axis(feet[:, :, :2], idx, axis=1)[:, 0, :]
        d = com - foot_xy

        # anatomical-left axis: column 0 of the root xmat, projected on xy
        xm = data.xmat[:, root_body, :, :]                      # (B, 3, 3)
        axis = xm[:, :2, 0]
        n = jnp.linalg.norm(axis, axis=-1)
        alt = xm[:, :2, 1]
        n_alt = jnp.linalg.norm(alt, axis=-1)
        use_alt = n < 1e-6
        axis = jnp.where(use_alt[:, None], alt, axis)
        n = jnp.where(use_alt, n_alt, n)
        ok = n >= 1e-6
        lat = jnp.where(ok[:, None], axis / jnp.maximum(n, 1e-6)[:, None],
                        jnp.array([1.0, 0.0], dtype=q.dtype))
        d_lat = jnp.sum(d * lat, axis=-1)
        v_lat = jnp.sum(v[:, :2] * lat, axis=-1)

        dk_r = q[:, knee_r] - ref_qpos[:, knee_r]
        dk_l = q[:, knee_l] - ref_qpos[:, knee_l]
        batch = q.shape[0]
        return jnp.concatenate([
            angles, vels, jnp.stack([d_lat, v_lat], axis=-1),
            jnp.stack([w_l, w_r], axis=-1),
            jnp.stack([dk_r, dk_l, jnp.full((batch,), alpha, dtype=q.dtype)], axis=-1),
        ], axis=-1)

    return features_jax


def build_mjx_env(motions, num_envs: int = 8, horizon: int = 1000,
                  f0_left_lower: float = 1.0, backend: str = "warp",
                  checkpoint_path: str = CHECKPOINT, start_step: int = 0,
                  eval_terminal: bool = False,
                  start_from_random_step: bool = True):
    """Build a vectorised MJX env (``num_envs`` copies).

    Returns ``(env, consts)`` where ``env`` is the wrapped env
    (VecEnv -> LogWrapper -> AutoResetWrapper) and ``consts`` holds the feature
    index constants read from the (unscaled) CPU model.

    The two flags separate the training convention from the evaluation one:

    ``start_from_random_step``
        True (training default) resets each episode at a random frame of the
        sampled reference, which is what the upstream trainer does and what
        covers the mid-clip state distribution.  False (evaluation) always
        starts at frame 0.
    ``eval_terminal``
        True applies the *validation* terminal-state handler
        (``mean_site_deviation_threshold = 0.5``); False (training default)
        keeps the handler the base policy was trained with
        (``MeanRelativeSiteDeviationWithRootTerminalStateHandler``, 1.0).
    """
    from fullbody._eval_terminal import apply_eval_terminal_defaults
    from loco_mujoco.task_factories import TaskFactory
    from musclemimic.core.wrappers import AutoResetWrapper, LogWrapper, VecEnv
    from musclemimic.runner.eval_utils import apply_temporal_params, load_checkpoint

    config, _agent_state, _metadata = load_checkpoint(checkpoint_path)
    OmegaConf.set_struct(config, False)
    apply_temporal_params(config)

    env_params = OmegaConf.to_container(config.experiment.env_params, resolve=True)
    env_params.update(env_name="MjxMyoFullBody", headless=True, horizon=int(horizon),
                      num_envs=int(num_envs), mjx_backend=backend)
    env_params.setdefault("th_params", {})
    env_params["th_params"]["start_from_random_step"] = bool(start_from_random_step)
    if start_step:
        env_params["th_params"]["fixed_start_conf"] = [0, int(start_step)]
        env_params["th_params"]["random_start"] = False
    if eval_terminal:
        apply_eval_terminal_defaults(env_params, config, strict_termination=False)

    task_params = OmegaConf.to_container(config.experiment.task_factory.params, resolve=True)
    task_params["amass_dataset_conf"]["rel_dataset_path"] = list(motions)
    task_params["amass_dataset_conf"]["dataset_group"] = None

    factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
    env = factory.make(**env_params, **task_params)
    if not getattr(env, "mjx_enabled", False):
        raise RuntimeError("expected an MJX environment (env_name MjxMyoFullBody)")
    env.th.to_jax()

    consts = mjx_index_constants(env._model)

    if f0_left_lower != 1.0:
        scale_muscle_groups(env._model, left_lower=f0_left_lower, right_lower=1.0)
        import jax.numpy as jnp
        env.sys = env.sys.replace(actuator_gainprm=jnp.asarray(env._model.actuator_gainprm))

    wrapped = VecEnv(env)
    wrapped = LogWrapper(wrapped)
    wrapped = AutoResetWrapper(wrapped)
    return wrapped, consts


def unwrap_mjx_state(state):
    """Return the inner ``MjxState`` of a wrapped (possibly vmapped) env state."""
    from musclemimic.algorithms.common.env_state_utils import unwrap_to_mjx

    inner, _rewrap = unwrap_to_mjx(state)
    return inner


def ref_qpos_from_carry(th, carry):
    """Reference qpos at the current trajectory frame (batched over envs)."""
    ts = carry.traj_state
    ind = th.traj.data.split_points[ts.traj_no] + ts.subtraj_step_no
    return th.traj.data.qpos[ind]
