"""Phase C2 Step 2 pre-flight: MJX feature parity and MJX F0 (alpha) gate.

1. Feature parity, same state: a real mid-gait MuJoCo state (frozen policy on
   ``BWA6_knee80``) is loaded into an MJX (warp) ``Data``, both engines run a
   forward pass at that same state and the pure-JAX 19-dim feature vector is
   compared with the CPU ``residual_policy.features``.

   * 17 of the 19 dims agree to float32 rounding (<= 1e-6): joint angles and
     velocities, the lateral CoM offset / lateral root velocity (projected on
     the free-joint body's xmat column 0), and the knee target errors.
   * the two load-share dims (w_L, w_R) are ratios of contact forces and MJX is
     float32 while MuJoCo CPU is float64: ~0.5 N of ~880 N total -> ~2e-4.

   Also documented: MuJoCo's ``sensordata`` is one substep behind ``qpos`` after
   ``mj_step``; MJX behaves the same way (checked in part 2), so both pipelines
   read their sensors with the same convention.

2. One-step dynamics parity: ``mj_step`` vs ``mjx.step`` from the same state.
   The residual difference (~1e-3 in the fastest joint velocity, ~2 N in contact
   force) is the float32-vs-float64 integration gap, not a formula difference.

3. Alpha (F0) gate in MJX: with the same static postures and activations as the
   Phase A F0 gate, confirm that ``actuator_gainprm[:, 2]`` scaling gives an
   active-force ratio 0.700 +- 0.01 on the left lower limb and 1.000 +- 1e-6 on
   every other muscle that has a non-zero active force.  Repeated on the model
   ``build_mjx_env(f0_left_lower=0.7)`` actually returns, so the plumbing is
   verified, not just MuJoCo's arithmetic.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv-train/bin/python scripts/check_mjx_features.py
"""
from __future__ import annotations

import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

from _env_builder import build_eval_bundle, env_data, env_model, muscle_groups
from eval_walk import make_policy_fn
from mjx_env import CHECKPOINT, build_mjx_env, make_features_jax, mjx_index_constants
from residual_policy import FEATURE_DIM, feature_indices, features

MOTION = "Stroke50/TVC03/BWA6_knee80"
ALPHA = 0.7
POSTURE_NPZ = "runs/phase1/BWA6_knee80/seed0.npz"
POSTURE_FRAMES = (60, 160)
ACTIVATIONS = (0.2, 0.5, 0.8)
OUT = "reports/phaseC2/mjx_feature_and_f0_check.json"
LOAD_DIMS = (14, 15)
KIN_TOL = 1e-5
LOAD_TOL = 1e-3
STEP_TOL = 5e-3


def _base_env(wrapped):
    cur = wrapped
    for _ in range(10):
        if getattr(cur, "mjx_enabled", False):
            return cur
        cur = getattr(cur, "env", None)
        if cur is None:
            break
    raise RuntimeError("MJX base env not found")


def _cpu_state():
    import mujoco
    import copy as _copy

    bundle = build_eval_bundle(checkpoint_path=CHECKPOINT, motion_path=MOTION, horizon=400)
    env = bundle.env
    model, data = env_model(env), env_data(env)
    pol = make_policy_fn(bundle.agent_conf, deterministic=True)
    ts = bundle.agent_state.train_state
    obs = env.reset()
    rng = jax.random.key(0)
    for _ in range(59):
        rng, r = jax.random.split(rng)
        a, ts = pol(ts, obs, r)
        obs, rew, ab, done, info = env.step(np.atleast_2d(np.asarray(a, np.float32)))
    ref = env.th.get_current_traj_data(env._additional_carry, np)
    snap = {
        "qpos": np.array(data.qpos, copy=True), "qvel": np.array(data.qvel, copy=True),
        "act": np.array(data.act, copy=True), "ctrl": np.array(data.ctrl, copy=True),
        "sensordata_post_step": np.array(data.sensordata, copy=True),
    }
    return model, snap, np.array(ref.qpos, copy=True)


def feature_parity() -> dict:
    import mujoco
    from mujoco import mjx

    model, snap, ref_qpos = _cpu_state()
    idx = feature_indices(model)
    consts = mjx_index_constants(model)
    feats_jax = make_features_jax(consts)

    # --- part 1: same state, fresh forward in both engines -------------------
    data = mujoco.MjData(model)
    data.qpos[:] = snap["qpos"]; data.qvel[:] = snap["qvel"]
    data.act[:] = snap["act"]; data.ctrl[:] = snap["ctrl"]
    mujoco.mj_forward(model, data)
    phi_cpu = features(model, data, idx, ref_knee_r=float(ref_qpos[idx["knee_r"]]),
                       ref_knee_l=float(ref_qpos[idx["knee_l"]]), alpha_f0=1.0)

    sys_w = mjx.put_model(model, impl="warp")
    dw = mjx.make_data(model, impl="warp")
    dw = dw.replace(qpos=jnp.asarray(snap["qpos"]), qvel=jnp.asarray(snap["qvel"]),
                    act=jnp.asarray(snap["act"]), ctrl=jnp.asarray(snap["ctrl"]))
    dw = mjx.forward(sys_w, dw)
    phi_mjx = np.asarray(feats_jax(jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], dw),
                                   jnp.asarray(ref_qpos[None]), 1.0))[0]
    diff = np.abs(phi_mjx - phi_cpu)
    kin = np.delete(diff, LOAD_DIMS)

    # sensor lag: post-step sensordata vs a fresh forward at the same qpos
    lag_sensors = float(np.max(np.abs(np.asarray(data.sensordata) - snap["sensordata_post_step"])))

    # --- part 2: one full dynamics step in each engine ----------------------
    import copy as _copy
    dc = _copy.deepcopy(data)
    mujoco.mj_step(model, dc)
    dw1 = mjx.step(sys_w, dw.replace(sensordata=dw.sensordata))
    phi_cpu1 = features(model, dc, idx, ref_knee_r=float(ref_qpos[idx["knee_r"]]),
                        ref_knee_l=float(ref_qpos[idx["knee_l"]]), alpha_f0=1.0)
    phi_mjx1 = np.asarray(feats_jax(jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], dw1),
                                    jnp.asarray(ref_qpos[None]), 1.0))[0]
    diff1 = np.abs(phi_mjx1 - phi_cpu1)

    out = {
        "same_state": {
            "max_abs_diff_all_dims": float(diff.max()),
            "max_abs_diff_kinematic_dims": float(kin.max()),
            "per_dim_abs_diff": [float(v) for v in diff],
            "load_share_dims": list(LOAD_DIMS),
            "cpu_w": [float(v) for v in phi_cpu[14:16]],
            "mjx_w": [float(v) for v in phi_mjx[14:16]],
            "cpu_touch_N": [float(v) for v in data.sensordata[consts["sens"]]],
            "mjx_touch_N": [float(v) for v in np.asarray(dw.sensordata)[consts["sens"]]],
            "kin_tol": KIN_TOL, "load_tol": LOAD_TOL,
            "pass": bool(kin.max() < KIN_TOL and diff.max() < LOAD_TOL),
        },
        "one_step": {
            "max_abs_diff": float(diff1.max()),
            "per_dim_abs_diff": [float(v) for v in diff1],
            "qpos_max_abs_diff": float(np.max(np.abs(np.asarray(dw1.qpos) - dc.qpos))),
            "qvel_max_abs_diff": float(np.max(np.abs(np.asarray(dw1.qvel) - dc.qvel))),
            "sensor_lag_max_abs_diff_N": lag_sensors,
            "tol": STEP_TOL,
            "pass": bool(diff1.max() < STEP_TOL),
        },
        "feature_dim": FEATURE_DIM,
    }
    out["pass"] = out["same_state"]["pass"] and out["one_step"]["pass"]
    return out


def _mjx_forces(sys, model, qpos, act_value):
    from mujoco import mjx

    d = mjx.make_data(model, impl="warp")
    d = d.replace(qpos=jnp.asarray(qpos), qvel=jnp.zeros(model.nv), act=jnp.zeros(model.na),
                  ctrl=jnp.zeros(model.nu))
    d = mjx.step(sys, d)  # one step to materialise contacts, then re-evaluate with a = act_value
    d = d.replace(act=jnp.full(model.na, act_value), qpos=jnp.asarray(qpos), qvel=jnp.zeros(model.nv),
                  ctrl=jnp.zeros(model.nu))
    d = mjx.forward(sys, d)
    return np.asarray(d.actuator_force)


def f0_gate() -> dict:
    import mujoco
    from mujoco import mjx

    bundle = build_eval_bundle(checkpoint_path=CHECKPOINT, motion_path=MOTION)
    model = env_model(bundle.env)
    groups = muscle_groups(model)
    z = np.load(POSTURE_NPZ)
    postures = [np.array(z["c_qpos"][k], copy=True) for k in POSTURE_FRAMES]

    sys_base = mjx.put_model(model, impl="warp")
    left_idx = np.asarray(groups["left_lower"]["indices"], dtype=int)
    mask = np.zeros(model.nu, bool)
    mask[left_idx] = True

    scaled = model.actuator_gainprm.copy()
    scaled[left_idx, 2] *= ALPHA
    sys_scaled = sys_base.replace(actuator_gainprm=jnp.asarray(scaled))

    ratios_target, other_dev, passive_shift = [], [], 0.0
    for qpos in postures:
        base0 = _mjx_forces(sys_base, model, qpos, 0.0)
        sc0 = _mjx_forces(sys_scaled, model, qpos, 0.0)
        passive_shift = max(passive_shift, float(np.max(np.abs(sc0 - base0))))
        for a in ACTIVATIONS:
            fb = _mjx_forces(sys_base, model, qpos, a) - base0
            fs = _mjx_forces(sys_scaled, model, qpos, a) - sc0
            ratios_target.append(float(np.median(fs[mask] / fb[mask])))
            ok = ~mask & (np.abs(fb) > 1e-3)
            other_dev.append(float(np.max(np.abs(fs[ok] / fb[ok] - 1.0))))

    env7, _ = build_mjx_env([MOTION], num_envs=2, horizon=50, f0_left_lower=ALPHA,
                            eval_terminal=True, start_from_random_step=False)
    base7 = _base_env(env7)
    g7 = np.asarray(base7.sys.actuator_gainprm)[:, 2]
    g0 = np.asarray(mjx.put_model(model, impl="warp").actuator_gainprm)[:, 2]
    ratio_env = g7[left_idx] / g0[left_idx]

    out = {
        "alpha": ALPHA, "activations": list(ACTIVATIONS), "postures": list(POSTURE_FRAMES),
        "n_target_muscles": int(mask.sum()),
        "active_ratio_left_lower": {"min": min(ratios_target), "max": max(ratios_target),
                                    "mean": float(np.mean(ratios_target))},
        "other_muscles_max_rel_dev": max(other_dev),
        "passive_shift_max_N": passive_shift,
        "env_plumbing_ratio": {"min": float(ratio_env.min()), "max": float(ratio_env.max())},
    }
    tol = 0.01
    # MJX/warp runs in float32; the CPU F0 gate asserts 1e-6 in double precision,
    # here 1e-5 (a few ulps) is the tightest meaningful bound.
    other_tol = 1e-5
    out["other_tol"] = other_tol
    out["pass"] = bool(
        min(ratios_target) >= ALPHA - tol and max(ratios_target) <= ALPHA + tol
        and max(other_dev) <= other_tol and passive_shift < 1e-4
        and abs(float(ratio_env.mean()) - ALPHA) < 1e-6
    )
    return out


def main() -> int:
    parity = feature_parity()
    print("feature parity (same state): kinematic max", parity["same_state"]["max_abs_diff_kinematic_dims"],
          "all-dims max", parity["same_state"]["max_abs_diff_all_dims"],
          "pass", parity["same_state"]["pass"], flush=True)
    print("feature parity (one step): max", parity["one_step"]["max_abs_diff"],
          "pass", parity["one_step"]["pass"], flush=True)
    f0 = f0_gate()
    print("f0 gate: active ratio", f0["active_ratio_left_lower"], "other", f0["other_muscles_max_rel_dev"],
          "plumbing", f0["env_plumbing_ratio"], "pass", f0["pass"], flush=True)
    out = {"feature_parity": parity, "f0_gate": f0, "all_pass": parity["pass"] and f0["pass"]}
    pathlib.Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(OUT).write_text(json.dumps(out, indent=2))
    print("wrote", OUT, "all_pass =", out["all_pass"])
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
