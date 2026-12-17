#!/usr/bin/env python3
"""Single-episode, no-reset acceptance rollout for the MuscleMimic MyoFullBody policy.

Each seed produces one independent rollout that starts once at a fixed reference
frame and is *never* reset inside the episode. The script records, per control
step, the full MuJoCo state needed to audit that the motion is produced by the
policy's muscle commands through MuJoCo dynamics.

Run (see README for the environment):

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/eval_walk.py \
        --checkpoint artifacts/checkpoints/checkpoint_12500 \
        --motion_path KIT/314/walking_medium09_poses \
        --mode stochastic --seeds 0 1 2 \
        --out_dir runs/C_acceptance
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from _env_builder import (
    build_eval_bundle,
    env_data,
    env_model,
    quat_to_tilt_deg,
    scale_muscle_f0,
    scale_muscle_groups,
)

# ---------------------------------------------------------------------------
# success thresholds (frozen for this baseline study)
# ---------------------------------------------------------------------------
SUCCESS_SECONDS = 10.0
MIN_FORWARD_SPEED = 0.6  # m/s
MAX_LATERAL_OFFSET = 0.35  # m
MAX_TILT_DEG = 45.0
FALL_HEIGHT = 0.6  # m, matches env.root_height_healthy_range[0]
FALL_TILT_DEG = 60.0

REASONS = (
    "time_limit_success",
    "clip_end_success",
    "physical_fall",
    "numerical_error",
    "reference_deviation",
    "reset_or_state_override",
    "other",
)
SUCCESS_REASONS = ("time_limit_success", "clip_end_success")
TIER2_SPEED_RATIO_BAND = (0.85, 1.15)


def is_physical_fall(height_min: float, tilt_pelvis_deg: float, tilt_torso_deg: float) -> bool:
    max_tilt = max(float(tilt_pelvis_deg), float(tilt_torso_deg))
    return bool(float(height_min) < FALL_HEIGHT or max_tilt > FALL_TILT_DEG)


def classify_termination(
    *,
    reset_override: bool = False,
    numerical_error: bool = False,
    physical_fall: bool = False,
    reference_deviation: bool = False,
    clip_end: bool = False,
    done: bool = False,
    duration: float = 0.0,
    seconds: float = 8.0,
    horizon_reached: bool = False,
) -> str:
    """Map end-of-episode facts to one canonical termination reason.

    Success reasons:
    * ``time_limit_success`` -- survived the full ``seconds`` window without a
      fall / NaN / reset (the episode may also have hit the env horizon).
    * ``clip_end_success`` -- exhausted the available reference window safely
      (``ref_end == clip_len``) even though the window is shorter than
      ``seconds``.
    """
    if reset_override:
        return "reset_or_state_override"
    if numerical_error:
        return "numerical_error"
    if physical_fall:
        return "physical_fall"
    if done and reference_deviation:
        return "reference_deviation"
    if duration >= seconds - 1e-9:
        return "time_limit_success"
    if clip_end:
        return "clip_end_success"
    if done and horizon_reached:
        return "time_limit_success"
    return "other"


def wilson_interval(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (float("nan"), float("nan"))
    p = passed / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _rate_summary(passed: int, total: int) -> dict:
    if total <= 0:
        return {"passed": 0, "total": 0, "rate": None, "wilson95": None}
    lo, hi = wilson_interval(passed, total)
    return {
        "passed": int(passed),
        "total": int(total),
        "rate": passed / total,
        "wilson95": [lo, hi],
    }


def aggregate_results(results: list[dict], seconds: float | None = None) -> dict:
    """Three-tier acceptance metrics + speed tracking ratio over episodes."""
    n = len(results)
    strict_flags = []
    valid_flags = []
    non_fall = []
    speed_ratios = []
    reasons: dict[str, int] = {}
    lats = []
    for r in results:
        reason = r.get("reason", "other")
        reasons[reason] = reasons.get(reason, 0) + 1
        dur = float(r.get("duration_s", 0.0) or 0.0)
        sec = float(seconds) if seconds is not None else float(r.get("target_seconds", SUCCESS_SECONDS))
        no_fail = (
            reason not in ("physical_fall", "numerical_error", "reset_or_state_override", "reference_deviation")
            and not is_physical_fall(
                r.get("min_root_height", float("inf")),
                r.get("max_tilt_pelvis_deg", 0.0),
                r.get("max_tilt_torso_deg", 0.0),
            )
            and not r.get("physical_fall", False)
            and not r.get("numerical_error", False)
        )
        strict = bool(no_fail and dur >= sec - 1e-9)
        strict_flags.append(strict)

        avail = r.get("available_ref_window_s")
        if avail is None:
            traj_len = r.get("traj_len")
            ref_start = r.get("ref_start_step")
            dt = r.get("control_dt")
            if traj_len is not None and ref_start is not None and dt is not None:
                avail = max(float(traj_len) - 1.0 - float(ref_start), 0.0) * float(dt)
        valid_window = bool(avail is not None and float(avail) >= sec - 1e-9)
        if "valid_window" in r:
            valid_window = bool(r["valid_window"])
        valid_flags.append((valid_window, strict))
        non_fall.append(bool(no_fail and reason in SUCCESS_REASONS))

        sr = r.get("speed_ratio")
        if sr is not None:
            try:
                fsr = float(sr)
            except (TypeError, ValueError):
                fsr = float("nan")
            if math.isfinite(fsr):
                speed_ratios.append(fsr)
        lat = r.get("max_lateral_deviation")
        if lat is not None and math.isfinite(float(lat)):
            lats.append(float(lat))

    valid_passed = sum(1 for vw, st in valid_flags if vw and st)
    valid_total = sum(1 for vw, _ in valid_flags if vw)
    strict_passed = sum(strict_flags)
    nf_passed = sum(non_fall)
    lo, hi = TIER2_SPEED_RATIO_BAND
    tier2_pass = sum(1 for x in speed_ratios if lo <= x <= hi)
    sr_sorted = sorted(speed_ratios)

    agg = {
        "n_episodes": n,
        "strict_full_horizon": _rate_summary(strict_passed, n),
        "valid_window_rate": _rate_summary(valid_passed, valid_total),
        "non_fall_complete": _rate_summary(nf_passed, n),
        "n_strict_full_horizon": int(strict_passed),
        "strict_full_horizon_rate": (strict_passed / n) if n else None,
        "n_valid_window_starts": int(valid_total),
        "valid_window_rate_value": (valid_passed / valid_total) if valid_total else None,
        "n_non_fall_complete": int(nf_passed),
        "non_fall_complete_rate": (nf_passed / n) if n else None,
        "by_reason": reasons,
        "speed_ratio": {
            "n": len(speed_ratios),
            "mean": (sum(speed_ratios) / len(speed_ratios)) if speed_ratios else None,
            "median": (sr_sorted[len(sr_sorted) // 2] if sr_sorted and len(sr_sorted) % 2
                       else (0.5 * (sr_sorted[len(sr_sorted) // 2 - 1] + sr_sorted[len(sr_sorted) // 2])
                             if sr_sorted else None)),
            "min": sr_sorted[0] if sr_sorted else None,
            "max": sr_sorted[-1] if sr_sorted else None,
            "tier2_band": list(TIER2_SPEED_RATIO_BAND),
            "tier2_pass_count": int(tier2_pass),
            "tier2_pass_rate": (tier2_pass / len(speed_ratios)) if speed_ratios else None,
        },
        "max_lateral_deviation": {
            "n": len(lats),
            "mean": (sum(lats) / len(lats)) if lats else None,
            "max": max(lats) if lats else None,
        },
    }
    return agg


# ---------------------------------------------------------------------------
# roll-out
# ---------------------------------------------------------------------------
def make_policy_fn(agent_conf, deterministic: bool, noise_scale: float = 1.0):
    """Policy callable.

    For the upstream Gaussian distribution, ``noise_scale`` scales the
    exploration standard deviation in action space:

        u_t = mu(s_t) + noise_scale * sigma(s_t) * eps_t

    so ``noise_scale=0`` is the deterministic policy (mu) and 1.0 is the policy
    the PPO update samples from.  A value below 1 asks whether the stochastic
    behaviour the arms rely on needs the full exploration noise to keep the
    stance foot loaded (e.g. because ``clip(u, -1, 1)`` is what re-centres the
    action when the distribution is outside the control range).

    For ``SquashedNormal01`` the noise is applied in the *latent* space before
    the squash map, matching the training distribution:

        a_t = (tanh(mu(s_t) + noise_scale * sigma(s_t) * eps_t) + 1) / 2

    and the deterministic policy calls ``pi.mode()``.  Adding Gaussian noise
    after the squash would be wrong (it would leave the training distribution
    and could exceed (0, 1)).
    """
    def _act(ts, obs, rng):
        obs_b = jnp.atleast_2d(obs)
        y, updates = agent_conf.network.apply(
            {"params": ts.params, "run_stats": ts.run_stats}, obs_b, mutable=["run_stats"]
        )
        pi, _ = y
        if hasattr(pi, "sample_with_noise_scale"):
            if deterministic:
                a = pi.mode()
            else:
                a = pi.sample_with_noise_scale(rng, float(noise_scale))
        elif noise_scale == 1.0 or deterministic:
            a = pi.mode() if deterministic else pi.sample(seed=rng)
        else:
            noise = jax.random.normal(rng, shape=pi.mean().shape, dtype=pi.mean().dtype)
            a = pi.mean() + noise_scale * pi.stddev() * noise
        if hasattr(a, "ndim") and a.ndim > 1 and a.shape[0] == 1:
            a = a[0]
        return a, ts.replace(run_stats=updates["run_stats"])

    return jax.jit(_act)


def foot_geom_sets(model):
    """Map each foot side to the geom ids that can contact the ground."""
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(model.nbody)]
    sets = {"left": set(), "right": set()}
    for gid in range(model.ngeom):
        bname = body_names[model.geom_bodyid[gid]].lower()
        if not any(k in bname for k in ("calcn", "toes", "talus")):
            continue
        if bname.endswith("_l") or "left" in bname:
            sets["left"].add(gid)
        elif bname.endswith("_r") or "right" in bname:
            sets["right"].add(gid)
    return sets


def foot_body_ids(model, side: str):
    ids = {}
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
        low = name.lower()
        if side == "left" and (low in ("calcn_l", "toes_l", "talus_l")):
            ids[low] = i
        if side == "right" and (low in ("calcn_r", "toes_r", "talus_r")):
            ids[low] = i
    return ids


def contact_state(model, data, geom_sets, force_threshold=20.0):
    """Per-side normal force, contact flag and true contact-point slip speed.

    Slip is the tangential velocity of the material point of the foot geom that
    is currently in contact (v_body + omega x r), not the velocity of the foot
    body origin, so heel-toe roll during stance is not counted as slipping.
    """
    out = {
        "left": 0.0,
        "right": 0.0,
        "left_n": 0,
        "right_n": 0,
        "left_slip": 0.0,
        "right_slip": 0.0,
    }
    fbuf = np.zeros(6, dtype=float)
    vbuf = np.zeros(6, dtype=float)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        side = None
        foot_geom = None
        if g1 in geom_sets["left"]:
            side, foot_geom = "left", g1
        elif g2 in geom_sets["left"]:
            side, foot_geom = "left", g2
        elif g1 in geom_sets["right"]:
            side, foot_geom = "right", g1
        elif g2 in geom_sets["right"]:
            side, foot_geom = "right", g2
        if side is None:
            continue
        mujoco.mj_contactForce(model, data, i, fbuf)
        normal = abs(float(fbuf[0]))
        out[side] += normal
        out[f"{side}_n"] += 1

        body_id = int(model.geom_bodyid[foot_geom])
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, vbuf, 0)
        omega = vbuf[:3]
        v_lin = vbuf[3:]
        r = np.asarray(c.pos) - np.asarray(data.xpos[body_id])
        v_point = v_lin + np.cross(omega, r)
        n = np.asarray(c.frame[:3])
        v_tan = v_point - n * float(np.dot(v_point, n))
        speed = float(np.linalg.norm(v_tan))
        out[f"{side}_slip"] = max(out[f"{side}_slip"], speed)
    out["left_on"] = out["left"] > force_threshold
    out["right_on"] = out["right"] > force_threshold
    return out


def reference_frame(env, np_backend=np):
    """Current reference frame (qpos, site_xpos) and its index."""
    carry = env._additional_carry
    ref = env.th.get_current_traj_data(carry, np_backend)
    ts = carry.traj_state
    return ref, int(ts.subtraj_step_no), int(ts.traj_no)


class TerminationProbe:
    """Re-evaluate the env terminal handler after a `done` to name the trigger."""

    def __init__(self, env):
        self.env = env
        self.handler = getattr(env, "_terminal_state_handler", None)

    def checks(self, obs, info):
        env = self.env
        handler = self.handler
        data = env_data(env)
        carry = env._additional_carry
        out = {}
        for name, meth in (
            ("mean_site_deviation", "_check_mean_site_deviation"),
            ("root_deviation", "_check_root_deviation"),
            ("root_orientation", "_check_root_orientation"),
        ):
            fn = getattr(handler, meth, None)
            if fn is None:
                continue
            try:
                out[name] = bool(np.asarray(fn(env, data, carry, np)).item())
            except Exception as exc:  # pragma: no cover - defensive
                out[name] = f"error: {exc}"
        # height check lives in HeightBasedTerminalStateHandler
        if hasattr(handler, "root_height_range") and hasattr(handler, "root_free_joint_xml_ind"):
            try:
                h = float(data.qpos[handler.root_free_joint_xml_ind][2])
                lo, hi = handler.root_height_range
                out["root_height"] = h
                out["height_violation"] = bool(h < lo or h > hi)
            except Exception as exc:  # pragma: no cover
                out["height_violation"] = f"error: {exc}"
        return out


def rollout(
    checkpoint: str,
    motion_path: str,
    mode: str,
    seed: int,
    out_dir: Path,
    seconds: float = SUCCESS_SECONDS,
    start_step: int = 0,
    record_video: bool = False,
    video_every: int = 5,
    strict_termination: bool = False,
    horizon: int | None = None,
    perturb: float = 0.0,
    perturb_seed: int = 0,
    f0_left: float = 1.0,
    f0_right: float = 1.0,
    f0_left_upper: float = 1.0,
    f0_left_lower: float = 1.0,
    f0_right_upper: float = 1.0,
    f0_right_lower: float = 1.0,
    noise_scale: float = 1.0,
    residual_head: str | None = None,
    min_speed: float = MIN_FORWARD_SPEED,
) -> dict:
    deterministic = mode == "deterministic"
    t_build = time.time()
    bundle = build_eval_bundle(
        checkpoint_path=checkpoint,
        motion_path=motion_path,
        start_step=start_step,
        traj_index=0,
        strict_termination=strict_termination,
        horizon=horizon,
    )
    env = bundle.env
    model = env_model(env)

    # Apply F0 scaling.  Each rollout builds a fresh MjModel (no cross-run
    # accumulation).  The legacy --f0_left/--f0_right scales the whole '_l'/'_r'
    # set (torso+leg); the region args scale specific anatomical groups.  Do not
    # combine both mechanisms on the same side in one run (they compose).
    f0_info: dict = {}
    if f0_left != 1.0 or f0_right != 1.0:
        f0_info.update(scale_muscle_f0(model, left=f0_left, right=f0_right))
    region_scales = {
        "left_upper": f0_left_upper,
        "left_lower": f0_left_lower,
        "right_upper": f0_right_upper,
        "right_lower": f0_right_lower,
    }
    if any(v != 1.0 for v in region_scales.values()):
        f0_info.update(scale_muscle_groups(model, **{k: v for k, v in region_scales.items() if v != 1.0}))
    data = env_data(env)
    policy_fn = make_policy_fn(bundle.agent_conf, deterministic, noise_scale)

    # Optional phase-C2 residual head: u = clip(u_base + clip(mu(phi), +-beta), -1, 1)
    res = None
    if residual_head:
        from residual_policy import (BETA_RES, apply_residual, feature_indices, features,
                                     load_head, normalise, residual_mean, scatter_residual)
        _p, _n, _beta, _active = load_head(residual_head)
        res = {
            "params": {k: jnp.asarray(v) for k, v in _p.items()},
            "norm": _n,
            "beta": _beta,
            "active": np.asarray(_active, int),
            "nu": int(model.nu),
            "idx": feature_indices(model),
            "mean": jax.jit(lambda p, phi, b: residual_mean(p, phi, b)),
            "apply": jax.jit(lambda u, d, b: apply_residual(u, d, b)),
            "n": 0, "rms_sum": 0.0, "sat": 0, "absmax": 0.0,
        }
    probe = TerminationProbe(env)
    geom_sets = foot_geom_sets(model)
    if not geom_sets["left"] or not geom_sets["right"]:
        raise RuntimeError(f"could not identify foot geoms: {geom_sets}")

    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    pelvis_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pelvis_mimic")
    torso_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "upper_body_mimic")
    if pelvis_site < 0 or torso_site < 0:
        raise RuntimeError("pelvis_mimic / upper_body_mimic sites not found")
    left_foot_ids = foot_body_ids(model, "left")
    right_foot_ids = foot_body_ids(model, "right")
    if not left_foot_ids or not right_foot_ids:
        raise RuntimeError("could not find foot bodies")
    left_foot_track = next(iter(left_foot_ids.values()))
    right_foot_track = next(iter(right_foot_ids.values()))

    # ------------------------------------------------------------------
    # reset once (this is the only reset of the episode)
    # ------------------------------------------------------------------
    reset_count = 0
    obs = env.reset()
    reset_count += 1
    reset_time = float(data.time)

    perturb_info = None
    if perturb > 0.0:
        # Small initial-state perturbation applied ONCE, immediately after the
        # trajectory-based reset. Joints get N(0, perturb) rad / (rad/s); the
        # free root is left untouched so the episode still starts on the
        # reference. The policy must recover on its own.
        prng = np.random.default_rng(perturb_seed)
        nq_j = model.nq - 7
        qpos_j = data.qpos[7:].copy()
        qvel_j = data.qvel[6:].copy()
        data.qpos[7:] = qpos_j + prng.normal(0.0, perturb, size=nq_j)
        data.qvel[6:] = qvel_j + prng.normal(0.0, perturb, size=qvel_j.size)
        mujoco.mj_forward(model, data)
        obs = env._create_observation(model, data, env._additional_carry)[0]
        perturb_info = {
            "sigma_rad": perturb,
            "seed": perturb_seed,
            "max_abs_qpos_delta": float(np.max(np.abs(data.qpos[7:] - qpos_j))),
            "max_abs_qvel_delta": float(np.max(np.abs(data.qvel[6:] - qvel_j))),
        }
    reset_qpos = np.array(data.qpos, copy=True)
    ref0, start_subtraj_step, traj_no = reference_frame(env)
    ref_qpos0 = np.array(ref0.qpos, copy=True)
    traj_len = int(env.th.len_trajectory(traj_no))

    # forward axis = direction of the reference pelvis displacement over the
    # currently available clip, expressed in the initial root frame.
    motion_file = str(getattr(env.th, "traj_path", "") or "")
    split = np.asarray(env.th.traj.data.split_points)
    ref_all_qpos = np.asarray(env.th.traj.data.qpos)[int(split[traj_no]) : int(split[traj_no + 1])]
    ref_root_xy = ref_all_qpos[:, :2]
    d = ref_root_xy[min(len(ref_root_xy) - 1, start_step + 200)] - ref_root_xy[start_step]
    if np.linalg.norm(d) < 1e-6:
        d = ref_root_xy[-1] - ref_root_xy[start_step]
    forward = d / max(np.linalg.norm(d), 1e-9)
    lateral_axis = np.array([-forward[1], forward[0]])

    rng = jax.random.key(seed)
    train_state = bundle.agent_state.train_state

    steps = []
    terminated = False
    done = False
    info = {}
    reason = "other"
    failure_detail = ""
    numeric_anomaly = False
    reset_override = False
    fall_detected = False
    tilt_max_pelvis = 0.0
    tilt_max_torso = 0.0
    height_min = float("inf")
    ref_phase = 0.0

    prev_time = float(data.time)
    prev_qpos = reset_qpos.copy()
    prev_ref_step = start_subtraj_step
    mapper = getattr(getattr(env, "_goal", None), "_site_mapper", None)
    if mapper is not None and mapper.requires_mapping:
        ref_pelvis_idx = int(mapper.model_ids_to_traj_indices([pelvis_site])[0])
        ref_torso_idx = int(mapper.model_ids_to_traj_indices([torso_site])[0])
    else:
        ref_pelvis_idx, ref_torso_idx = pelvis_site, torso_site
    track_id = {"left": left_foot_track, "right": right_foot_track}
    track_name = {"left": next(iter(left_foot_ids)), "right": next(iter(right_foot_ids))}
    prev_foot_pos = {s: {} for s in ("left", "right")}
    for s in ("left", "right"):
        prev_foot_pos[s][track_name[s]] = np.array(data.xpos[track_id[s]], copy=True)

    slip = {"left": 0.0, "right": 0.0}
    contact_time = {"left": 0.0, "right": 0.0}
    contact_onsets = {"left": 0, "right": 0}
    prev_on = {"left": False, "right": False}
    double_support_steps = 0
    n_steps = 0

    video_frames = []
    if record_video:
        renderer = mujoco.Renderer(model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = 1
        cam.distance = 3.6
        cam.azimuth = 135.0
        cam.elevation = -12.0
    else:
        renderer = None
        cam = None

    cur_ref_qpos = np.array(ref_qpos0, copy=True)
    timeout_steps = int(round(seconds / float(env.dt))) + 1
    t0 = time.time()
    while n_steps <= timeout_steps:
        rng, _rng = jax.random.split(rng)
        action, train_state = policy_fn(train_state, obs, _rng)
        action = jnp.atleast_2d(action)
        if res is not None:
            phi = features(model, data, res["idx"],
                      ref_knee_r=float(cur_ref_qpos[res["idx"]["knee_r"]]),
                      ref_knee_l=float(cur_ref_qpos[res["idx"]["knee_l"]]),
                      alpha_f0=f0_left_lower)
            if res["norm"]:
                phi = normalise(phi, res["norm"]["norm_mean"], res["norm"]["norm_var"])
            mu_res = np.asarray(res["mean"](res["params"], jnp.asarray(phi)[None], res["beta"]))[0]
            res["n"] += 1
            res["rms_sum"] += float(np.sqrt(np.mean(mu_res ** 2)))
            res["sat"] += int(np.mean(np.abs(mu_res) > 0.99 * res["beta"]) > 0.0)
            res["absmax"] = max(res["absmax"], float(np.max(np.abs(mu_res))))
            delta_full = scatter_residual(mu_res, res["active"], res["nu"])
            action = res["apply"](action[0], jnp.asarray(delta_full), res["beta"])[None]
        obs, reward, absorbing, done, info = env.step(action)
        n_steps += 1

        t = float(data.time)
        qpos = np.array(data.qpos, copy=True)
        qvel = np.array(data.qvel, copy=True)
        ctrl = np.array(data.ctrl, copy=True)
        act = np.array(data.act, copy=True) if data.act.size else np.zeros(0)
        aforce = np.array(data.actuator_force, copy=True)
        cs = contact_state(model, data, geom_sets)
        qfrc_applied_max = float(np.max(np.abs(data.qfrc_applied))) if data.qfrc_applied.size else 0.0
        xfrc_applied_max = float(np.max(np.abs(data.xfrc_applied))) if data.xfrc_applied.size else 0.0

        # root / torso orientation
        root_pos = qpos[:3].copy()
        root_quat = qpos[3:7].copy()
        tilt_pelvis = quat_to_tilt_deg(root_quat)
        trunk_vec = data.site_xpos[torso_site] - data.site_xpos[pelvis_site]
        trunk_norm = float(np.linalg.norm(trunk_vec))
        tilt_torso = (
            float(np.degrees(np.arccos(np.clip(trunk_vec[2] / trunk_norm, -1.0, 1.0))))
            if trunk_norm > 1e-9
            else float("nan")
        )
        tilt_max_pelvis = max(tilt_max_pelvis, tilt_pelvis)
        tilt_max_torso = max(tilt_max_torso, tilt_torso)
        height_min = min(height_min, float(root_pos[2]))

        ref, ref_step, ref_traj = reference_frame(env)
        cur_ref_qpos = np.array(ref.qpos, copy=True)
        ref_phase = ref_step / max(traj_len - 1, 1)
        rt = ref.site_xpos[ref_torso_idx] - ref.site_xpos[ref_pelvis_idx]
        rtn = float(np.linalg.norm(rt))
        ref_trunk_tilt = (
            float(np.degrees(np.arccos(np.clip(rt[2] / rtn, -1.0, 1.0)))) if rtn > 1e-9 else float("nan")
        )

        # per-foot kinematics
        foot_info = {}
        for side in ("left", "right"):
            name = track_name[side]
            bid = track_id[side]
            pos = np.array(data.xpos[bid], copy=True)
            dt = t - prev_time
            vel = (pos - prev_foot_pos[side][name]) / dt if dt > 0 else np.zeros(3)
            prev_foot_pos[side][name] = pos
            foot_info[side] = {"pos": pos, "speed": float(np.linalg.norm(vel[:2]))}
            if cs[f"{side}_on"]:
                contact_time[side] += dt
                slip[side] += cs[f"{side}_slip"] * dt
                if not prev_on[side]:
                    contact_onsets[side] += 1
        if cs["left_on"] and cs["right_on"]:
            double_support_steps += 1
        prev_on = {"left": cs["left_on"], "right": cs["right_on"]}

        # sanity / implicit reset detection
        if t <= prev_time:
            reset_override = True
        if ref_step < prev_ref_step:
            reset_override = True
        if abs(t - prev_time - env.dt) > 1e-6:
            reset_override = True
        if n_steps > 2 and np.array_equal(qpos, reset_qpos):
            reset_override = True
        prev_time, prev_ref_step = t, ref_step

        bad = not (
            np.all(np.isfinite(qpos))
            and np.all(np.isfinite(qvel))
            and np.all(np.isfinite(ctrl))
            and np.isfinite(reward)
        )
        if bad:
            numeric_anomaly = True

        steps.append(
            {
                "step": n_steps - 1,
                "time": t,
                "qpos": qpos,
                "qvel": qvel,
                "ctrl": ctrl,
                "act": act,
                "actuator_force": aforce,
                "root_pos": root_pos,
                "root_quat": root_quat,
                "tilt_pelvis_deg": tilt_pelvis,
                "tilt_torso_deg": tilt_torso,
                "reward": float(reward),
                "ref_step": ref_step,
                "ref_phase": ref_phase,
                "ref_qpos": np.array(ref.qpos, copy=True),
                "ref_site_xpos": np.array(ref.site_xpos, copy=True),
                "contact_left_force": cs["left"],
                "contact_right_force": cs["right"],
                "contact_left": cs["left_on"],
                "contact_right": cs["right_on"],
                "foot_left_speed": foot_info["left"]["speed"],
                "foot_right_speed": foot_info["right"]["speed"],
                "foot_slip_speed_left": cs["left_slip"],
                "foot_slip_speed_right": cs["right_slip"],
                "qfrc_applied_max": qfrc_applied_max,
                "xfrc_applied_max": xfrc_applied_max,
                "ref_trunk_tilt_deg": ref_trunk_tilt,        
                "absorbing": bool(np.asarray(absorbing).item()),
                "done": bool(done),
            }
        )

        if record_video and (n_steps % video_every == 0):
            renderer.update_scene(data, camera=cam)
            video_frames.append((renderer.render().copy(), t - reset_time, n_steps - 1, tilt_pelvis, tilt_torso))

        if bad or reset_override:
            break
        if done:
            terminated = True
            break
        if t - reset_time >= seconds:
            break

    # ------------------------------------------------------------------
    # classify how the episode ended
    # ------------------------------------------------------------------
    duration = float(steps[-1]["time"] - reset_time) if steps else 0.0
    ref, ref_step, _ = reference_frame(env)
    ref_end_step = int(ref_step)
    clip_end = bool(ref_end_step >= traj_len - 1)
    handler_checks = probe.checks(obs, info) if done else {}

    horizon_reached = bool(horizon is not None and n_steps >= int(horizon)) or bool(
        env.info.horizon is not None and n_steps >= int(env.info.horizon)
    )
    physical_fall = is_physical_fall(height_min, tilt_max_pelvis, tilt_max_torso)
    reference_deviation = bool(done and (
        handler_checks.get("mean_site_deviation") is True
        or handler_checks.get("root_deviation") is True
        or handler_checks.get("root_orientation") is True
        or handler_checks.get("height_violation") is True
    ))
    reason = classify_termination(
        reset_override=reset_override,
        numerical_error=numeric_anomaly,
        physical_fall=physical_fall,
        reference_deviation=reference_deviation,
        clip_end=clip_end,
        done=done,
        duration=duration,
        seconds=seconds,
        horizon_reached=horizon_reached,
    )

    # ------------------------------------------------------------------
    # metrics
    # ------------------------------------------------------------------
    root_xy = np.array([s["root_pos"][:2] for s in steps]) if steps else np.zeros((0, 2))
    ref_xy = np.array([s["ref_qpos"][:2] for s in steps]) if steps else np.zeros((0, 2))
    disp_total = root_xy[-1] - root_xy[0] if len(root_xy) else np.zeros(2)
    net_speed = float(np.linalg.norm(disp_total) / duration) if duration > 0 else 0.0
    # speed projected on the instantaneous reference heading (handles turns)
    forward_dist = 0.0
    ref_forward_dist = 0.0
    lateral_cum = 0.0
    lateral_max = 0.0
    lateral_from_ref_max = 0.0
    cross_track_max = 0.0
    prev_heading = forward
    for i in range(1, len(root_xy)):
        dref = ref_xy[i] - ref_xy[i - 1]
        if np.linalg.norm(dref) > 1e-6:
            prev_heading = dref / np.linalg.norm(dref)
        dstep = root_xy[i] - root_xy[i - 1]
        forward_dist += float(np.dot(dstep, prev_heading))
        ref_forward_dist += float(np.dot(dref, prev_heading))
        lateral_cum += float(np.dot(dstep, np.array([-prev_heading[1], prev_heading[0]])))
        lateral_max = max(lateral_max, abs(lateral_cum))
        # Rotation-invariant cross-track error: the policy-reference offset
        # projected on the *instantaneous* reference normal.
        rel_i = root_xy[i] - ref_xy[i]
        cross_track_max = max(cross_track_max, abs(float(np.dot(rel_i, np.array([-prev_heading[1], prev_heading[0]])))))
    # Heading error, computed on a 0.5 s window with a PCA direction and gated
    # by speed. Per-step displacement at 100 Hz is ~8 mm, so the instantaneous
    # direction is dominated by lateral sway and is undefined when the body is
    # nearly stationary; using it produced spurious 180 deg samples.
    HEAD_W = 50  # 0.5 s at 100 Hz

    def _windowed_heading(xy: np.ndarray) -> np.ndarray:
        out = np.full(len(xy), np.nan)
        for i in range(len(xy)):
            a = max(0, i - HEAD_W // 2)
            b = min(len(xy), i + HEAD_W // 2 + 1)
            seg = xy[a:b] - xy[a:b].mean(0)
            if len(seg) < 3 or np.linalg.norm(seg[-1] - seg[0]) < 1e-3:
                continue
            _, _, vt = np.linalg.svd(seg, full_matrices=False)
            v = vt[0]
            if np.dot(v, xy[b - 1] - xy[a]) < 0:
                v = -v
            out[i] = np.degrees(np.arctan2(v[1], v[0]))
        return out

    def _windowed_speed(xy: np.ndarray) -> np.ndarray:
        if len(xy) < 2:
            return np.zeros(len(xy))
        sp = np.concatenate([[0.0], np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt])
        k = np.ones(HEAD_W) / HEAD_W
        return np.convolve(sp, k, mode="same")

    heading_err = []
    n_low_speed_frames = 0
    if len(root_xy) > HEAD_W:
        hp_w = _windowed_heading(root_xy)
        hr_w = _windowed_heading(ref_xy)
        vp_w = _windowed_speed(root_xy)
        vr_w = _windowed_speed(ref_xy)
        for i in range(len(root_xy)):
            if vp_w[i] < 0.2 or vr_w[i] < 0.2:
                n_low_speed_frames += 1
                continue
            if not (np.isfinite(hp_w[i]) and np.isfinite(hr_w[i])):
                continue
            heading_err.append(abs(float((hp_w[i] - hr_w[i] + 180.0) % 360.0 - 180.0)))
    max_heading_err = max(heading_err) if heading_err else 0.0
    mean_heading_err = float(np.mean(heading_err)) if heading_err else 0.0
    net_heading_err = float(
        abs(
            np.degrees(
                (
                    np.arctan2(*(root_xy[-1] - root_xy[0])[::-1])
                    - np.arctan2(*(ref_xy[-1] - ref_xy[0])[::-1])
                    + np.pi
                )
                % (2 * np.pi)
                - np.pi
            )
        )
    ) if len(root_xy) > 1 else 0.0

    rel = root_xy - ref_xy
    for i in range(len(rel)):
        lateral_from_ref_max = max(lateral_from_ref_max, abs(float(np.dot(rel[i], lateral_axis))))
    # The initial-frame projection is NOT rotation invariant: on a turning clip a
    # perfectly tracked 180 degree turn shows a large value. It is kept only as a
    # straight-line diagnostic; the criterion uses rotation-invariant quantities.
    lateral_dev = max(lateral_max, cross_track_max)
    avg_forward_speed = forward_dist / duration if duration > 0 else 0.0
    ref_forward_speed = ref_forward_dist / duration if duration > 0 else 0.0
    if ref_forward_speed > 1e-6:
        speed_ratio = float(avg_forward_speed / ref_forward_speed)
    else:
        speed_ratio = float("nan")
    tier2_speed_ok = bool(math.isfinite(speed_ratio)
                          and TIER2_SPEED_RATIO_BAND[0] <= speed_ratio <= TIER2_SPEED_RATIO_BAND[1])
    clip_len_s = max(int(traj_len) - 1, 0) * float(env.dt)
    available_ref_window_s = max(int(traj_len) - 1 - int(start_subtraj_step), 0) * float(env.dt)
    valid_window = bool(available_ref_window_s >= seconds - 1e-9)
    window_target_s = min(float(seconds), float(available_ref_window_s)) if available_ref_window_s > 0 else float(seconds)

    ctrl_abs = np.array([np.abs(s["ctrl"]).mean() for s in steps]) if steps else np.zeros(0)
    act_mean = float(np.mean([s["act"].mean() for s in steps])) if steps else 0.0
    act_abs_mean = float(np.mean([np.abs(s["act"]).mean() for s in steps])) if steps else 0.0
    # per-muscle, per-step saturation: the fraction of (step, actuator) pairs with
    # |ctrl| > 0.99.  Comparing the *mean* |ctrl| of a step against 0.99 (the old
    # definition) can never fire, because that mean is ~0.85.
    ctrl_matrix = np.stack([np.asarray(s["ctrl"], float) for s in steps]) if steps else np.zeros((0, 1))
    sat_frac = float((np.abs(ctrl_matrix) > 0.99).mean()) if steps else 0.0
    # Per-actuator boundary statistics on the physiological muscle interval [0, 1].
    if steps:
        ctrl_lower = ctrl_matrix <= 0.01
        ctrl_upper = ctrl_matrix >= 0.99
        muscle_lower_bound_fraction = float(ctrl_lower.mean())
        muscle_upper_bound_fraction = float(ctrl_upper.mean())
        muscle_boundary_fraction = float((ctrl_lower | ctrl_upper).mean())
        ctrl_out_of_01_fraction = float(((ctrl_matrix < 0.0) | (ctrl_matrix > 1.0)).mean())
    else:
        muscle_lower_bound_fraction = 0.0
        muscle_upper_bound_fraction = 0.0
        muscle_boundary_fraction = 0.0
        ctrl_out_of_01_fraction = 0.0

    qfrc_applied_max = max((s["qfrc_applied_max"] for s in steps), default=0.0)
    xfrc_applied_max = max((s["xfrc_applied_max"] for s in steps), default=0.0)
    ref_trunk_tilt_max = max((s["ref_trunk_tilt_deg"] for s in steps if np.isfinite(s["ref_trunk_tilt_deg"])), default=float("nan"))

    pelvis_err = (
        float(np.mean([np.linalg.norm(s["root_pos"][:2] - s["ref_qpos"][:2]) for s in steps]))
        if steps
        else 0.0
    )
    pelvis_err_max = (
        float(np.max([np.linalg.norm(s["root_pos"][:2] - s["ref_qpos"][:2]) for s in steps])) if steps else 0.0
    )

    speed_key = "avg_forward_speed_ge_0.6" if float(min_speed) == 0.6 else f"avg_forward_speed_ge_{float(min_speed):g}"
    max_tilt_deg = max(tilt_max_pelvis, tilt_max_torso)
    no_fail = (
        not physical_fall
        and not numeric_anomaly
        and not reset_override
        and not reference_deviation
    )
    strict_full_horizon = bool(no_fail and duration >= seconds - 1e-9)
    non_fall_complete = bool(no_fail and reason in SUCCESS_REASONS)
    completed_window = bool(reason in SUCCESS_REASONS and duration >= window_target_s - 1e-9)
    tilt_ok = bool(max_tilt_deg <= MAX_TILT_DEG)
    criteria = {
        "duration_ge_target": bool(duration >= seconds - 1e-9),
        "no_physical_fall": not physical_fall,
        "no_numeric_anomaly": not numeric_anomaly,
        "no_reset_or_state_override": not reset_override,
        "reference_not_ended": not clip_end,
        speed_key: bool(avg_forward_speed >= min_speed),
        "max_lateral_le_0.35": bool(lateral_dev <= MAX_LATERAL_OFFSET),
        "max_tilt_le_45": tilt_ok,
        "completed_window": completed_window,
        "tier2_speed_tracking": tier2_speed_ok,
        "strict_full_horizon": strict_full_horizon,
    }
    success = bool(completed_window and no_fail and tilt_ok and tier2_speed_ok)
    blocking = []
    if not completed_window:
        blocking.append("completed_window")
    if physical_fall:
        blocking.append("no_physical_fall")
    if numeric_anomaly:
        blocking.append("no_numeric_anomaly")
    if reset_override:
        blocking.append("no_reset_or_state_override")
    if reference_deviation:
        blocking.append("reference_deviation")
    if not tilt_ok:
        blocking.append("max_tilt_le_45")
    if not tier2_speed_ok:
        blocking.append("tier2_speed_tracking")

    # gait-window diagnostics (between the first and the last foot-contact onset)
    left_on = np.array([s["contact_left"] for s in steps])
    right_on = np.array([s["contact_right"] for s in steps])
    onset_idx = [
        i
        for i in range(1, len(steps))
        if (left_on[i] and not left_on[i - 1]) or (right_on[i] and not right_on[i - 1])
    ]
    if onset_idx:
        w0, w1 = onset_idx[0], onset_idx[-1]
        walk_steps = steps[w0 : w1 + 1]
        walk_time = walk_steps[-1]["time"] - walk_steps[0]["time"] if len(walk_steps) > 1 else 0.0
        ds = sum(1 for s in walk_steps if s["contact_left"] and s["contact_right"])
        walk_forward = 0.0
        for i in range(w0 + 1, w1 + 1):
            dref = ref_xy[i] - ref_xy[i - 1]
            h = dref / np.linalg.norm(dref) if np.linalg.norm(dref) > 1e-6 else forward
            walk_forward += float(np.dot(root_xy[i] - root_xy[i - 1], h))
        walk_window = [float(steps[w0]["time"] - reset_time), float(steps[w1]["time"] - reset_time)]
        ds_frac = ds / max(len(walk_steps), 1)
        walk_forward_speed = walk_forward / walk_time if walk_time > 0 else 0.0
    else:
        walk_window = [0.0, 0.0]
        ds_frac = 0.0
        walk_forward_speed = 0.0

    slip_per_meter = {
        k: (slip[k] / forward_dist if forward_dist > 0.2 else float("nan")) for k in ("left", "right")
    }
    completed_clip_clean = bool(
        reason in SUCCESS_REASONS
        and criteria["no_physical_fall"]
        and criteria["no_numeric_anomaly"]
        and criteria["no_reset_or_state_override"]
        and criteria["max_tilt_le_45"]
        and criteria["max_lateral_le_0.35"]
    )

    end_condition = reason
    if not success:
        failure_detail = "criteria_failed:" + ",".join(blocking)

    result = {
        "seed": seed,
        "mode": mode,
        "noise_scale": float(noise_scale),
        "checkpoint": str(checkpoint),
        "motion_path": motion_path,
        "motion_file": motion_file,
        "start_step": start_step,
        "traj_no": traj_no,
        "traj_len": traj_len,
        "control_dt": float(env.dt),
        "episode_id": 0,
        "reset_count": reset_count,
        "n_control_steps": len(steps),
        "duration_s": duration,
        "target_seconds": seconds,
        "clip_len_s": clip_len_s,
        "available_ref_window_s": available_ref_window_s,
        "window_target_s": window_target_s,
        "valid_window": valid_window,
        "reset_time": reset_time,
        "reason": reason,
        "end_condition": end_condition,
        "survived_full_window": bool(duration >= seconds - 1e-9),
        "strict_full_horizon": strict_full_horizon,
        "non_fall_complete": non_fall_complete,
        "physical_fall": bool(physical_fall),
        "numerical_error": bool(numeric_anomaly),
        "reference_deviation": bool(reference_deviation),
        "success": bool(success),
        "failure_detail": failure_detail,
        "criteria": criteria,
        "blocking_criteria": blocking,
        "clip_completed_without_failure": bool(completed_clip_clean),
        "walking_window_s": walk_window,
        "double_support_fraction_walking": ds_frac,
        "walking_window_forward_speed": walk_forward_speed,
        "slip_per_meter": slip_per_meter,
        "handler_checks_at_end": handler_checks,
        "clip_ended": clip_end,
        "perturbation": perturb_info,
        "horizon": int(env.info.horizon),
        "horizon_reached": horizon_reached,
        "env_done": bool(done),
        "avg_forward_speed": avg_forward_speed,
        "ref_forward_speed": ref_forward_speed,
        "speed_ratio": speed_ratio if math.isfinite(speed_ratio) else None,
        "tier2_speed_ok": tier2_speed_ok,
        "net_speed": net_speed,
        "forward_distance": forward_dist,
        "max_lateral_offset": lateral_max,
        "max_lateral_from_reference_initial_frame": lateral_from_ref_max,
        "max_cross_track_from_reference": cross_track_max,
        "max_lateral_deviation": lateral_dev,
        "max_heading_error_deg": max_heading_err,
        "mean_heading_error_deg": mean_heading_err,
        "net_heading_error_deg": net_heading_err,
        "heading_low_speed_frames": int(n_low_speed_frames),
        "max_tilt_pelvis_deg": tilt_max_pelvis,
        "max_tilt_torso_deg": tilt_max_torso,
        "min_root_height": height_min,
        "mean_ctrl_abs": float(ctrl_abs.mean()) if len(ctrl_abs) else 0.0,
        "ctrl_saturation_fraction": sat_frac,
        "muscle_lower_bound_fraction": muscle_lower_bound_fraction,
        "muscle_upper_bound_fraction": muscle_upper_bound_fraction,
        "muscle_boundary_fraction": muscle_boundary_fraction,
        "ctrl_out_of_01_fraction": ctrl_out_of_01_fraction,
        "min_speed_threshold": float(min_speed),
        "mean_activation": act_mean,
        "mean_abs_activation": act_abs_mean,
        "foot_slip_distance": slip,
        "foot_contact_time": contact_time,
        "foot_contact_onsets": contact_onsets,
        "double_support_fraction": double_support_steps / max(len(steps), 1),
        "qfrc_applied_max": qfrc_applied_max,
        "xfrc_applied_max": xfrc_applied_max,
        "ref_trunk_tilt_max_deg": ref_trunk_tilt_max,
        "n_foot_contact_onsets_total": int(contact_onsets["left"] + contact_onsets["right"]),
        "pelvis_xy_error_mean": pelvis_err,
        "pelvis_xy_error_max": pelvis_err_max,
        "reward_sum": float(sum(s["reward"] for s in steps)),
        "ref_start_step": start_subtraj_step,
        "ref_end_step": steps[-1]["ref_step"] if steps else start_subtraj_step,
        "ref_end_phase": float(ref_phase),
        "f0_left": f0_left,
        "f0_right": f0_right,
        "f0_left_upper": f0_left_upper,
        "f0_left_lower": f0_left_lower,
        "f0_right_upper": f0_right_upper,
        "f0_right_lower": f0_right_lower,
        "f0_scaling_info": f0_info,
        "wall_time_s": time.time() - t0,
        "build_time_s": t0 - t_build,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    if res is not None and res["n"] > 0:
        result["residual_head"] = str(residual_head)
        result["residual_beta"] = float(res["beta"])
        result["residual_rms_mean"] = res["rms_sum"] / res["n"]
        result["residual_saturation_fraction"] = res["sat"] / res["n"]
        result["residual_absmax"] = res["absmax"]

    # ------------------------------------------------------------------
    # persist
    # ------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{mode}_seed{seed}"
    (out_dir / f"{tag}.json").write_text(json.dumps(result, indent=2))

    if steps:
        np.savez_compressed(
            out_dir / f"{tag}.npz",
            time=np.array([s["time"] for s in steps]),
            qpos=np.array([s["qpos"] for s in steps]),
            qvel=np.array([s["qvel"] for s in steps]),
            ctrl=np.array([s["ctrl"] for s in steps]),
            act=np.array([s["act"] for s in steps]),
            actuator_force=np.array([s["actuator_force"] for s in steps]),
            root_pos=np.array([s["root_pos"] for s in steps]),
            root_quat=np.array([s["root_quat"] for s in steps]),
            ref_qpos=np.array([s["ref_qpos"] for s in steps]),
            ref_site_xpos=np.array([s["ref_site_xpos"] for s in steps]),
            ref_step=np.array([s["ref_step"] for s in steps]),
            contact_left_force=np.array([s["contact_left_force"] for s in steps]),
            contact_right_force=np.array([s["contact_right_force"] for s in steps]),
            contact_left=np.array([s["contact_left"] for s in steps]),
            contact_right=np.array([s["contact_right"] for s in steps]),
            foot_left_speed=np.array([s["foot_left_speed"] for s in steps]),
            foot_right_speed=np.array([s["foot_right_speed"] for s in steps]),
            foot_slip_speed_left=np.array([s["foot_slip_speed_left"] for s in steps]),
            foot_slip_speed_right=np.array([s["foot_slip_speed_right"] for s in steps]),
            tilt_pelvis_deg=np.array([s["tilt_pelvis_deg"] for s in steps]),
            tilt_torso_deg=np.array([s["tilt_torso_deg"] for s in steps]),
            reward=np.array([s["reward"] for s in steps]),
            done=np.array([s["done"] for s in steps]),
        )

    if record_video and video_frames:
        write_video(
            out_dir / f"{tag}.mp4",
            video_frames,
            fps=int(round(1.0 / (env.dt * video_every))),
            times=result,
        )

    del env, bundle, policy_fn, probe
    gc.collect()
    return result


def write_video(path: Path, frames, fps: int, times: dict) -> None:
    """Write frames whose (frame, t, step) stamps come from the logging loop."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), fps=fps, macro_block_size=1)
    try:
        for f, t, step, tilt_p, tilt_t in frames:
            img = Image.fromarray(f)
            draw = ImageDraw.Draw(img)
            draw.text(
                (10, 10),
                f"{times['mode']} seed={times['seed']} step={step} t={t:.2f}s",
                fill=(255, 255, 0),
            )
            draw.text(
                (10, 30),
                f"pelvis tilt={tilt_p:.1f}deg trunk tilt={tilt_t:.1f}deg",
                fill=(255, 255, 0),
            )
            writer.append_data(np.asarray(img))
    finally:
        writer.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--motion_path", default="KIT/314/walking_medium09_poses")
    ap.add_argument("--mode", choices=("stochastic", "deterministic"), default="stochastic")
    ap.add_argument(
        "--noise_scale",
        type=float,
        default=1.0,
        help="multiply the policy's exploration std by this factor: "
             "u = mu + noise_scale * sigma * eps (0.0 == deterministic mean, 1.0 == PPO sampling)",
    )
    ap.add_argument(
        "--min_speed",
        type=float,
        default=MIN_FORWARD_SPEED,
        help="minimum average forward speed (m/s) for the success criterion (default 0.6)",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument(
        "--protocol",
        choices=("10s", "20s"),
        default=None,
        help="Unified evaluation protocol: sets --seconds and --horizon together "
        "(10s -> 10 s / 1000 steps; 20s -> 20 s / 2000 steps). Explicit --seconds/--horizon win.",
    )
    ap.add_argument("--seconds", type=float, default=SUCCESS_SECONDS)
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--out_dir", default="runs/C_acceptance")
    ap.add_argument("--video", action="store_true", help="record an mp4 for each seed")
    ap.add_argument("--video_every", type=int, default=5)
    ap.add_argument("--strict_termination", action="store_true")
    ap.add_argument("--perturb", type=float, default=0.0, help="initial joint noise sigma (rad, rad/s)")
    ap.add_argument("--perturb_seed", type=int, default=0)
    ap.add_argument(
        "--f0_left",
        type=float,
        default=1.0,
        help="LEGACY: scale F0 of all '_l' muscles (torso+leg, 145; arm muscles untouched)",
    )
    ap.add_argument(
        "--f0_right",
        type=float,
        default=1.0,
        help="LEGACY: scale F0 of all '_r' muscles (torso+leg, 145; arm muscles untouched)",
    )
    ap.add_argument(
        "--f0_left_upper",
        type=float,
        default=1.0,
        help="scale F0 of the 32 left-arm muscles only ('_left' suffix)",
    )
    ap.add_argument(
        "--f0_left_lower",
        type=float,
        default=1.0,
        help="scale F0 of the 40 left-leg muscles only ('_l' leg muscles)",
    )
    ap.add_argument(
        "--f0_right_upper",
        type=float,
        default=1.0,
        help="scale F0 of the 32 right-arm muscles only (no-suffix arm muscles)",
    )
    ap.add_argument(
        "--f0_right_lower",
        type=float,
        default=1.0,
        help="scale F0 of the 40 right-leg muscles only ('_r' leg muscles)",
    )
    ap.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Override env horizon (control steps). Default uses the checkpoint value (1000 = 10 s).",
    )
    ap.add_argument(
        "--residual_head",
        default=None,
        help="Optional phase-C2 residual head (.npz); u = clip(u_base + clip(mu(phi), +-beta), -1, 1)",
    )
    args = ap.parse_args()

    # Unified 10s/20s protocol: a named protocol fixes both the success window
    # and the env horizon. Explicit flags still override it, so the legacy
    # "--seconds 10 --horizon 1000" invocation keeps its old meaning.
    if args.protocol == "10s":
        if args.seconds == SUCCESS_SECONDS:
            args.seconds = 10.0
        if args.horizon is None:
            args.horizon = 1000
    elif args.protocol == "20s":
        if args.seconds == SUCCESS_SECONDS:
            args.seconds = 20.0
        if args.horizon is None:
            args.horizon = 2000

    out_dir = Path(args.out_dir) / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in args.seeds:
        print(f"\n=== {args.mode} seed {seed} ===", flush=True)
        r = rollout(
            checkpoint=args.checkpoint,
            motion_path=args.motion_path,
            mode=args.mode,
            seed=seed,
            out_dir=out_dir,
            seconds=args.seconds,
            start_step=args.start_step,
            record_video=args.video,
            video_every=args.video_every,
            strict_termination=args.strict_termination,
            horizon=args.horizon,
            perturb=args.perturb,
            perturb_seed=args.perturb_seed,
            f0_left=args.f0_left,
            f0_right=args.f0_right,
            f0_left_upper=args.f0_left_upper,
            f0_left_lower=args.f0_left_lower,
            f0_right_upper=args.f0_right_upper,
            f0_right_lower=args.f0_right_lower,
            noise_scale=args.noise_scale,
            residual_head=args.residual_head,
            min_speed=args.min_speed,
        )
        results.append(r)
        print(
            f"  {r['reason']:22s} dur={r['duration_s']:6.2f}s "
            f"v_forward={r['avg_forward_speed']:.3f} m/s ref_v={r['ref_forward_speed']:.3f} "
            f"ratio={r['speed_ratio'] if r['speed_ratio'] is not None else float('nan'):.3f} "
            f"lat={r['max_lateral_offset']:.3f} "
            f"tilt={r['max_tilt_pelvis_deg']:.1f}/{r['max_tilt_torso_deg']:.1f} "
            f"ref_end={r['ref_end_step']}/{r['traj_len']-1}",
            flush=True,
        )

    aggregate = aggregate_results(results, seconds=args.seconds)
    summary_payload = {
        "aggregate": aggregate,
        "strict_full_horizon": aggregate["strict_full_horizon"],
        "valid_window_rate": aggregate["valid_window_rate"],
        "non_fall_complete": aggregate["non_fall_complete"],
        "speed_ratio": aggregate["speed_ratio"],
        "config": {
            "checkpoint": str(args.checkpoint),
            "motion_path": args.motion_path,
            "mode": args.mode,
            "noise_scale": float(args.noise_scale),
            "seeds": list(args.seeds),
            "start_step": int(args.start_step),
            "seconds": float(args.seconds),
            "horizon": args.horizon,
            "min_speed": float(args.min_speed),
        },
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2))
    keys = [
        "seed",
        "reason",
        "success",
        "duration_s",
        "clip_len_s",
        "available_ref_window_s",
        "valid_window",
        "strict_full_horizon",
        "non_fall_complete",
        "avg_forward_speed",
        "ref_forward_speed",
        "speed_ratio",
        "tier2_speed_ok",
        "net_speed",
        "max_lateral_offset",
        "max_cross_track_from_reference",
        "max_lateral_deviation",
        "max_heading_error_deg",
        "mean_heading_error_deg",
        "net_heading_error_deg",
        "max_tilt_pelvis_deg",
        "max_tilt_torso_deg",
        "min_root_height",
        "n_control_steps",
        "ref_end_step",
        "traj_len",
        "foot_contact_onsets",
        "n_foot_contact_onsets_total",
        "ctrl_saturation_fraction",
        "muscle_lower_bound_fraction",
        "muscle_upper_bound_fraction",
        "muscle_boundary_fraction",
        "ctrl_out_of_01_fraction",
        "clip_completed_without_failure",
        "walking_window_s",
        "double_support_fraction_walking",
        "walking_window_forward_speed",
        "slip_per_meter",
        "foot_slip_distance",
        "ref_trunk_tilt_max_deg",
        "wall_time_s",
        "max_rss_mb",
    ]
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in results:
            row = {k: r.get(k) for k in keys}
            for k in ("foot_contact_onsets", "foot_slip_distance", "walking_window_s", "slip_per_meter"):
                row[k] = json.dumps(row.get(k))
            w.writerow(row)

    def _fmt_rate(d):
        rate = d.get("rate")
        if rate is None:
            return f"n/a ({d.get('passed', 0)}/{d.get('total', 0)})"
        lo, hi = d.get("wilson95") or (float("nan"), float("nan"))
        return f"{d['passed']}/{d['total']} = {rate:.3f} (Wilson 95% [{lo:.3f}, {hi:.3f}])"

    sr = aggregate["speed_ratio"]
    print("\n=== Stage 2 eval summary ===")
    print("reasons: " + (", ".join(f"{k}={v}" for k, v in sorted(aggregate["by_reason"].items())) or "none"))
    print(f"strict_full_horizon: {_fmt_rate(aggregate['strict_full_horizon'])}")
    print(f"valid_window_rate:   {_fmt_rate(aggregate['valid_window_rate'])}")
    print(f"non_fall_complete:   {_fmt_rate(aggregate['non_fall_complete'])}")
    print(
        f"speed_ratio (R_v):   mean={sr['mean'] if sr['mean'] is not None else float('nan'):.3f} "
        f"median={sr['median'] if sr['median'] is not None else float('nan'):.3f} "
        f"tier2(0.85-1.15)={sr['tier2_pass_count']}/{sr['n']}"
    )
    lat = aggregate["max_lateral_deviation"]
    print(
        f"max_lateral_dev (aux): mean={lat['mean'] if lat['mean'] is not None else float('nan'):.3f} "
        f"max={lat['max'] if lat['max'] is not None else float('nan'):.3f}"
    )
    n_ok = sum(1 for r in results if r["success"])
    n_clip = sum(1 for r in results if r.get("clip_completed_without_failure"))
    print(f"{n_ok}/{len(results)} seeds met Tier-2 acceptance criteria")
    print(f"{n_clip}/{len(results)} seeds completed the available reference clip without failure")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
