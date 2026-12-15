#!/usr/bin/env python3
"""Step-1 gate for the residual feature vector: w_L / w_R and the lateral axis.

Two parts, both must pass.

1. *Lateral-axis self test* (constructed states, no rollout): with the root
   orientation set to a pure +90 deg yaw the free-joint body frame has local
   x -> world +y (the anatomical left for a body walking along +x) and local
   y -> world -x (backward).  A pure forward root velocity (1, 0) must give
   ``v_lat == 0`` and a pure left velocity (0, 1) must give ``v_lat == +1``;
   the same orientation pins ``d_lat`` to the y offset of the whole-body CoM
   relative to the stance foot.  This is the regression test for the old
   hand-rolled yaw projection, which measured the fore-aft axis instead.

2. *Contact features on a rollout*: one 8 s rollout on
   ``Stroke50/TVC03/BWA6_knee80`` reports the statistics of the per-foot load
   share (from the four foot touch sensors), the number of load alternations,
   the airborne fraction and the d_lat / v_lat ranges.  A constant 0.5 / 0.5
   (the old placeholder) fails immediately.

Usage:
    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/check_c2_features.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import numpy as np

from _env_builder import build_eval_bundle, env_data, env_model
from eval_walk import make_policy_fn
from residual_policy import (feature_indices, features, foot_forces, lateral_axis_xy,
                             load_shares)

MOTION = "Stroke50/TVC03/BWA6_knee80"
SECONDS = 8.0
CHECKPOINT = "artifacts/checkpoints/checkpoint_12500"
TOL = 1e-6


def lateral_axis_selftest(model, live_data=None, live_idx=None) -> dict:
    """Constructed-state proof of the lateral axis (direction *and* sign)."""
    import mujoco

    idx = feature_indices(model)
    d = mujoco.MjData(model)
    d.qpos[:] = model.qpos0
    h = float(np.sqrt(0.5))
    d.qpos[3:7] = (h, 0.0, 0.0, h)          # yaw +90 deg: local x -> world +y

    cases = {}
    for name, vel, expect in (("pure_forward", (1.0, 0.0), 0.0),
                              ("pure_left", (0.0, 1.0), 1.0)):
        d.qvel[:] = 0.0
        d.qvel[0], d.qvel[1] = vel
        mujoco.mj_forward(model, d)
        phi = features(model, d, idx, 0.0, 0.0, 1.0)
        cases[name] = {
            "world_velocity": list(vel),
            "v_lat": float(phi[13]),
            "expected_v_lat": float(expect),
            "abs_err": abs(float(phi[13]) - float(expect)),
        }

    # d_lat on the same orientation: lat_hat == (0, 1), so the feature is the y
    # offset of the whole-body CoM relative to the stance foot.
    d.qvel[:] = 0.0
    mujoco.mj_forward(model, d)
    phi = features(model, d, idx, 0.0, 0.0, 1.0)
    w_l, w_r = load_shares(*foot_forces(model, d, idx))
    feet = np.asarray(d.site_xpos[idx["sites"]], float)
    stance = (0 if w_l >= w_r else 1) if (w_l + w_r) > 0.0 else int(np.argmin(feet[:, 2]))
    expected_d = float(d.subtree_com[idx["root_body"]][1] - feet[stance][1])
    d_lat_case = {
        "d_lat": float(phi[12]), "expected_d_lat": expected_d,
        "abs_err": abs(float(phi[12]) - expected_d),
        "lat_axis_xy": [float(v) for v in lateral_axis_xy(d, idx)],
    }

    # the diagnostics script derives the same axis from the bare quaternion
    # (the eval npz has no xmat): it must agree with the MjData path
    from diagnose_c2_failure import fwd_axis_xy, lat_axis_xy
    q90 = np.array([h, 0.0, 0.0, h])
    quat_check = {
        "lat_axis_xy": [float(v) for v in lat_axis_xy(q90)],
        "fwd_axis_xy": [float(v) for v in fwd_axis_xy(q90)],
    }
    quat_err = max(
        abs(quat_check["lat_axis_xy"][0] - 0.0), abs(quat_check["lat_axis_xy"][1] - 1.0),
        abs(quat_check["fwd_axis_xy"][0] - 1.0), abs(quat_check["fwd_axis_xy"][1] - 0.0),
    )

    # mj_kinematics normalises the free-joint quaternion, so the two paths agree
    # to ~1e-8 rather than bit-exactly; the feature itself is float32.
    live_err = 0.0
    if live_data is not None and live_idx is not None:
        live = np.asarray(live_data.qpos[3:7], float)
        live_err = float(np.max(np.abs(lat_axis_xy(live) - lateral_axis_xy(live_data, live_idx))))

    out = {
        "yaw_deg": 90.0,
        "velocity_cases": cases,
        "offset_case": d_lat_case,
        "quaternion_axis_check": quat_check,
        "quaternion_axis_abs_err": float(quat_err),
        "live_quat_vs_xmat_abs_err": live_err,
    }
    out["pass"] = bool(
        all(c["abs_err"] < TOL for c in cases.values())
        and d_lat_case["abs_err"] < TOL
        and quat_err < 1e-9
        and live_err < TOL
    )
    return out


def main() -> int:
    bundle = build_eval_bundle(checkpoint_path=CHECKPOINT, motion_path=MOTION,
                               horizon=int(SECONDS * 100) + 20)
    env = bundle.env
    model, data = env_model(env), env_data(env)
    idx = feature_indices(model)
    ts = bundle.agent_state.train_state
    policy = make_policy_fn(bundle.agent_conf, deterministic=False)
    rng = jax.random.key(0)
    obs = env.reset()

    selftest = lateral_axis_selftest(model, data, idx)

    wl, wr, fzl, fzr, dlat, vlat, wvx, wvy = [], [], [], [], [], [], [], []
    for _ in range(int(SECONDS / float(env.dt))):
        rng, _rng = jax.random.split(rng)
        a, ts = policy(ts, obs, _rng)
        obs, _r, _ab, done, _i = env.step(np.atleast_2d(np.asarray(a, float)))
        fl, fr = foot_forces(model, data, idx)
        l, r = load_shares(fl, fr)
        ref = env.th.get_current_traj_data(env._additional_carry, np)
        phi = features(model, data, idx, float(ref.qpos[idx["knee_r"]]),
                       float(ref.qpos[idx["knee_l"]]), 1.0)
        fzl.append(fl); fzr.append(fr); wl.append(l); wr.append(r)
        dlat.append(float(phi[12])); vlat.append(float(phi[13]))
        wvx.append(float(data.qvel[0])); wvy.append(float(data.qvel[1]))
        if bool(np.asarray(done).reshape(-1)[0]):
            break

    wl, wr = np.asarray(wl), np.asarray(wr)
    dominant = np.where(wl + wr > 0, (wr > wl).astype(int), -1)
    valid = dominant[dominant >= 0]
    alternations = int(np.sum(np.diff(valid) != 0))
    pct = lambda a, q: float(np.percentile(a, q))

    def corr(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    report = {
        "lateral_axis_selftest": selftest,
        "frames": int(len(wl)),
        "w_L": {"min": float(wl.min()), "max": float(wl.max()), "p10": pct(wl, 10),
                "p50": pct(wl, 50), "p90": pct(wl, 90), "mean": float(wl.mean())},
        "w_R": {"min": float(wr.min()), "max": float(wr.max()), "p10": pct(wr, 10),
                "p50": pct(wr, 50), "p90": pct(wr, 90), "mean": float(wr.mean())},
        "fz_L_N": {"min": float(np.min(fzl)), "max": float(np.max(fzl))},
        "fz_R_N": {"min": float(np.min(fzr)), "max": float(np.max(fzr))},
        "airborne_fraction": float(np.mean(wl + wr == 0)),
        "dominant_foot_alternations": alternations,
        "d_lat_m": {"min": float(np.min(dlat)), "max": float(np.max(dlat))},
        "v_lat_m_s": {"min": float(np.min(vlat)), "max": float(np.max(vlat))},
        "corr_v_lat_world_vx": corr(vlat, wvx),
        "corr_v_lat_world_vy": corr(vlat, wvy),
        "sum_when_loaded": float(np.mean((wl + wr)[wl + wr > 0])),
    }
    # the gate: the lateral axis is right, both shares must travel, must be in
    # [0,1], and the stance must alternate
    report["pass"] = bool(
        selftest["pass"]
        and wl.min() >= 0 and wl.max() <= 1 and wr.min() >= 0 and wr.max() <= 1
        and (wl.max() - wl.min()) > 0.5 and (wr.max() - wr.min()) > 0.5
        and alternations >= 2
        and abs(report["sum_when_loaded"] - 1.0) < 1e-6
    )
    print(json.dumps(report, indent=1))
    out = Path("reports/phaseC2/contact_feature_check.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print("wrote", out)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
