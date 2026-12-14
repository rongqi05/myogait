#!/usr/bin/env python3
"""Step-1 gate for the residual feature vector: are w_L / w_R real?

Runs one 8 s rollout on Stroke50/TVC03/BWA6_knee80 and reports the statistics of
the per-foot load share (from the four foot touch sensors), the number of load
alternations, the fraction of airborne frames, and the d_y / v_y ranges.  A
constant 0.5 / 0.5 (the old placeholder) fails immediately.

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
from residual_policy import feature_indices, features, foot_forces, load_shares

MOTION = "Stroke50/TVC03/BWA6_knee80"
SECONDS = 8.0
CHECKPOINT = "artifacts/checkpoints/checkpoint_12500"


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

    wl, wr, fzl, fzr, dy, vy = [], [], [], [], [], []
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
        dy.append(float(phi[12])); vy.append(float(phi[13]))
        if bool(np.asarray(done).reshape(-1)[0]):
            break

    wl, wr = np.asarray(wl), np.asarray(wr)
    dominant = np.where(wl + wr > 0, (wr > wl).astype(int), -1)
    valid = dominant[dominant >= 0]
    alternations = int(np.sum(np.diff(valid) != 0))
    pct = lambda a, q: float(np.percentile(a, q))

    report = {
        "frames": int(len(wl)),
        "w_L": {"min": float(wl.min()), "max": float(wl.max()), "p10": pct(wl, 10),
                "p50": pct(wl, 50), "p90": pct(wl, 90), "mean": float(wl.mean())},
        "w_R": {"min": float(wr.min()), "max": float(wr.max()), "p10": pct(wr, 10),
                "p50": pct(wr, 50), "p90": pct(wr, 90), "mean": float(wr.mean())},
        "fz_L_N": {"min": float(np.min(fzl)), "max": float(np.max(fzl))},
        "fz_R_N": {"min": float(np.min(fzr)), "max": float(np.max(fzr))},
        "airborne_fraction": float(np.mean(wl + wr == 0)),
        "dominant_foot_alternations": alternations,
        "d_y_m": {"min": float(np.min(dy)), "max": float(np.max(dy))},
        "v_y_m_s": {"min": float(np.min(vy)), "max": float(np.max(vy))},
        "sum_when_loaded": float(np.mean((wl + wr)[wl + wr > 0])),
    }
    # the gate: both shares must travel, must be in [0,1], and the stance must alternate
    report["pass"] = bool(
        wl.min() >= 0 and wl.max() <= 1 and wr.min() >= 0 and wr.max() <= 1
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
