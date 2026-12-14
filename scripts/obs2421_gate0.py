#!/usr/bin/env python3
"""Gate 0 for option A: prove the 3 extra observation dims change nothing until training.

Four checks, all must pass before any compute is spent on a finetune:

1. **flag off == pristine upstream.** Roll out 120 control steps with the default
   config and compare against a capture produced *before* the patch was applied
   (``runs/phase1/<arm>/seed<k>.npz``).  Only random seeds that the earlier
   capture also used are valid here.
2. **expanded checkpoint, untrained == frozen checkpoint.** Same seed, same
   reference, 120 steps: ``qpos / qvel / ctrl / act / reward`` must agree.  The
   three new input columns are zero, so the extra inputs enter the network
   multiplied by zero; any residual difference is XLA matmul reassociation and is
   reported as a max |delta| rather than assumed away.
3. **the new dims really react to the root.** Perturbing root x, root y and the
   root yaw by hand must move *only* dims 2418-2420, with the expected sign and
   magnitude, and ``t = 0`` must read exactly (0, 0, 0).
4. **normaliser is not degenerate.** The three new entries of
   ``RunningMeanStd`` must have a positive seeded variance.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/obs2421_gate0.py
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from _env_builder import build_eval_bundle, env_data, env_model
from eval_walk import make_policy_fn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FROZEN = str(ROOT / "artifacts/checkpoints/checkpoint_12500")
EXPANDED = str(ROOT / "runs/finetune/ckpt_12500_obs2421/checkpoint_12500")
MOTION = "Stroke50/TVC03/BWA6_knee80"
STEPS = 120


def rollout(checkpoint: str, seed: int, steps: int, flag: bool | None = None):
    """One stochastic rollout, recorded exactly like ``phase1_capture.rollout``.

    Matching that ordering matters: the 120-step trace is compared bit for bit
    against a capture taken before the patch existed, so "after the step" must
    mean the same thing in both.
    """
    bundle = build_eval_bundle(checkpoint_path=checkpoint, motion_path=MOTION, horizon=4000)
    env = bundle.env
    if flag is not None and bool(env._goal.enable_root_xy_yaw_feedback) != flag:
        raise SystemExit(
            f"{checkpoint} declares enable_root_xy_yaw_feedback="
            f"{bool(env._goal.enable_root_xy_yaw_feedback)}, expected {flag}"
        )
    model, data = env_model(env), env_data(env)
    policy_fn = make_policy_fn(bundle.agent_conf, deterministic=False)
    ts = bundle.agent_state.train_state
    rng = jax.random.key(seed)
    obs = env.reset()

    rec = {k: [] for k in ("t", "qpos", "qvel", "ctrl", "act", "obs", "reward", "done")}
    for _ in range(steps):
        rng, _rng = jax.random.split(rng)
        action, ts = policy_fn(ts, obs, _rng)
        obs, reward, _absorbing, done, _info = env.step(np.atleast_2d(np.asarray(action, float)))
        rec["t"].append(float(data.time))
        rec["qpos"].append(np.array(data.qpos, copy=True))
        rec["qvel"].append(np.array(data.qvel, copy=True))
        rec["ctrl"].append(np.array(data.ctrl, copy=True))
        rec["act"].append(np.array(data.act, copy=True))
        rec["obs"].append(np.asarray(obs, float).ravel())
        rec["reward"].append(float(np.asarray(reward).reshape(-1)[0]))
        rec["done"].append(bool(np.asarray(done).reshape(-1)[0]))
        if rec["done"][-1]:
            break
    return {k: np.asarray(v) for k, v in rec.items()}, env, bundle


def finite_difference_checks(env, bundle) -> dict:
    """Move the root by hand and see which observation dims react."""
    model, data = env_model(env), env_data(env)
    env.reset()
    obs_size = env.info.observation_space.shape[0]

    def obs_now():
        return np.asarray(env._create_observation(model, data, env._additional_carry)[0],
                          float).ravel()

    base = obs_now()
    result = {"obs_dim": int(obs_size), "tail_at_reset": base[-3:].tolist()}

    tail = set(range(obs_size - 3, obs_size))
    # q_free = [z, quat(x,y,z,w), then joint angles]: a world-yaw rotation
    # legitimately moves the root quaternion (dims 1-4).  The GoalTrajMimic sim
    # blocks store *world-frame* pelvis-relative quantities (verified to 0.000000
    # against `p_site - p_pelvis`), so they also rotate with the body, as do the
    # touch sensors once the feet are re-seated.  Everything else must stay put.
    yaw_free = {1, 2, 3, 4} | set(range(1945, 2142))
    tol = 1e-6  # float32 storage of the observation vector

    cases = {}
    for name in ("root_x+0.10", "root_y+0.10", "yaw+0.10"):
        qpos_backup = np.array(data.qpos, copy=True)
        if name == "yaw+0.10":
            ang = 0.10
            q = np.array(data.qpos[3:7], float)
            cz, sz = np.cos(ang / 2), np.sin(ang / 2)
            w1, v1 = cz, np.array([0.0, 0.0, sz])
            w2, v2 = q[0], q[1:]
            new = np.concatenate([[w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)])
            data.qpos[3:7] = new / np.linalg.norm(new)
        else:
            idx = 0 if name.startswith("root_x") else 1
            data.qpos[idx] = data.qpos[idx] + 0.10
        mujoco.mj_forward(model, data)
        delta = obs_now() - base
        changed = np.flatnonzero(np.abs(delta) > tol)
        allowed = tail | (yaw_free if name == "yaw+0.10" else set())
        outside = [int(d) for d in changed if int(d) not in allowed]
        cases[name] = {
            "n_changed": int(changed.size),
            "changed_outside_allowed": outside,
            "tail_delta": delta[-3:].tolist(),
            "pass": bool(not outside),
        }
        data.qpos[:] = qpos_backup
        mujoco.mj_forward(model, data)

    # a world translation must survive as a pure rotation into the local frame:
    # |(dx, dy)| keeps the 0.10 m magnitude and the two cases stay orthogonal
    dx_x, dy_x = cases["root_x+0.10"]["tail_delta"][:2]
    dx_y, dy_y = cases["root_y+0.10"]["tail_delta"][:2]
    rotation_ok = (
        abs(np.hypot(dx_x, dy_x) - 0.10) < 1e-6
        and abs(np.hypot(dx_y, dy_y) - 0.10) < 1e-6
        and abs(dx_x * dx_y + dy_x * dy_y) < 1e-6
        and cases["yaw+0.10"]["pass"]
        and abs(cases["yaw+0.10"]["tail_delta"][2] - 0.10) < 1e-6
        and abs(cases["root_x+0.10"]["tail_delta"][2]) < 1e-9
        and abs(cases["root_y+0.10"]["tail_delta"][2]) < 1e-9
    )
    cases["rotation_projection_ok"] = bool(rotation_ok)
    yaw0 = np.array(data.qpos[3:7], float)
    w, xx, yy, zz = yaw0 / np.linalg.norm(yaw0)
    result["initial_yaw_rad"] = float(np.arctan2(2 * (w * zz + xx * yy), 1 - 2 * (yy * yy + zz * zz)))

    result["perturbations"] = cases

    rs = bundle.agent_state.train_state.run_stats["RunningMeanStd_0"]
    var = np.asarray(rs["var"], float)
    result["new_dim_var"] = var[-3:].tolist()
    result["new_dim_mean"] = np.asarray(rs["mean"], float)[-3:].tolist()
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/gate0_obs2421/report.json")
    args = ap.parse_args()

    report: dict = {"frozen": FROZEN, "expanded": EXPANDED, "motion": MOTION,
                    "seed": args.seed, "steps": args.steps}

    # ---- check 1: flag off reproduces the pre-patch capture ----
    cap = Path(ROOT / f"runs/phase1/BWA6_knee80/seed{args.seed}.npz")
    off, _, _ = rollout(FROZEN, args.seed, args.steps, flag=False)
    if cap.exists():
        old = np.load(cap)
        n = min(args.steps, len(old["c_qpos"]))
        report["check1_flag_off_vs_prepatch"] = {
            "capture": str(cap),
            "compared_steps": int(n),
            "obs_dim": int(off["obs"].shape[1]),
            "max_abs_qpos": float(np.abs(off["qpos"][:n] - old["c_qpos"][:n]).max()),
            "max_abs_qvel": float(np.abs(off["qvel"][:n] - old["c_qvel"][:n]).max()),
            "max_abs_ctrl": float(np.abs(off["ctrl"][:n] - old["c_ctrl"][:n]).max()),
            "max_abs_act": float(np.abs(off["act"][:n] - old["c_act"][:n]).max()),
            "max_abs_obs": float(np.abs(off["obs"][:n] - old["c_obs"][:n]).max()),
        }
        report["check1_flag_off_vs_prepatch"]["pass"] = bool(
            report["check1_flag_off_vs_prepatch"]["max_abs_qpos"] == 0.0
            and report["check1_flag_off_vs_prepatch"]["max_abs_obs"] == 0.0
            and report["check1_flag_off_vs_prepatch"]["obs_dim"] == 2418
        )
    else:
        report["check1_flag_off_vs_prepatch"] = {"pass": None, "reason": f"missing {cap}"}

    # ---- check 2: expanded + untrained == frozen ----
    on, env_on, bundle_on = rollout(EXPANDED, args.seed, args.steps, flag=True)
    n = min(len(off["qpos"]), len(on["qpos"]))
    report["check2_expanded_vs_frozen"] = {
        "obs_dim_trained_ckpt": int(off["obs"].shape[1]),
        "obs_dim_expanded_ckpt": int(on["obs"].shape[1]),
        "compared_steps": int(n),
        "max_abs_qpos": float(np.abs(off["qpos"][:n] - on["qpos"][:n]).max()),
        "max_abs_qvel": float(np.abs(off["qvel"][:n] - on["qvel"][:n]).max()),
        "max_abs_ctrl": float(np.abs(off["ctrl"][:n] - on["ctrl"][:n]).max()),
        "max_abs_act": float(np.abs(off["act"][:n] - on["act"][:n]).max()),
        "max_abs_reward": float(np.abs(off["reward"][:n] - on["reward"][:n]).max()),
        "nonzero_tail_frames": int(np.sum(np.abs(on["obs"][:, -3:]).max(axis=1) > 1e-9)),
        "tail_max_abs": float(np.abs(on["obs"][:, -3:]).max()),
    }
    c2 = report["check2_expanded_vs_frozen"]
    c2["pass"] = bool(max(c2["max_abs_qpos"], c2["max_abs_qvel"], c2["max_abs_ctrl"],
                          c2["max_abs_act"], c2["max_abs_reward"]) < 1e-6)

    # ---- checks 3 & 4 ----
    report["check3_check4"] = finite_difference_checks(env_on, bundle_on)
    c34 = report["check3_check4"]
    pert = c34["perturbations"]
    report["check3_check4"]["pass"] = bool(
        pert["root_x+0.10"]["pass"]
        and pert["root_y+0.10"]["pass"]
        and pert["yaw+0.10"]["pass"]
        and pert["rotation_projection_ok"]
        and all(v > 0 for v in c34["new_dim_var"])
        and max(abs(v) for v in c34["tail_at_reset"]) < 1e-6
    )

    report["all_pass"] = bool(report.get("check1_flag_off_vs_prepatch", {}).get("pass", True)
                              and c2["pass"] and report["check3_check4"]["pass"])
    out = Path(ROOT / args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k.startswith(("check", "all"))}, indent=1))
    print("wrote", out)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
