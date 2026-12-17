#!/usr/bin/env python3
"""CPU diagnostic for reset state and reference-qvel boundaries.

Checks, for two start steps on a reference clip:
* whether ``data.act`` after ``env.reset()`` is all zeros;
* whether the reference ``qvel`` has an anomalous jump across the reset
  boundary (``start_step-1 -> start_step``) or within the first 5 frames;
* how the reset ``data.qvel`` compares with the current reference frame.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
from pathlib import Path

import numpy as np

from _env_builder import build_eval_bundle, env_data, env_model


def _ref_qvel_arrays(env):
    th = env.th
    split = np.asarray(th.traj.data.split_points)
    qvel_all = np.asarray(th.traj.data.qvel)
    return split, qvel_all


def _frame_qvel(env, traj_no: int, step: int) -> np.ndarray:
    split, qvel_all = _ref_qvel_arrays(env)
    start = int(split[traj_no])
    end = int(split[traj_no + 1])
    seg = qvel_all[start:end]
    step = int(np.clip(step, 0, len(seg) - 1))
    return np.asarray(seg[step], dtype=np.float64)


def _jump_stats(qvel: np.ndarray, start_step: int, n_frames: int = 5) -> dict:
    seg = np.asarray(qvel, dtype=np.float64)
    if seg.ndim == 1:
        seg = seg[:, None]
    n = len(seg)
    diffs = np.abs(np.diff(seg, axis=0)) if n > 1 else np.zeros((0, seg.shape[1]))
    step_max = diffs.max(axis=1) if len(diffs) else np.zeros(0)

    def _max_edge(i0: int, i1: int) -> float | None:
        if i0 < 0 or i1 >= n or i1 <= i0:
            return None
        d = np.abs(seg[i1] - seg[i0])
        if not np.all(np.isfinite(d)):
            return None
        return float(d.max())

    boundary = _max_edge(start_step - 1, start_step) if start_step > 0 else None
    baseline_edges = diffs[: min(len(diffs), max(100, n_frames * 4))]
    baseline = float(np.median(baseline_edges.max(axis=1))) if len(baseline_edges) else 0.0
    boundary_ratio = (boundary / baseline) if (boundary is not None and baseline > 1e-12) else None

    first_n = seg[: min(n, n_frames)]
    first_diffs = np.abs(np.diff(first_n, axis=0)) if len(first_n) > 1 else np.zeros((0, seg.shape[1]))
    first_max = float(first_diffs.max()) if first_diffs.size else 0.0
    first5_ratio = (first_max / baseline) if baseline > 1e-12 else None
    finite = bool(np.all(np.isfinite(seg)))
    return {
        "qvel_shape": list(seg.shape),
        "all_finite": finite,
        "nan_count": int(np.isnan(seg).sum()),
        "inf_count": int(np.isinf(seg).sum()),
        "global_step_max_abs_diff_median": baseline,
        "boundary_prev_to_start_max_abs_diff": boundary,
        "boundary_jump_ratio_vs_median": boundary_ratio,
        "first5_consecutive_max_abs_diff": first_max,
        "first5_jump_ratio_vs_median": first5_ratio,
        "first5_frame_max_abs_qvel": float(np.abs(first_n).max()) if first_n.size else 0.0,
        "first5_frame_norms": [float(np.linalg.norm(v)) for v in first_n],
        "boundary_suspicious": bool(
            (boundary_ratio is not None and boundary_ratio > 10.0)
            or (first5_ratio is not None and first5_ratio > 10.0)
            or not finite
        ),
    }


def check_start_step(checkpoint: str, motion_path: str, start_step: int, n_frames: int = 5) -> dict:
    bundle = build_eval_bundle(
        checkpoint_path=checkpoint,
        motion_path=motion_path,
        start_step=start_step,
        traj_index=0,
        strict_termination=False,
    )
    env = bundle.env
    try:
        obs = env.reset()
        data = env_data(env)
        model = env_model(env)
        act = np.asarray(data.act, dtype=np.float64)
        qvel_reset = np.asarray(data.qvel, dtype=np.float64).copy()
        qpos_reset = np.asarray(data.qpos, dtype=np.float64).copy()

        carry = env._additional_carry
        ref, ref_step, traj_no = env.th.get_current_traj_data(carry, np), int(
            carry.traj_state.subtraj_step_no
        ), int(carry.traj_state.traj_no)
        traj_len = int(env.th.len_trajectory(traj_no))
        split, qvel_all = _ref_qvel_arrays(env)
        seg = np.asarray(qvel_all[int(split[traj_no]) : int(split[traj_no + 1])], dtype=np.float64)
        ref_qvel_cur = _frame_qvel(env, traj_no, ref_step)

        stats = _jump_stats(seg, start_step=start_step, n_frames=n_frames)
        if len(qvel_reset) == len(ref_qvel_cur):
            reset_vs_ref = float(np.max(np.abs(qvel_reset - ref_qvel_cur)))
            reset_vs_ref_norm = float(np.linalg.norm(qvel_reset - ref_qvel_cur))
        else:
            reset_vs_ref = None
            reset_vs_ref_norm = None
        obs_arr = np.asarray(obs, dtype=np.float64)
        return {
            "start_step_requested": int(start_step),
            "ref_start_step_after_reset": int(ref_step),
            "traj_no": traj_no,
            "traj_len": traj_len,
            "reset_count": 1,
            "obs_shape": list(obs_arr.shape),
            "obs_finite": bool(np.all(np.isfinite(obs_arr))),
            "reset_act_all_zero": bool(np.all(act == 0.0)),
            "reset_act_abs_max": float(np.abs(act).max()) if act.size else 0.0,
            "reset_act_nonzero_count": int(np.count_nonzero(act)),
            "reset_act_len": int(act.size),
            "reset_qvel_finite": bool(np.all(np.isfinite(qvel_reset))),
            "reset_qvel_norm": float(np.linalg.norm(qvel_reset)),
            "reset_vs_ref_qvel_max_abs_diff": reset_vs_ref,
            "reset_vs_ref_qvel_l2_diff": reset_vs_ref_norm,
            "reset_qpos_vs_ref_qpos_max_abs_diff": (
                float(np.max(np.abs(qpos_reset - np.asarray(ref.qpos, dtype=np.float64))))
                if len(qpos_reset) == len(np.asarray(ref.qpos))
                else None
            ),
            "nq": int(model.nq),
            "nv": int(model.nv),
            "delta_t": float(getattr(env, "dt", getattr(env, "control_dt", float("nan")))),
            "reference_qvel": stats,
        }
    finally:
        del bundle, env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--motion_path", default="CMU/120/120_19_straight")
    ap.add_argument("--steps", type=int, nargs="+", default=[0, 50])
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--out", default="reports/stage2/reset_state_diag.json")
    args = ap.parse_args()
    report = {
        "checkpoint": args.checkpoint,
        "motion_path": args.motion_path,
        "steps_checked": args.steps,
        "checks": [],
    }
    for step in args.steps:
        rec = check_start_step(args.checkpoint, args.motion_path, step, n_frames=args.frames)
        report["checks"].append(rec)
        print(
            f"start_step={step}: act_all_zero={rec['reset_act_all_zero']} "
            f"act_nonzero={rec['reset_act_nonzero_count']}/{rec['reset_act_len']} "
            f"boundary_jump={rec['reference_qvel']['boundary_prev_to_start_max_abs_diff']} "
            f"(ratio={rec['reference_qvel']['boundary_jump_ratio_vs_median']}) "
            f"first5_diff={rec['reference_qvel']['first5_consecutive_max_abs_diff']} "
            f"suspicious={rec['reference_qvel']['boundary_suspicious']}",
            flush=True,
        )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
