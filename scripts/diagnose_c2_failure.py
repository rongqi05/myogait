#!/usr/bin/env python3
"""Phase C2 failure diagnostics from the 32-seed evaluation battery.

For every seed it reads the step log written by ``eval_walk.py`` and reports

* outcome and fall time;
* the first left-foot support window (force > 20 N, gaps < 0.15 s merged,
  windows < 0.10 s dropped -- the Phase 1 criterion) and the mean lateral and
  forward root velocity inside it.  Both are world velocities projected on the
  body axes taken from the root rotation matrix: for MyoFullBody the free-joint
  body frame has local x = anatomical *left* and local y = *backward*, so the
  lateral axis is column 0 of that matrix (the same definition as
  ``residual_policy.features``) and forward is minus column 1;
* the left/right vertical load share ``w_L, w_R`` distribution (from the
  per-side contact forces in the same npz);
* the residual output magnitude from the seed JSON (``residual_rms_mean``).

It is a diagnostic, not a gate: it separates "the residual never moved" from
"the residual moved and could not hold the first support transfer".

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/diagnose_c2_failure.py \
        --arms frozen=runs/phaseC2/eval/knee80_frozen_b1 residual=runs/phaseC2/eval/knee80_res_b1/residual \
        --out reports/phaseC2/failure_diagnostics.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

FORCE_N = 20.0
GAP_S = 0.15
MIN_S = 0.10
DT = 0.01


def windows(mask, dt=DT, gap_s=GAP_S, min_s=MIN_S):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs, start, prev = [], idx[0], idx[0]
    for k in idx[1:]:
        if k != prev + 1:
            runs.append([start, prev])
            start = k
        prev = k
    runs.append([start, prev])
    if gap_s > 0:
        merged = [runs[0]]
        for s, e in runs[1:]:
            if (s - merged[-1][1]) * dt <= gap_s:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        runs = merged
    return [(s, e) for s, e in runs if (e - s + 1) * dt >= min_s]


def lat_axis_xy(quat_wxyz):
    """Unit anatomical-left axis in the world xy plane, from the root quaternion.

    Column 0 of the rotation matrix of a [w, x, y, z] quaternion; identical to
    ``residual_policy.lateral_axis_xy`` on the live ``data.xmat`` for the
    free-joint body, without needing the full MjData.
    """
    w, x, y, z = quat_wxyz
    axis = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)], float)
    n = float(np.hypot(axis[0], axis[1]))
    if n < 1e-6:
        axis = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z)], float)
        n = float(np.hypot(axis[0], axis[1]))
    return axis / n if n >= 1e-6 else np.array([1.0, 0.0])


def fwd_axis_xy(quat_wxyz):
    """Unit forward axis in the world xy plane (= minus column 1 of R)."""
    w, x, y, z = quat_wxyz
    axis = np.array([-(2 * (x * y - w * z)), -(1 - 2 * (x * x + z * z))], float)
    n = float(np.hypot(axis[0], axis[1]))
    return axis / n if n >= 1e-6 else np.array([1.0, 0.0])


def seed_files(directory: str) -> list[str]:
    """Per-seed JSONs of either evaluation mode (``{mode}_seed{seed}.json``)."""
    files = []
    for pattern in ("*_seed*.json", "*/[a-z]*_seed*.json"):
        files.extend(glob.glob(f"{directory}/{pattern}"))
    return sorted(set(files))


def analyse(path: str) -> dict:
    meta = json.loads(Path(path).read_text())
    npz = np.load(path.replace(".json", ".npz"))
    q = np.asarray(npz["qpos"], float)
    qv = np.asarray(npz["qvel"], float)
    t = np.asarray(npz["time"], float)
    f_l = np.asarray(npz["contact_left_force"], float)
    f_r = np.asarray(npz["contact_right_force"], float)

    wins = windows(f_l > FORCE_N)
    v_lat_first = float("nan")
    v_fwd_first = float("nan")
    if wins:
        s, e = wins[0]
        lat = lat_axis_xy(q[s, 3:7])
        fwd = fwd_axis_xy(q[s, 3:7])
        v_lat_first = float(np.mean(qv[s:e + 1, :2] @ lat))
        v_fwd_first = float(np.mean(qv[s:e + 1, :2] @ fwd))

    tot = f_l + f_r
    loaded = tot > 5.0
    w_l = np.where(loaded, f_l / (tot + 1e-6), 0.0)
    return {
        "seed": meta.get("seed"),
        "reason": meta["reason"],
        "completed": meta["reason"] in ("clip_end", "clip_end_success", "time_limit_success") or meta["duration_s"] >= 7.9,
        "duration_s": float(meta["duration_s"]),
        "forward_distance": float(meta.get("forward_distance", float("nan"))),
        "v_lat_first_left_support": v_lat_first,
        "v_forward_first_left_support": v_fwd_first,
        "n_left_supports": len(wins),
        "w_L_mean": float(w_l[loaded].mean()) if loaded.any() else float("nan"),
        "w_L_p10": float(np.percentile(w_l[loaded], 10)) if loaded.any() else float("nan"),
        "w_L_p90": float(np.percentile(w_l[loaded], 90)) if loaded.any() else float("nan"),
        "w_R_mean": float((1 - w_l[loaded]).mean()) if loaded.any() else float("nan"),
        "airborne_frac": float((~loaded).mean()),
        "residual_rms_mean": meta.get("residual_rms_mean"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True,
                    help="name=directory pairs (dir of {mode}_seed*.json)")
    ap.add_argument("--out", default="reports/phaseC2/failure_diagnostics.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="restrict to these seeds so two arms are compared on the same subset")
    args = ap.parse_args()

    report = {}
    print(f"{'arm':10s} {'n':>3s} {'done':>5s} {'med_fall_t':>10s} {'v_lat_first':>11s} "
          f"{'v_fwd_first':>11s} {'w_L_mean':>9s} {'w_L_p10':>8s} {'w_L_p90':>8s} {'res_rms':>8s}")
    for spec in args.arms:
        name, directory = spec.split("=", 1)
        files = seed_files(directory)
        if args.seeds is not None:
            want = set(args.seeds)
            files = [f for f in files if json.loads(Path(f).read_text()).get("seed") in want]
        rows = [analyse(f) for f in files]
        fell = [r for r in rows if not r["completed"]]
        res = [r["residual_rms_mean"] for r in rows if r["residual_rms_mean"] is not None]
        agg = {
            "n": len(rows),
            "completed": int(sum(r["completed"] for r in rows)),
            "median_fall_s": round(float(np.median([r["duration_s"] for r in fell])), 2) if fell else None,
            "v_lat_first_left_support_mean": round(float(np.nanmean([r["v_lat_first_left_support"] for r in rows])), 4),
            "v_lat_first_left_support_median": round(float(np.nanmedian([r["v_lat_first_left_support"] for r in rows])), 4),
            "v_forward_first_left_support_mean": round(float(np.nanmean([r["v_forward_first_left_support"] for r in rows])), 4),
            "w_L_mean": round(float(np.nanmean([r["w_L_mean"] for r in rows])), 3),
            "w_L_p10": round(float(np.nanmean([r["w_L_p10"] for r in rows])), 3),
            "w_L_p90": round(float(np.nanmean([r["w_L_p90"] for r in rows])), 3),
            "w_R_mean": round(float(np.nanmean([r["w_R_mean"] for r in rows])), 3),
            "airborne_frac": round(float(np.nanmean([r["airborne_frac"] for r in rows])), 4),
            "residual_rms_mean": round(float(np.mean(res)), 5) if res else None,
            "rows": rows,
        }
        report[name] = agg
        print(f"{name:10s} {agg['n']:3d} {agg['completed']:5d} {str(agg['median_fall_s']):>10s} "
              f"{agg['v_lat_first_left_support_mean']:11.4f} "
              f"{agg['v_forward_first_left_support_mean']:11.4f} {agg['w_L_mean']:9.3f} "
              f"{agg['w_L_p10']:8.3f} {agg['w_L_p90']:8.3f} "
              f"{(agg['residual_rms_mean'] if agg['residual_rms_mean'] is not None else float('nan')):8.5f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
