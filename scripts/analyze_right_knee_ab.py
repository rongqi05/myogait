#!/usr/bin/env python3
"""Right-knee tracking A/B: per-seed metrics, summary tables and the core figure.

Compares three arms evaluated with the identical protocol (stochastic sampling,
seeds 0-7, ``--seconds 8 --horizon 800``, start frame 0) on the frozen
Stroke50/TVC03/BWA6 GMR reference:

    frozen  official checkpoint_12500 (descriptive baseline only)
    A       fine-tuned checkpoint_12600, lambda_right = 0.00
    B       fine-tuned checkpoint_12600, lambda_right = 0.15

The main measurement is the same-timestamp, same-joint error of the model hinge
``knee_angle_r``.  Stance and swing are split with the repository's audited
foot-contact rule (force > 20 N, gaps < 0.15 s merged, runs < 0.10 s dropped).

Run::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \
        scripts/analyze_right_knee_ab.py --root runs/right_knee_ab
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import mujoco

from _env_builder import build_eval_bundle, env_model
from playback_contact_audit import FORCE_N, MERGE_GAP_S, MIN_STANCE_S, episodes

ARMS = ("frozen", "A", "B")
PRIMARY_SEEDS = (0, 1, 2)
CONFIRM_SEEDS = (3, 4, 5, 6, 7)
TARGET_REDUCTION = 0.20


def _knee_addr(model, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid < 0:
        raise SystemExit(f"joint {name!r} not found")
    return int(model.jnt_qposadr[jid])


def _site_id(model, name: str) -> int:
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    if sid < 0:
        raise SystemExit(f"site {name!r} not found")
    return int(sid)


def _stance_mask(force: np.ndarray, dt: float) -> np.ndarray:
    """Frames inside a load-carrying stance, using the audited fuse/filter rule."""
    mask = np.zeros(len(force), dtype=bool)
    for a, b in episodes(force > FORCE_N, dt, MERGE_GAP_S, MIN_STANCE_S):
        mask[a : b + 1] = True
    return mask


def _unload_events(force: np.ndarray, dt: float) -> int:
    """Number of loaded intervals - the count of weight-off / weight-on cycles."""
    return len(episodes(force > FORCE_N, dt, MERGE_GAP_S, MIN_STANCE_S))


def _left_toe_clearance(model, data, qpos: np.ndarray, site: int) -> np.ndarray:
    """Left toe height per frame, from forward kinematics of the recorded qpos."""
    z = np.empty(len(qpos))
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        z[i] = float(data.site_xpos[site][2])
    return z - z.min()


def analyse_seed(npz: Path, meta: dict, model, data, knee_r: int, knee_l: int,
                 site_ltoe: int) -> dict:
    rec = np.load(npz)
    t = np.asarray(rec["time"], float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    qpos = np.asarray(rec["qpos"], float)
    ref_qpos = np.asarray(rec["ref_qpos"], float)
    force_r = np.asarray(rec["contact_right_force"], float)
    force_l = np.asarray(rec["contact_left_force"], float)

    sim_r = np.rad2deg(qpos[:, knee_r])
    ref_r = np.rad2deg(ref_qpos[:, knee_r])
    sim_l = np.rad2deg(qpos[:, knee_l])
    ref_l = np.rad2deg(ref_qpos[:, knee_l])

    stance = _stance_mask(force_r, dt)
    swing = ~stance
    err = sim_r - ref_r

    def _rmse(mask):
        return float(np.sqrt(np.mean(err[mask] ** 2))) if np.any(mask) else float("nan")

    corr = float(np.corrcoef(sim_r, ref_r)[0, 1]) if np.std(sim_r) > 0 and np.std(ref_r) > 0 else float("nan")
    toe = _left_toe_clearance(model, data, qpos, site_ltoe)

    row = {
        "arm": meta["arm"],
        "seed": int(meta["seed"]),
        "checkpoint": meta["checkpoint"],
        "n_steps": int(len(t)),
        "duration_s": float(t[-1] - t[0]),
        "reason": meta["reason"],
        "reached_clip_end": bool(meta["clip_ended"]),
        "knee_rmse_all_deg": _rmse(np.ones(len(err), bool)),
        "knee_rmse_stance_deg": _rmse(stance),
        "knee_rmse_swing_deg": _rmse(swing),
        "knee_bias_all_deg": float(np.mean(err)),
        "knee_bias_stance_deg": float(np.mean(err[stance])) if np.any(stance) else float("nan"),
        "knee_bias_swing_deg": float(np.mean(err[swing])) if np.any(swing) else float("nan"),
        "knee_min_stance_deg": float(np.min(sim_r[stance])) if np.any(stance) else float("nan"),
        "knee_ref_min_stance_deg": float(np.min(ref_r[stance])) if np.any(stance) else float("nan"),
        "knee_peak_swing_deg": float(np.max(sim_r[swing])) if np.any(swing) else float("nan"),
        "knee_ref_peak_swing_deg": float(np.max(ref_r[swing])) if np.any(swing) else float("nan"),
        "knee_rom_sim_deg": float(sim_r.max() - sim_r.min()),
        "knee_rom_ref_deg": float(ref_r.max() - ref_r.min()),
        "knee_corr": corr,
        "left_knee_rmse_all_deg": float(np.sqrt(np.mean((sim_l - ref_l) ** 2))),
        "left_knee_rom_sim_deg": float(sim_l.max() - sim_l.min()),
        "left_knee_rom_ref_deg": float(ref_l.max() - ref_l.min()),
        "left_toe_peak_clearance_m": float(toe.max()),
        "left_unload_events": _unload_events(force_l, dt),
        "right_stance_events": _unload_events(force_r, dt),
        "stance_fraction": float(np.mean(stance)),
        "forward_distance_m": float(meta["forward_distance"]),
        "avg_forward_speed_m_s": float(meta["avg_forward_speed"]),
        "max_lateral_offset_m": float(meta["max_lateral_deviation"]),
        "max_tilt_deg": float(max(meta["max_tilt_pelvis_deg"], meta["max_tilt_torso_deg"])),
    }
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/right_knee_ab")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--motion_path", default="Stroke50/TVC03/BWA6")
    ap.add_argument("--out_dir", default="runs/right_knee_ab")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.motion_path)
    model = env_model(bundle.env)
    data = mujoco.MjData(model)
    knee_r = _knee_addr(model, "knee_angle_r")
    knee_l = _knee_addr(model, "knee_angle_l")
    site_ltoe = _site_id(model, "left_toes_mimic")
    print(f"knee_angle_r qpos addr={knee_r}  knee_angle_l={knee_l}  nq={model.nq}")
    (out_dir / "joints.json").write_text(json.dumps({
        "knee_angle_r_qpos_addr": knee_r,
        "knee_angle_l_qpos_addr": knee_l,
        "left_toe_site": "left_toes_mimic",
        "nq": int(model.nq),
        "force_threshold_n": FORCE_N,
        "merge_gap_s": MERGE_GAP_S,
        "min_stance_s": MIN_STANCE_S,
    }, indent=2))

    rows = []
    errs = {}
    for arm in ARMS:
        for seed in PRIMARY_SEEDS + CONFIRM_SEEDS:
            npz = root / arm / "stochastic" / f"stochastic_seed{seed}.npz"
            js = npz.with_suffix(".json")
            if not npz.exists() or not js.exists():
                print(f"missing {npz}")
                continue
            meta = json.loads(js.read_text()) | {"arm": arm, "seed": seed}
            rows.append(analyse_seed(npz, meta, model, data, knee_r, knee_l, site_ltoe))
            errs[(arm, seed)] = np.load(npz)["qpos"][:, knee_r] - np.load(npz)["ref_qpos"][:, knee_r]
            r = rows[-1]
            print(f"{arm:6s} seed {seed}: rmse={r['knee_rmse_all_deg']:6.2f}  "
                  f"stance={r['knee_rmse_stance_deg']:6.2f}  swing={r['knee_rmse_swing_deg']:6.2f}  "
                  f"dur={r['duration_s']:.2f}s  {r['reason']}")

    # Paired comparison on the common valid window: if one arm ends early, the
    # two error traces are still compared over the same first N steps, so an
    # early fall cannot make its RMSE look better by truncation.
    for row in rows:
        seed, arm = row["seed"], row["arm"]
        other = "B" if arm == "A" else "A"
        mine = errs.get((arm, seed))
        theirs = errs.get((other, seed))
        if mine is None or theirs is None:
            row["knee_rmse_common_deg"] = float("nan")
            row["common_window_steps"] = 0
            continue
        m = min(len(mine), len(theirs))
        row["knee_rmse_common_deg"] = float(np.sqrt(np.mean(np.rad2deg(mine[:m]) ** 2)))
        row["common_window_steps"] = int(m)

    fields = list(rows[0].keys())
    with (out_dir / "per_seed.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summary = build_summary(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_summary_csv(summary, out_dir / "summary.csv")
    print(json.dumps(summary["headline"], indent=2))
    return 0


def _mean(vals):
    vals = [v for v in vals if v == v]
    return float(np.mean(vals)) if vals else float("nan")


def build_summary(rows: list[dict]) -> dict:
    by = {(r["arm"], r["seed"]): r for r in rows}

    def pair_block(seeds):
        out = {"seeds": list(seeds), "per_seed": []}
        for s in seeds:
            a, b = by.get(("A", s)), by.get(("B", s))
            if not a or not b:
                continue
            d = a["knee_rmse_all_deg"] - b["knee_rmse_all_deg"]
            out["per_seed"].append({
                "seed": s,
                "A_rmse": a["knee_rmse_all_deg"],
                "B_rmse": b["knee_rmse_all_deg"],
                "A_rmse_common": a["knee_rmse_common_deg"],
                "B_rmse_common": b["knee_rmse_common_deg"],
                "common_window_steps": a["common_window_steps"],
                "delta": d,
                "relative": d / a["knee_rmse_all_deg"] if a["knee_rmse_all_deg"] else float("nan"),
                "A_duration": a["duration_s"],
                "B_duration": b["duration_s"],
                "A_reason": a["reason"],
                "B_reason": b["reason"],
            })
        out["A_mean_rmse"] = _mean([p["A_rmse"] for p in out["per_seed"]])
        out["B_mean_rmse"] = _mean([p["B_rmse"] for p in out["per_seed"]])
        out["mean_delta"] = _mean([p["delta"] for p in out["per_seed"]])
        out["mean_relative_reduction"] = _mean([p["relative"] for p in out["per_seed"]])
        out["pooled_relative_reduction"] = (
            out["mean_delta"] / out["A_mean_rmse"] if out["A_mean_rmse"] else float("nan")
        )
        out["n_improved"] = sum(1 for p in out["per_seed"] if p["delta"] > 0)
        out["A_mean_rmse_common"] = _mean([p["A_rmse_common"] for p in out["per_seed"]])
        out["B_mean_rmse_common"] = _mean([p["B_rmse_common"] for p in out["per_seed"]])
        out["pooled_relative_reduction_common"] = (
            (out["A_mean_rmse_common"] - out["B_mean_rmse_common"]) / out["A_mean_rmse_common"]
            if out["A_mean_rmse_common"] else float("nan")
        )
        out["A_completion"] = _mean([1.0 if by[("A", p["seed"])]["reached_clip_end"] else 0.0
                                     for p in out["per_seed"]])
        out["B_completion"] = _mean([1.0 if by[("B", p["seed"])]["reached_clip_end"] else 0.0
                                     for p in out["per_seed"]])
        return out

    arms = {}
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        arms[arm] = {
            "n_seeds": len(sub),
            "knee_rmse_all_deg": _mean([r["knee_rmse_all_deg"] for r in sub]),
            "knee_rmse_stance_deg": _mean([r["knee_rmse_stance_deg"] for r in sub]),
            "knee_rmse_swing_deg": _mean([r["knee_rmse_swing_deg"] for r in sub]),
            "knee_bias_stance_deg": _mean([r["knee_bias_stance_deg"] for r in sub]),
            "knee_bias_swing_deg": _mean([r["knee_bias_swing_deg"] for r in sub]),
            "knee_min_stance_deg": _mean([r["knee_min_stance_deg"] for r in sub]),
            "knee_peak_swing_deg": _mean([r["knee_peak_swing_deg"] for r in sub]),
            "knee_rom_sim_deg": _mean([r["knee_rom_sim_deg"] for r in sub]),
            "knee_corr": _mean([r["knee_corr"] for r in sub]),
            "left_knee_rmse_all_deg": _mean([r["left_knee_rmse_all_deg"] for r in sub]),
            "left_knee_rom_sim_deg": _mean([r["left_knee_rom_sim_deg"] for r in sub]),
            "left_toe_peak_clearance_m": _mean([r["left_toe_peak_clearance_m"] for r in sub]),
            "left_unload_events": _mean([r["left_unload_events"] for r in sub]),
            "forward_distance_m": _mean([r["forward_distance_m"] for r in sub]),
            "avg_forward_speed_m_s": _mean([r["avg_forward_speed_m_s"] for r in sub]),
            "max_lateral_offset_m": _mean([r["max_lateral_offset_m"] for r in sub]),
            "duration_s": _mean([r["duration_s"] for r in sub]),
            "completion_rate": _mean([1.0 if r["reached_clip_end"] else 0.0 for r in sub]),
        }

    completed = tuple(
        sorted({
            s for s in PRIMARY_SEEDS + CONFIRM_SEEDS
            if by.get(("A", s), {}).get("reached_clip_end") and by.get(("B", s), {}).get("reached_clip_end")
        })
    )
    primary = pair_block(PRIMARY_SEEDS)
    confirm = pair_block(CONFIRM_SEEDS)
    allpairs = pair_block(PRIMARY_SEEDS + CONFIRM_SEEDS)
    both_completed = pair_block(completed)
    ref_row = arms["frozen"]
    headline = {
        "A_mean_rmse_deg": primary["A_mean_rmse"],
        "B_mean_rmse_deg": primary["B_mean_rmse"],
        "relative_reduction_primary": primary["pooled_relative_reduction"],
        "relative_reduction_confirm": confirm["pooled_relative_reduction"],
        "relative_reduction_all8": allpairs["pooled_relative_reduction"],
        "target_reduction": TARGET_REDUCTION,
        "target_met_primary": bool(primary["pooled_relative_reduction"] >= TARGET_REDUCTION),
        "target_met_all8": bool(allpairs["pooled_relative_reduction"] >= TARGET_REDUCTION),
        "A_completion_all8": allpairs["A_completion"],
        "B_completion_all8": allpairs["B_completion"],
        "frozen_mean_rmse_deg": ref_row["knee_rmse_all_deg"],
        "frozen_duration_s": ref_row["duration_s"],
        "frozen_completion": ref_row["completion_rate"],
    }
    return {"arms": arms, "primary_0_2": primary, "confirm_3_7": confirm,
            "all_0_7": allpairs, "both_completed_seeds": both_completed,
            "headline": headline}


def write_summary_csv(summary: dict, path: Path) -> None:
    rows = []
    for arm, vals in summary["arms"].items():
        r = {"arm": arm}
        r.update({k: v for k, v in vals.items()})
        rows.append(r)
    keys = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
