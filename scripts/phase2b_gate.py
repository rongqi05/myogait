#!/usr/bin/env python3
"""Phase 2B walking gate: score a candidate checkpoint against the frozen baseline.

Both arms must share the same reference, mode, horizon, start frame and muscle
strength; only the checkpoint may differ.  The pre-registered Phase 2B walking
criteria (see reports/hemiparetic_adaptation_log.md) are:

    G1  >= 6/8 seeds reach clip_end (physical_fall / other reasons are failures)
    G2  mean forward distance over the completed seeds >= 1.50 m, i.e. 85 % of the
        reference clip's own displacement (1.769 m over 6.75 s).  The earlier 1.9 m
        was longer than the reference itself and is withdrawn; v_policy / v_ref
        stays reported as the reference-relative indicator.
    G3  every completed seed stays within the BWA6 baseline's own envelope:
        max lateral deviation <= 0.80 m and max heading error <= 68 deg.
        (The original "heading < 30 deg" was unsatisfiable: the accepted BWA6
        baseline itself runs at 28-68 deg over 8/8 completed seeds, see
        reports/hemiparetic_adaptation_log.md.)  v_policy / v_ref is still
        reported but is no longer a pass condition.
    G4  the official imitation return is not materially below the frozen arm
        (mean reward_sum over completed seeds, warning only)

`v_ref` is taken from the retargeted reference clip itself (net root
displacement / clip duration), so it is independent of either policy.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/phase2b_gate.py \
        --cand_root runs/phase2b --cand_arm arm1_12600 --label phase2b_arm1 \
        --out_dir runs/phase2b/gate_arm1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SEEDS = tuple(range(8))
PROTOCOL_KEYS = ("motion_path", "mode", "horizon", "target_seconds", "start_step",
                 "f0_left", "f0_right", "f0_left_upper", "f0_left_lower",
                 "f0_right_upper", "f0_right_lower", "perturbation")
GATE_COMPLETION = 6
GATE_DISTANCE_M = 1.50  # 0.85 x the reference displacement (1.769 m)
V_RATIO_BAND = (0.85, 1.15)          # reported only
LATERAL_LIMIT_M = 0.80                # calibrated on the accepted BWA6 baseline (worst 0.74)
HEADING_LIMIT_DEG = 68.0              # calibrated on the accepted BWA6 baseline (worst 68)


def load(root: Path, arm: str, seed: int) -> dict | None:
    js = root / arm / "stochastic" / f"stochastic_seed{seed}.json"
    return json.loads(js.read_text()) if js.exists() else None


def ref_speed(meta: dict) -> tuple[float, str]:
    """Net root displacement of the reference clip / clip duration."""
    path = meta.get("motion_file") or str(
        Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr" / f"{meta['motion_path']}.npz")
    d = np.load(path)
    q = np.asarray(d["qpos"], float)
    dt = float(meta["control_dt"])
    return float(np.linalg.norm(q[-1, :2] - q[0, :2]) / ((len(q) - 1) * dt)), path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen_root", default="runs/right_knee_fix")
    ap.add_argument("--frozen_arm", default="knee80")
    ap.add_argument("--cand_root", required=True)
    ap.add_argument("--cand_arm", required=True)
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    arms = {"frozen": (Path(args.frozen_root), args.frozen_arm),
            "candidate": (Path(args.cand_root), args.cand_arm)}
    data, protocol = {}, {}
    for arm, (root, name) in arms.items():
        data[arm] = {s: m for s in SEEDS if (m := load(root, name, s)) is not None}
        if not data[arm]:
            print(f"no episodes found for {arm} under {root / name}")
            return 1
        protocol[arm] = {k: data[arm][min(data[arm])].get(k) for k in PROTOCOL_KEYS}

    mismatch = {k: (protocol["frozen"][k], protocol["candidate"][k]) for k in PROTOCOL_KEYS
                if protocol["frozen"][k] != protocol["candidate"][k]}
    if mismatch:
        print("PROTOCOL MISMATCH, refusing to compare:", json.dumps(mismatch, indent=1))
        return 2

    v_ref, ref_path = ref_speed(data["frozen"][min(data["frozen"])])
    _, cand_ref_path = ref_speed(data["candidate"][min(data["candidate"])])
    if Path(ref_path).resolve() != Path(cand_ref_path).resolve():
        print("REFERENCE MISMATCH, refusing to compare:", ref_path, cand_ref_path)
        return 2
    ref_sha = hashlib.sha256(Path(ref_path).read_bytes()).hexdigest()
    rows = []
    for seed in SEEDS:
        for arm in ("frozen", "candidate"):
            m = data[arm].get(seed)
            if m is None:
                rows.append(dict(arm=arm, seed=seed, reason="missing", v_ref_m_s=round(v_ref, 4)))
                continue
            completed = m["reason"] == "clip_end"
            rows.append(dict(
                arm=arm, seed=seed, reason=m["reason"], completed=int(completed),
                duration_s=round(float(m["duration_s"]), 3),
                forward_distance_m=round(float(m["forward_distance"]), 3),
                avg_forward_speed_m_s=round(float(m["avg_forward_speed"]), 3),
                v_ref_m_s=round(v_ref, 4),
                v_ratio=round(float(m["avg_forward_speed"]) / v_ref, 3),
                max_heading_error_deg=round(float(m["max_heading_error_deg"]), 1),
                max_lateral_deviation_m=round(float(m["max_lateral_deviation"]), 3),
                max_tilt_deg=round(max(float(m["max_tilt_pelvis_deg"]),
                                       float(m["max_tilt_torso_deg"])), 1),
                reward_sum=round(float(m["reward_sum"]), 1),
                walks_along_reference=int(completed
                                         and m["max_lateral_deviation"] <= LATERAL_LIMIT_M
                                         and m["max_heading_error_deg"] <= HEADING_LIMIT_DEG),
            ))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "perseed.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    def sel(arm, key):
        return [r for r in rows if r["arm"] == arm and r.get(key)]

    summary = {"label": args.label, "v_ref_m_s": round(v_ref, 4), "reference_npz": ref_path,
               "reference_sha256": ref_sha,
               "protocol": protocol["candidate"], "checkpoints": {
                   arm: data[arm][min(data[arm])]["checkpoint"] for arm in arms}}
    for arm in ("frozen", "candidate"):
        done = sel(arm, "completed")
        summary[arm] = {
            "n_completed": len(done),
            "seeds_completed": [r["seed"] for r in done],
            "mean_forward_distance_m": round(float(np.mean([r["forward_distance_m"] for r in done])), 3)
            if done else None,
            "mean_v_ratio": round(float(np.mean([r["v_ratio"] for r in done])), 3) if done else None,
            "n_walks_along_reference": sum(r["walks_along_reference"] for r in done),
            "mean_reward_completed": round(float(np.mean([r["reward_sum"] for r in done])), 1)
            if done else None,
            "fall_times_s": {r["seed"]: r["duration_s"] for r in rows
                             if r["arm"] == arm and r["reason"] != "clip_end" and r["reason"] != "missing"},
        }
    c, f = summary["candidate"], summary["frozen"]
    g1 = c["n_completed"] >= GATE_COMPLETION
    g2 = (c["mean_forward_distance_m"] or 0.0) >= GATE_DISTANCE_M
    # pre-registered wording: every completed episode must stay inside the BWA6 envelope
    g3 = bool(c["n_completed"] > 0 and c["n_walks_along_reference"] == c["n_completed"])
    g4 = (c["mean_reward_completed"] is not None and f["mean_reward_completed"] is not None
          and c["mean_reward_completed"] >= 0.9 * f["mean_reward_completed"])
    summary["gates"] = {
        "G1_completion_ge_6_of_8": g1,
        "G2_mean_distance_ge_1.50m": g2,
        "G3_completed_seeds_within_bwa6_envelope": g3,
        "G4_reward_not_below_frozen": g4,
        "all_passed": bool(g1 and g2 and g3 and g4),
    }
    (out / "gate.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"{'arm':10s} {'seed':>4s} {'reason':>14s} {'dur':>5s} {'dist':>5s} {'v':>5s} "
          f"{'v/vref':>6s} {'head':>5s} {'lat':>5s} {'rew':>6s}")
    for r in rows:
        if r.get("reason") == "missing":
            print(f"{r['arm']:10s} {r['seed']:4d} {'missing':>14s}")
            continue
        print(f"{r['arm']:10s} {r['seed']:4d} {r['reason']:>14s} {r['duration_s']:5.2f} "
              f"{r['forward_distance_m']:5.2f} {r['avg_forward_speed_m_s']:5.3f} {r['v_ratio']:6.2f} "
              f"{r['max_heading_error_deg']:5.1f} {r['max_lateral_deviation_m']:5.2f} {r['reward_sum']:6.1f}")
    print(f"\nv_ref = {v_ref:.4f} m/s; gates: " + json.dumps(summary["gates"]))
    print(f"wrote {out / 'perseed.csv'} and {out / 'gate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
