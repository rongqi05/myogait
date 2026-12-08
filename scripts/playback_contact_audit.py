#!/usr/bin/env python3
"""Check the playback's foot contacts, and whether the reference plays in real time.

Two questions, both answerable from an eval episode without touching the policy:

1. Do the gait events used for the phase analysis survive contact?  The phase
   split in ``knee_phase_alignment.py`` uses "foot horizontal speed < 0.15 m/s".
   That proxy can cut one real stance into several pieces -- the foot end keeps
   moving while the foot is loaded, because it rotates about the planted toe --
   and every extra piece inflates the step count and deflates the measured gait
   cycle.  So the count has to be checked against the contact *force*, which is
   ground truth inside the simulation.

2. Does the reference advance one second per second of simulation?  A policy can
   only imitate a cadence it is shown at the right rate, so this is checked
   before any statement about the policy's timing.

    .venv/bin/python scripts/playback_contact_audit.py \\
        --npz runs/patient_import/Stroke50/TVC03/BWA6/stochastic/stochastic_seed0.npz \\
        --npz runs/finetune_eval/TVC03_ft_lr5e-5/stochastic/stochastic_seed0.npz \\
        --out runs/reference_audit/playback_contacts
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FORCE_N = 20.0        # newtons of contact force that count as carrying load
SPEED_M_S = 0.15      # the proxy used by knee_phase_alignment.py
MERGE_GAP_S = 0.15    # two loaded intervals closer than this are one stance
MIN_STANCE_S = 0.10


def episodes(mask: np.ndarray, dt: float, gap_s: float = 0.0, min_s: float = 0.0):
    """[start, end] index pairs of True runs, optionally merged and filtered."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs = []
    start = prev = idx[0]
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


def summarise(runs, t, dt):
    if not runs:
        return {"n": 0}
    onsets = [round(float(t[s]), 3) for s, _ in runs]
    durs = [round(float((e - s + 1) * dt), 3) for s, e in runs]
    periods = np.diff(onsets) if len(onsets) > 1 else np.array([])
    span = float(t[-1] - t[0] + dt)
    return {
        "n": len(runs),
        "onsets_s": onsets,
        "durations_s": durs,
        "periods_s": [round(float(p), 3) for p in periods],
        "median_period_s": round(float(np.median(periods)), 3) if len(periods) else None,
        "loaded_fraction": round(float(sum(durs) / span), 3),
        "cadence_steps_per_min": round(60.0 / float(np.median(periods)), 1) if len(periods) else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", action="append", required=True)
    ap.add_argument("--out", required=True, help="output stem")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"rule_force_N": FORCE_N, "rule_speed_m_s": SPEED_M_S,
              "merge_gap_s": MERGE_GAP_S, "min_stance_s": MIN_STANCE_S, "episodes": {}}

    rows = []
    for path in args.npz:
        d = np.load(path, allow_pickle=True)
        t = np.asarray(d["time"], float)
        dt = float(np.median(np.diff(t)))
        name = f"{Path(path).resolve().parent.parent.name}/{Path(path).stem}"

        ref_step = np.asarray(d["ref_step"], float)
        sim = t - t[0]
        slope = float(np.polyfit(sim, ref_step, 1)[0])
        dsteps = np.diff(ref_step)
        lookahead = np.array([50, 100])           # 0.5 s and 1 s ahead at 100 Hz
        fut = {}
        for h in lookahead:
            idx = np.clip(np.arange(len(ref_step)) + h, 0, len(ref_step) - 1)
            fut[f"frames_{h}"] = {
                "available_fraction": round(float((np.arange(len(ref_step)) + h
                                                   < len(ref_step)).mean()), 3),
                "ref_advance_over_episode": int(ref_step[idx[-1]] - ref_step[0]) if len(idx) else 0,
            }

        rp = np.asarray(d["root_pos"], float)
        rq = np.asarray(d["ref_qpos"], float)
        v_pol = float(np.linalg.norm(np.diff(rp[:, :2], axis=0), axis=1).mean() / dt)
        v_ref = float(np.linalg.norm(np.diff(rq[:, :2], axis=0), axis=1).mean() / dt)

        ep = {
            "path": path,
            "dt_s": dt,
            "duration_s": round(float(sim[-1] + dt), 3),
            "reference_playback": {
                "ref_step_first_last": [int(ref_step[0]), int(ref_step[-1])],
                "slope_frames_per_sim_s": round(slope, 1),
                "expected_if_realtime_at_100hz": 100.0,
                "monotone": bool(np.all(dsteps >= 0)),
                "max_frames_per_control_step": int(dsteps.max()) if len(dsteps) else 0,
                "stalls": int((dsteps == 0).sum()),
                "reached_clip_end": bool(ref_step[-1] >= len(rq) - 1),
                "lookahead": fut,
            },
            "forward_speed": {"policy_m_s": round(v_pol, 3), "reference_m_s": round(v_ref, 3),
                              "ratio": round(v_pol / max(v_ref, 1e-9), 2)},
            "sides": {},
        }

        for side in ("left", "right"):
            force = np.asarray(d[f"contact_{side}_force"], float)
            speed = np.asarray(d[f"foot_{side}_speed"], float)
            flag = np.asarray(d[f"contact_{side}"], bool)

            truth = episodes(force > FORCE_N, dt, MERGE_GAP_S, MIN_STANCE_S)
            proxy_raw = episodes(speed < SPEED_M_S, dt, 0.0, MIN_STANCE_S)
            proxy_merged = episodes(speed < SPEED_M_S, dt, MERGE_GAP_S, MIN_STANCE_S)
            env_flag = episodes(flag, dt, MERGE_GAP_S, MIN_STANCE_S)

            s_truth = summarise(truth, t, dt)
            s_proxy = summarise(proxy_merged, t, dt)
            ep["sides"][side] = {
                "force": s_truth,
                "speed_raw": {**summarise(proxy_raw, t, dt),
                              "note": "one real stance split into this many pieces"},
                "speed_merged": s_proxy,
                "env_flag": summarise(env_flag, t, dt),
                "fragmentation": {
                    "raw_speed_pieces": summarise(proxy_raw, t, dt)["n"],
                    "true_stances": s_truth["n"],
                    "split_factor": round(summarise(proxy_raw, t, dt)["n"] / max(s_truth["n"], 1), 2),
                    "cycle_underestimate_factor": (
                        round(float(np.median([p for p in s_proxy.get("periods_s", [])] or [np.nan])) /
                              float(np.median(s_truth["periods_s"])), 3)
                        if s_proxy.get("periods_s") and s_truth.get("periods_s") else None),
                },
                "foot_speed_in_loaded_placements": {
                    "mean_m_s": round(float(speed[force > FORCE_N].mean()), 3),
                    "p95_m_s": round(float(np.percentile(speed[force > FORCE_N], 95)), 3),
                    "fraction_above_proxy_threshold": round(
                        float((speed[force > FORCE_N] > SPEED_M_S).mean()), 3),
                },
            }
            rows.append({
                "episode": name, "side": side,
                "true_stances": s_truth["n"],
                "force_median_period_s": s_truth["median_period_s"],
                "speed_pieces": summarise(proxy_raw, t, dt)["n"],
                "speed_raw_median_period_s": ep["sides"][side]["speed_raw"]["median_period_s"],
                "speed_merged_median_period_s": s_proxy["median_period_s"],
                "speed_in_loaded_mean_m_s": ep["sides"][side]["foot_speed_in_loaded_placements"]["mean_m_s"],
                "loaded_fraction_force": s_truth["loaded_fraction"],
                "loaded_fraction_speed": s_proxy["loaded_fraction"],
            })
        report["episodes"][name] = ep

    (out.with_suffix(".json")).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for name, ep in report["episodes"].items():
        pb = ep["reference_playback"]
        print(f"== {name}")
        print(f"  参考播放: {pb['slope_frames_per_sim_s']} 帧/仿真秒 (实时应为 100), "
              f"单调 {pb['monotone']}, 停顿 {pb['stalls']} 次, 到达片段末尾 {pb['reached_clip_end']}")
        print(f"  前进速度: 策略 {ep['forward_speed']['policy_m_s']} vs 参考 "
              f"{ep['forward_speed']['reference_m_s']} m/s (×{ep['forward_speed']['ratio']})")
        for side, s in ep["sides"].items():
            fr = s["fragmentation"]
            raw = s["speed_raw"]["median_period_s"]
            print(f"  {side:5}: 真实支撑 {fr['true_stances']} 次, 周期 {s['force']['median_period_s']} s | "
                  f"速度阈值切出 {fr['raw_speed_pieces']} 段 (×{fr['split_factor']})，"
                  f"不合并时周期 {raw} s，合并后 {s['speed_merged']['median_period_s']} s")
    print(f"\nwrote {out.with_suffix('.json')} and {out.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
