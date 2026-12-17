#!/usr/bin/env python3
"""Phase C2 Step 3 summary: 32-unseen-seed battery for the residual policy.

Reads the per-seed ``{mode}_seed*.json/npz`` written by ``eval_walk.py`` (both
``stochastic`` and ``deterministic`` runs; ``--residual_head`` for the residual
arm) and reports, per condition:

* completion ``k/N`` and its Wilson 95 % interval (completion == reached
  ``clip_end`` without a physical fall, the Phase A2 convention);
* median / mean survival time and the fall-time mean for the non-completed
  seeds;
* mean forward distance and lateral deviation;
* right-knee stance excursion and touchdown-to-most-extended time (own contact
  intervals, self-contained), for the episodes that reached a stance cycle;
* residual usage stats when available (``residual_rms_mean``,
  ``residual_saturation_fraction``).

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/summarize_c2.py \
        --arms residual_b1=runs/phaseC2/eval/knee80_res_b1 frozen_b1=runs/phaseC2/eval/knee80_frozen_b1 \
        --out reports/phaseC2/eval_32seeds_summary.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


FORCE_N = 20.0
MERGE_GAP_S = 0.15
MIN_STANCE_S = 0.10


def _episodes(mask, dt, gap_s=0.0, min_s=0.0):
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


def _stance_mask(force: np.ndarray, dt: float) -> np.ndarray:
    mask = np.zeros(len(force), bool)
    for a, b in _episodes(force > FORCE_N, dt, MERGE_GAP_S, MIN_STANCE_S):
        mask[a : b + 1] = True
    return mask


def _own_contact_stats(knee: np.ndarray, mask: np.ndarray, fps: float) -> dict:
    """Knee excursion and time-to-most-extended over the replay's own stance cycles."""
    c = np.asarray(mask, bool)
    hs = np.flatnonzero(~c[:-1] & c[1:]) + 1
    to = np.flatnonzero(c[:-1] & ~c[1:]) + 1
    ranges, times = [], []
    for a, b in zip(hs[:-1], hs[1:]):
        toes = to[(to > a) & (to < b)]
        if not len(toes) or (b - a) < 30:
            continue
        seg = knee[a : int(toes[0]) + 1]
        ranges.append(float(seg.max() - seg.min()))
        times.append(float(np.argmin(seg)) / fps)
    return {"ranges": ranges, "times": times, "n": len(ranges),
            "range_mean": float(np.mean(ranges)) if ranges else float("nan"),
            "time_mean": float(np.mean(times)) if times else float("nan")}


def _knee_stats(npz_path: Path, knee_adr: int) -> dict:
    d = np.load(npz_path)
    if "contact_right_force" not in d.files:
        return {}
    q = np.asarray(d["qpos"], float)
    if q.shape[0] < 30:
        return {}
    knee = q[:, knee_adr]
    mask = _stance_mask(np.asarray(d["contact_right_force"], float), 0.01)
    st = _own_contact_stats(knee, mask, 100.0)
    return {"knee_range_deg": float(np.degrees(st["range_mean"])) if st["n"] else float("nan"),
            "knee_time_s": st["time_mean"], "n_cycles": st["n"]}


def seed_files(directory: str) -> list[str]:
    """Per-seed JSONs of either evaluation mode (``{mode}_seed{seed}.json``)."""
    files = []
    for pattern in ("*_seed*.json", "*/[a-z]*_seed*.json"):
        files.extend(glob.glob(f"{directory}/{pattern}"))
    return sorted(set(files))


def arm_stats(directory: str, knee_adr: int = 66, battery: float = 8.0) -> dict | None:
    files = seed_files(directory)
    if not files:
        return None
    rows = []
    for f in files:
        m = json.load(open(f))
        crit = m.get("criteria", {}) or {}
        dur = float(m["duration_s"])
        # "completed" = reached the end of the clip (short reference) or survived
        # the whole battery (long reference) without a physical fall / anomaly /
        # state override.  Anything else (including the strict lateral-speed
        # criteria) is reported separately and does not change completion.
        clip_end_success = m["reason"] in ("clip_end", "clip_end_success")
        survived = clip_end_success or (dur >= battery - 0.1)
        completed = bool(survived and crit.get("no_physical_fall", True)
                         and crit.get("no_numeric_anomaly", True)
                         and crit.get("no_reset_or_state_override", True))
        row = {
            "seed": m.get("seed"),
            "reason": m["reason"],
            "completed": completed,
            "clip_end": bool(clip_end_success),
            "clean_clip": bool(m.get("clip_completed_without_failure", False)),
            "duration_s": dur,
            "forward_distance": float(m.get("forward_distance", float("nan"))),
            "lateral_dev": float(m.get("max_lateral_deviation", float("nan"))),
            "heading_max": float(m.get("max_heading_error_deg", float("nan"))),
            "ctrl_sat": float(m.get("ctrl_saturation_fraction", float("nan"))),
            "reward_sum": float(m.get("reward_sum", float("nan"))),
        }
        for key in ("residual_rms_mean", "residual_saturation_fraction", "residual_absmax"):
            if key in m:
                row[key] = float(m[key])
        rows.append(row)

    n = len(rows)
    comp = sum(r["completed"] for r in rows)
    lo, hi = wilson(comp, n)
    durs = np.array([r["duration_s"] for r in rows])
    comp_dur = [r["duration_s"] for r in rows if r["completed"]]
    fell = [r for r in rows if not r["completed"]]

    knee_ranges, knee_times = [], []
    for f, r in zip(files, rows):
        if r["duration_s"] < 2.5:
            continue
        ks = _knee_stats(Path(f).with_suffix(".npz"), knee_adr)
        if ks.get("n_cycles"):
            knee_ranges.append(ks["knee_range_deg"])
            knee_times.append(ks["knee_time_s"])

    out = {
        "n": n,
        "completed": comp,
        "completion_rate": round(comp / n, 4),
        "wilson95": [round(lo, 4), round(hi, 4)],
        "median_duration_s": round(float(np.median(durs)), 2),
        "mean_duration_s": round(float(np.mean(durs)), 2),
        "mean_duration_completed_s": round(float(np.mean(comp_dur)), 2) if comp_dur else None,
        "n_fell": len(fell),
        "fall_duration_mean_s": round(float(np.mean([r["duration_s"] for r in fell])), 2) if fell else None,
        "mean_forward_distance": round(float(np.mean([r["forward_distance"] for r in rows])), 3),
        "mean_forward_completed": round(float(np.mean([r["forward_distance"] for r in rows if r["completed"]])), 3) if comp else None,
        "mean_lateral_deviation": round(float(np.mean([r["lateral_dev"] for r in rows])), 3),
        "mean_heading_error_max_deg": round(float(np.mean([r["heading_max"] for r in rows])), 1),
        "mean_ctrl_saturation": round(float(np.mean([r["ctrl_sat"] for r in rows])), 4),
        "rewards": sorted({r["reason"] for r in rows}),
    }
    if knee_ranges:
        out["knee_stance_range_deg_mean"] = round(float(np.mean(knee_ranges)), 2)
        out["knee_stance_range_deg_median"] = round(float(np.median(knee_ranges)), 2)
        out["knee_time_to_extended_s_mean"] = round(float(np.mean(knee_times)), 3)
        out["knee_episodes"] = len(knee_ranges)
    if any("residual_rms_mean" in r for r in rows):
        out["residual_rms_mean"] = round(float(np.nanmean([r.get("residual_rms_mean", np.nan) for r in rows])), 4)
        out["residual_saturation_fraction"] = round(
            float(np.nanmean([r.get("residual_saturation_fraction", np.nan) for r in rows])), 4)
    out["rows"] = rows
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="name=directory pairs")
    ap.add_argument("--knee_adr", type=int, default=66)
    ap.add_argument("--battery", type=float, default=8.0, help="evaluation battery length in seconds")
    ap.add_argument("--out", default="reports/phaseC2/eval_32seeds_summary.json")
    ap.add_argument("--csv", default="reports/phaseC2/eval_32seeds_perseed.csv")
    args = ap.parse_args()

    report = {}
    print(f"{'arm':22s} {'done':>7s} {'rate':>6s} {'wilson95':>17s} {'med_t':>6s} "
          f"{'fwd':>6s} {'lat':>6s} {'kneeROM':>8s} {'t_ext':>6s}")
    for spec in args.arms:
        name, directory = spec.split("=", 1)
        st = arm_stats(directory, args.knee_adr, args.battery)
        if st is None:
            print(f"{name:22s} (no files in {directory})")
            continue
        report[name] = st
        print(f"{name:22s} {st['completed']}/{st['n']:<5d} {st['completion_rate']:6.3f} "
              f"[{st['wilson95'][0]:.3f}, {st['wilson95'][1]:.3f}] "
              f"{st['median_duration_s']:6.2f} {st['mean_forward_distance']:6.2f} "
              f"{st['mean_lateral_deviation']:6.2f} "
              f"{st.get('knee_stance_range_deg_mean', float('nan')):8.2f} "
              f"{st.get('knee_time_to_extended_s_mean', float('nan')):6.2f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    all_rows = [{"arm": name, **r} for name, st in report.items() for r in st["rows"]]
    if all_rows:
        fields = []
        for row in all_rows:
            fields.extend([k for k in row if k not in fields])
        with open(args.csv, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_rows)
    print("wrote", args.out, "and", args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
