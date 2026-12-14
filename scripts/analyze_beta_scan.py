#!/usr/bin/env python3
"""Summarise the action-noise-scale scan (A2).

Reads the ``stochastic_seed*.json/npz`` written by ``eval_walk.py --noise_scale``
and reports, per arm and beta: completion count, fall times, the fraction of
control steps whose sampled action saturates at the +1 clip, the mean of
``clip(u, 0, 1)`` (a positive-muscle-excitation proxy), and the lateral drift.

Also computes Wilson 95 % intervals for the 32 unseen-seed pass rates.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/analyze_beta_scan.py
"""

from __future__ import annotations

import argparse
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


def collect(pattern: str) -> dict:
    files = sorted(glob.glob(pattern))
    if not files:
        return {}
    reasons, durs, sat, clip_pos, lat, dist = [], [], [], [], [], []
    for f in files:
        m = json.load(open(f))
        if "seed" not in m:
            continue
        npz = np.load(f.replace(".json", ".npz"))
        ctrl = np.asarray(npz["ctrl"], float)
        reasons.append(m["reason"])
        durs.append(float(m["duration_s"]))
        sat.append(float(m.get("ctrl_saturation_fraction", float("nan"))))
        clip_pos.append(float(np.clip(ctrl, 0.0, 1.0).mean()))
        lat.append(float(m["max_lateral_deviation"]))
        dist.append(float(m["forward_distance"]))
    n = len(reasons)
    done = sum(1 for r in reasons if r == "clip_end")
    return {
        "n": n,
        "completed": done,
        "completion_rate": round(done / n, 3) if n else None,
        "fall_times_noise": [r for r in reasons if r != "clip_end"],
        "fall_time_mean": round(float(np.mean([d for d, r in zip(durs, reasons) if r != "clip_end"])), 2)
        if any(r != "clip_end" for r in reasons) else None,
        "ctrl_saturation_fraction": round(float(np.nanmean(sat)), 3),
        "mean_clip_u_0_1": round(float(np.mean(clip_pos)), 4),
        "mean_lateral_deviation": round(float(np.mean(lat)), 3),
        "mean_forward_distance": round(float(np.mean(dist)), 3),
        "session_noise_scale": sorted({round(json.load(open(f))["noise_scale"], 3) for f in files if "noise_scale" in json.load(open(f))}),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/beta_scan")
    ap.add_argument("--arms", nargs="+", default=["frozen", "phase2c200", "arm2a400"])
    ap.add_argument("--betas", nargs="+", default=["0.00", "0.25", "0.50", "0.75", "1.00"])
    ap.add_argument("--out", default="runs/beta_scan/summary.json")
    args = ap.parse_args()

    report = {"scan": {}, "new32": {}}
    print(f"{'arm':12s} {'beta':>5s} {'n':>3s} {'done':>5s} {'fall_t':>7s} "
          f"{'sat_frac':>9s} {'clip01':>7s} {'lat':>6s}")
    for arm in args.arms:
        report["scan"][arm] = {}
        for b in args.betas:
            r = collect(f"{args.root}/b{b}_{arm}/stochastic/stochastic_seed*.json")
            if not r:
                continue
            report["scan"][arm][b] = r
            print(f"{arm:12s} {b:>5s} {r['n']:>3d} {r['completed']:>3d}/{r['n']:<2d} "
                  f"{str(r['fall_time_mean']):>7s} {r['ctrl_saturation_fraction']:9.3f} "
                  f"{r['mean_clip_u_0_1']:7.4f} {r['mean_lateral_deviation']:6.2f}")

    print("\n== 32 unseen seeds (100..131) ==")
    for arm in ("phase2c200", "arm2a400"):
        r = collect(f"{args.root}/new32_{arm}/stochastic/stochastic_seed*.json")
        if not r:
            continue
        lo, hi = wilson(r["completed"], r["n"])
        r["wilson95"] = [round(lo, 3), round(hi, 3)]
        report["new32"][arm] = r
        print(f"{arm:12s} n={r['n']} completed={r['completed']} "
              f"rate={r['completion_rate']:.3f} Wilson95=[{lo:.3f}, {hi:.3f}] "
              f"mean_d={r['mean_forward_distance']} lat={r['mean_lateral_deviation']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\nwrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
