#!/usr/bin/env python3
"""Phase B multi-patient summary: survival at a fixed 8 s battery, per patient.

Two of the three references are longer than 8 s, so "clip_end" is not the right
success word here: the battery is "survive 8 s of the reference without a
physical fall".  A short reference (TVC03, 6.75 s) ends as clip_end which also
counts as survived.

Usage:
    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/summarize_phase_b.py
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np

HORIZON = 8.0
PATIENTS = ("TVC03_knee80", "TVC33", "TVC39")
TRAIN = {"TVC03_knee80", "TVC33"}
HELD_OUT = {"TVC39"}


def arm_stats(directory: str) -> dict | None:
    files = sorted(glob.glob(f"{directory}/stochastic/stochastic_seed*.json"))
    if not files:
        return None
    ms = [json.load(open(f)) for f in files]
    survived = sum(1 for m in ms if m["duration_s"] >= HORIZON - 0.1)
    return {
        "n": len(ms),
        "survived_8s": survived,
        "rate": round(survived / len(ms), 3),
        "mean_duration": round(float(np.mean([m["duration_s"] for m in ms])), 2),
        "mean_lateral": round(float(np.mean([m["max_lateral_deviation"] for m in ms])), 2),
        "mean_forward": round(float(np.mean([m["forward_distance"] for m in ms])), 2),
        "n_negative_forward": sum(1 for m in ms if m["forward_distance"] < 0),
        "reasons": sorted({m["reason"] for m in ms}),
    }


def main() -> int:
    arms = []
    for arm in ("E1", "E2"):
        for ck in ("12700", "12900"):
            arms.append((f"{arm}@{ck}", {p: arm_stats(f"runs/phaseB/{arm}_{ck}_{p}") for p in PATIENTS}))
    print(f"{'arm':10s} {'update':>6s} " + " ".join(f"{p:>16s}" for p in PATIENTS) + "   train  held-out")
    report = {}
    for name, per in arms:
        cells = []
        for p in PATIENTS:
            s = per[p]
            cells.append(f"{s['survived_8s']}/8 lat{s['mean_lateral']:.2f}" if s else "-")
        tr = [per[p]["rate"] for p in PATIENTS if p in TRAIN and per[p]]
        ho = [per[p]["rate"] for p in PATIENTS if p in HELD_OUT and per[p]]
        print(f"{name:10s} {name.split('@')[1]:>6s} " + " ".join(f"{c:>16s}" for c in cells)
              + f"   {np.mean(tr):5.2f}  {np.mean(ho):5.2f}")
        report[name] = per
    print("\n(per-cell: survived the 8 s battery / 8 seeds, mean lateral deviation m)")
    json.dump(report, open("runs/phaseB/summary.json", "w"), indent=2)
    print("wrote runs/phaseB/summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
