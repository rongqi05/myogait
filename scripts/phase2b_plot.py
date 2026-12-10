#!/usr/bin/env python3
"""Overview figure for the Phase 2B arms: episode duration and lateral drift per seed.

Left panel: how far each episode got (grey = physical fall, coloured = clip_end).
Right panel: peak lateral deviation, the quantity that separates "walks" from
"falls" on this reference.  Bars are grouped by seed so paired seeds line up.

Usage::

    .venv/bin/python scripts/phase2b_plot.py --arms frozen:runs/right_knee_fix/knee80 \
        arm1:runs/phase2b/arm1_12600 arm2:runs/phase2b/arm2_12600 \
        --out runs/phase2b/arms_overview.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = tuple(range(8))
HATCHES = ("", "//", "..", "xx")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="label:dir_with_<mode>/seed json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Phase 2B arms on Stroke50/TVC03/BWA6_knee80")
    args = ap.parse_args()

    arms = []
    for spec in args.arms:  # noqa: E501
        label, d = spec.split(":", 1)
        rows = []
        for s in SEEDS:
            js = Path(d) / "stochastic" / f"stochastic_seed{s}.json"
            rows.append(json.loads(js.read_text()) if js.exists() else None)
        arms.append((label, rows))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    w = 0.8 / len(arms)
    x = np.arange(len(SEEDS))
    for i, (label, rows) in enumerate(arms):
        dur = [r["duration_s"] if r else 0.0 for r in rows]
        lat = [r["max_lateral_deviation"] if r else np.nan for r in rows]
        done = [bool(r and r["reason"] == "clip_end") for r in rows]
        colours = ["#2b8cbe" if d else "#b0b0b0" for d in done]
        hatch = HATCHES[i % len(HATCHES)]
        axes[0].bar(x + i * w, dur, width=w, color=colours, edgecolor="k", linewidth=0.4,
                    hatch=hatch, label=label)
        axes[1].bar(x + i * w, lat, width=w, color=colours, edgecolor="k", linewidth=0.4,
                    hatch=hatch)
        for s, (dv, r) in enumerate(zip(dur, rows)):
            if r and r["reason"] != "clip_end":
                axes[0].text(s + i * w, dv + 0.1, f"{dv:.1f}", ha="center", va="bottom",
                             fontsize=6, rotation=90)
    axes[0].axhline(6.75, ls="--", lw=1, color="k")
    axes[0].set_ylabel("episode duration [s]")
    axes[0].set_title("how far each episode got (dashed = clip end 6.75 s)")
    axes[1].axhline(0.9, ls="--", lw=1, color="tab:red")
    axes[1].set_ylabel("peak lateral deviation [m]")
    axes[1].set_title("lateral drift (red = 0.9 m, separates walks from falls)")
    for ax in axes:
        ax.set_xticks(x + w * (len(arms) - 1) / 2)
        ax.set_xticklabels([f"s{s}" for s in SEEDS])
        ax.grid(alpha=0.3, axis="y")
    axes[1].legend(fontsize=8, title="hatch = arm;  blue = clip_end, grey = fall",
                   loc="upper left", framealpha=0.95)
    fig.suptitle(args.title)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
