#!/usr/bin/env python3
"""Core figure for the right-knee reward A/B: same time axis, reference vs A vs B.

Top panel   right ``knee_angle_r`` from the GMR reference, arm A and arm B.
            Stance intervals of A are shaded, so support vs swing is readable.
Bottom      right foot vertical force of A and B, which is how stance was split.

Main figure is seed 0 (fixed in advance); the other seeds go to the supplement.

Run::

    PYTHONPATH=scripts .venv/bin/python scripts/plot_right_knee_ab.py \
        --root runs/right_knee_ab
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from playback_contact_audit import FORCE_N, MERGE_GAP_S, MIN_STANCE_S, episodes

COLORS = {"frozen": "#7f7f7f", "A": "#1f77b4", "B": "#d62728"}


def stance_mask(force: np.ndarray, dt: float) -> np.ndarray:
    mask = np.zeros(len(force), bool)
    for a, b in episodes(force > FORCE_N, dt, MERGE_GAP_S, MIN_STANCE_S):
        mask[a : b + 1] = True
    return mask


def load(root: Path, arm: str, seed: int):
    npz = root / arm / "stochastic" / f"stochastic_seed{seed}.npz"
    if not npz.exists():
        return None
    r = np.load(npz)
    return {
        "t": np.asarray(r["time"], float),
        "qpos": np.asarray(r["qpos"], float),
        "ref_qpos": np.asarray(r["ref_qpos"], float),
        "force": np.asarray(r["contact_right_force"], float),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/right_knee_ab")
    ap.add_argument("--out_dir", default="reports/figures")
    ap.add_argument("--main_seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joints = json.loads((root / "joints.json").read_text())
    knee = joints["knee_angle_r_qpos_addr"]

    data = {arm: load(root, arm, args.main_seed) for arm in ("frozen", "A", "B")}
    if any(v is None for v in data.values()):
        raise SystemExit("missing npz for the main seed")
    t0 = data["A"]["t"][0]
    dt = float(np.median(np.diff(data["A"]["t"])))

    fig, ax = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True,
                           gridspec_kw={"height_ratios": [2.1, 1.0]})

    ref = np.rad2deg(data["A"]["ref_qpos"][:, knee])
    ax[0].plot(data["A"]["t"] - t0, ref, color="k", lw=2.6, label="GMR reference")
    for arm in ("frozen", "A", "B"):
        ax[0].plot(data[arm]["t"] - t0, np.rad2deg(data[arm]["qpos"][:, knee]),
                   color=COLORS[arm], lw=1.4,
                   label=f"{arm}" + ("" if arm != "frozen" else " (checkpoint_12500)"),
                   alpha=0.9)
    st = stance_mask(data["A"]["force"], dt)
    ax[0].fill_between(data["A"]["t"] - t0, *ax[0].get_ylim(), where=st, step="mid",
                       color="0.85", alpha=0.55, zorder=0, label="A right-leg stance")
    ax[0].set_ylabel("right knee angle (deg)\nMimicReward joint `knee_angle_r`")
    ax[0].legend(loc="upper right", fontsize=9, ncol=2)
    ax[0].set_title(
        f"Right-knee tracking, TVC03/BWA6, stochastic seed {args.main_seed}, "
        "same time axis and same protocol")
    ax[0].grid(alpha=0.25)

    for arm in ("A", "B"):
        ax[1].plot(data[arm]["t"] - t0, data[arm]["force"], color=COLORS[arm],
                   lw=1.2, label=f"{arm} right foot force")
    ax[1].axhline(FORCE_N, color="k", ls=":", lw=1.0, label=f"stance threshold {FORCE_N:.0f} N")
    ax[1].set_ylabel("right foot\nvertical force (N)")
    ax[1].set_xlabel("time since episode start (s)")
    ax[1].legend(loc="upper right", fontsize=9)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    p1 = out_dir / "right_knee_ab_seed0.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    print(f"wrote {p1}")

    # supplement: every available seed, knee traces only
    seeds = sorted({int(p.stem.replace("stochastic_seed", ""))
                    for p in (root / "A" / "stochastic").glob("stochastic_seed*.npz")})
    ncol, nrow = 4, int(np.ceil(len(seeds) / 4))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.6 * nrow), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for k, s in enumerate(seeds):
        a = load(root, "A", s)
        axk = axes[k]
        if a is None:
            axk.set_axis_off()
            continue
        tt = a["t"] - a["t"][0]
        axk.plot(tt, np.rad2deg(a["ref_qpos"][:, knee]), "k", lw=2.2, label="reference")
        for arm in ("frozen", "A", "B"):
            d = load(root, arm, s)
            if d is not None:
                axk.plot(d["t"] - d["t"][0], np.rad2deg(d["qpos"][:, knee]),
                         color=COLORS[arm], lw=1.0, label=arm)
        axk.set_title(f"seed {s}", fontsize=9)
        axk.grid(alpha=0.25)
        if k % ncol == 0:
            axk.set_ylabel("knee_angle_r (deg)")
    for axk in axes[len(seeds):]:
        axk.set_axis_off()
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Right knee, all evaluated seeds (supplement)")
    fig.tight_layout()
    p2 = out_dir / "right_knee_ab_allseeds.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    print(f"wrote {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
