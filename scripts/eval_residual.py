#!/usr/bin/env python3
"""Evaluate a Phase-C2 residual head with the *same* rollout code as the baselines.

A thin driver around ``eval_walk.rollout``: it passes the residual head (plus its
feature normaliser and beta) into the frozen walk, so all the metrics used
throughout this project (forward distance, v/v_ref, lateral deviation, heading
error, right-knee stance excursion and touchdown-to-extension delay, residual
``||da||_rms`` and saturation rate) are produced by the identical code path as
the base-policy runs and can be compared like for like.

Per-seed JSON/NPZ land in ``<out>/<arm>/`` with the eval_walk layout, plus a
combined ``<out>.json`` with the aggregate statistics (Wilson 95 % completion
interval, median survival, etc.).

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/eval_residual.py \
        --motion_path Stroke50/TVC03/BWA6_knee80 --head runs/residual_c2_mjx/run_b1/residual_head_u300.npz \
        --arm residual --noise_scale 1.0 --seeds 100 101 ... --seconds 8 --horizon 800 --f0_left_lower 1.0 \
        --out runs/phaseC2/eval/knee80_res_b1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_walk import rollout
from summarize_c2 import arm_stats, wilson


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--motion_path", default="Stroke50/TVC03/BWA6_knee80")
    ap.add_argument("--head", default=None, help="residual head .npz (omit for the base arm)")
    ap.add_argument("--arm", default="residual", help="sub-directory name (residual / base)")
    ap.add_argument("--mode", choices=("stochastic", "deterministic"), default="stochastic")
    ap.add_argument("--noise_scale", type=float, default=1.0,
                    help="base-policy noise multiplier: 0.0 = deterministic base, 1.0 = PPO sampling")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--horizon", type=int, default=800)
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--f0_left_lower", type=float, default=1.0)
    ap.add_argument("--out", default="runs/phaseC2/eval/residual")
    args = ap.parse_args()

    out_dir = Path(args.out) / args.arm
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for seed in args.seeds:
        r = rollout(
            checkpoint=args.checkpoint,
            motion_path=args.motion_path,
            mode=args.mode,
            seed=seed,
            out_dir=out_dir,
            seconds=args.seconds,
            start_step=args.start_step,
            horizon=args.horizon,
            f0_left_lower=args.f0_left_lower,
            noise_scale=args.noise_scale,
            residual_head=args.head,
        )
        rows.append(r)
        print(f"[{args.arm}] seed {seed}: reason={r['reason']:18s} dur={r['duration_s']:5.2f}s "
              f"fwd={r['forward_distance']:5.2f} lat={r['max_lateral_deviation']:4.2f} "
              f"res_rms={r.get('residual_rms_mean', float('nan')):.4f}", flush=True)

    st = arm_stats(str(out_dir), knee_adr=66, battery=args.seconds)
    if st is None:
        raise SystemExit(f"no per-seed JSON in {out_dir} (mode={args.mode})")
    st["config"] = {
        "checkpoint": args.checkpoint, "motion_path": args.motion_path, "head": args.head,
        "mode": args.mode, "noise_scale": args.noise_scale, "seconds": args.seconds,
        "horizon": args.horizon, "start_step": args.start_step, "f0_left_lower": args.f0_left_lower,
    }
    if st["n"]:
        lo, hi = wilson(st["completed"], st["n"])
        st["wilson95"] = [round(lo, 4), round(hi, 4)]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(str(args.out) + ".json").write_text(json.dumps(st, indent=2))
    print(f"\n== {args.arm}: {st['completed']}/{st['n']} completed "
          f"({st['completion_rate']:.1%}, Wilson95 {st['wilson95']}), "
          f"median {st['median_duration_s']} s, mean fwd {st['mean_forward_distance']} m, "
          f"mean lat {st['mean_lateral_deviation']} m")
    print("wrote", str(args.out) + ".json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
