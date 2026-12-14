#!/usr/bin/env python3
"""Did the trained policy learn to *read* the three new observation dims?

Weight norms alone are ambiguous (a small row can still be well-scaled after the
input normaliser).  This measures the action sensitivity directly, on states taken
from a real rollout: perturb one observation dim by +1 (i.e. one normalised unit)
and record how much the deterministic action moves.

Reference scales used in the report:
  * one old dim (median over 60 sampled dims)  -> typical sensitivity
  * the three new dims, individually and together

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/obs2421_sensitivity.py \
        --checkpoint runs/.../checkpoint_199 --capture runs/obs2421/capture_at199/BWA6_knee80/seed0.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from _env_builder import build_eval_bundle

MOTION = "Stroke50/TVC03/BWA6_knee80"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--capture", default="runs/obs2421/capture_at199/BWA6_knee80/seed0.npz")
    ap.add_argument("--frames", type=int, nargs="+", default=[30, 100, 150])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=MOTION)
    net = bundle.agent_conf.network
    ts = bundle.agent_state.train_state

    def policy(obs):
        # mutable=["run_stats"] keeps the normaliser's in-place update legal; the
        # returned stats are discarded so every probe sees the same frozen stats
        out = net.apply({"params": ts.params, "run_stats": ts.run_stats},
                        jnp.atleast_2d(obs), mutable=["run_stats"])
        y = out[0] if isinstance(out, tuple) else out
        pi = y[0]
        return pi.mode()

    act = jax.jit(policy)
    cap = np.load(args.capture)
    obs_all = np.asarray(cap["c_obs"], float)
    n = obs_all.shape[1]
    rng = np.random.default_rng(0)
    old_dims = rng.choice(np.arange(n - 3), size=60, replace=False)

    rows = []
    for frame in args.frames:
        base_obs = obs_all[min(frame, len(obs_all) - 1)]
        base = np.asarray(act(base_obs))
        rec = {"frame": int(frame)}
        deltas_old = []
        for d in old_dims:
            o = base_obs.copy()
            o[d] += 1.0
            deltas_old.append(float(np.abs(np.asarray(act(o)) - base).mean()))
        rec["old_dim_sensitivity_median"] = float(np.median(deltas_old))
        rec["old_dim_sensitivity_p90"] = float(np.percentile(deltas_old, 90))
        for j, name in enumerate(("dx_local", "dy_local", "dyaw")):
            o = base_obs.copy()
            o[n - 3 + j] += 1.0
            rec[f"new_{name}_sensitivity"] = float(np.abs(np.asarray(act(o)) - base).mean())
            o2 = base_obs.copy()
            o2[n - 3 + j] -= 1.0
            rec[f"new_{name}_sensitivity_neg"] = float(np.abs(np.asarray(act(o2)) - base).mean())
        o = base_obs.copy()
        o[n - 3:] += 1.0
        rec["new_all_sensitivity"] = float(np.abs(np.asarray(act(o)) - base).mean())
        rec["ratio_new_all_over_old_median"] = rec["new_all_sensitivity"] / max(
            rec["old_dim_sensitivity_median"], 1e-12)
        rows.append(rec)
        print(json.dumps(rec, indent=1))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rows, indent=2))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
