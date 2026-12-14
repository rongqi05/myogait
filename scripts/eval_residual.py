#!/usr/bin/env python3
"""Evaluate the frozen base policy with (and without) the trained residual head.

Like-for-like against the base: same seeds, same battery, same ``--base_noise_scale``
for the frozen policy.  The residual path calls exactly the same
``residual_policy.residual_mean`` / ``apply_residual`` used by the trainer, so a
zero-initialised head reproduces the base bit-exactly.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/eval_residual.py \
        --motion Stroke50/TVC03/BWA6_knee80 --head runs/residual_c2_cpu/residual_head.npz \
        --base_noise_scale 0.0 --seeds 0 1 2 3 4 5 6 7 --out runs/phaseC/eval_residual
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from _env_builder import build_eval_bundle, env_data, env_model
from eval_walk import make_policy_fn
from residual_policy import BETA_RES, apply_residual, feature_indices, features, residual_mean


def run_seed(bundle, head, seed, seconds, use_head, base_noise_scale):
    env = bundle.env
    model, data = env_model(env), env_data(env)
    idx = feature_indices(model)
    ts0 = bundle.agent_state.train_state
    policy = make_policy_fn(bundle.agent_conf,
                            deterministic=base_noise_scale == 0.0,
                            noise_scale=base_noise_scale)
    _apply = jax.jit(lambda u, d, b: apply_residual(u, d, b))
    _mean = jax.jit(lambda p, phi, b: residual_mean(p, phi, b))

    rng = jax.random.key(seed)
    obs = env.reset()
    ts = ts0
    n = int(round(seconds / float(env.dt)))
    t0 = None
    for _ in range(n):
        if t0 is None:
            t0 = float(data.time)
        rng, _rng = jax.random.split(rng)
        a, ts = policy(ts, obs, _rng)
        a = np.asarray(a, np.float32)
        if use_head:
            ref = env.th.get_current_traj_data(env._additional_carry, np)
            phi = features(model, data, idx,
                           ref_knee_r=float(ref.qpos[idx["knee_r"]]),
                           ref_knee_l=float(ref.qpos[idx["knee_l"]]),
                           alpha_f0=1.0)
            mu = np.asarray(_mean(head, jnp.asarray(phi)[None], BETA_RES))[0]
            a = np.asarray(_apply(jnp.asarray(a), jnp.asarray(mu), BETA_RES))
        obs, _r, _ab, done, _info = env.step(np.atleast_2d(a))
        if bool(np.asarray(done).reshape(-1)[0]):
            break
    dur = float(data.time) - float(t0)
    q = np.asarray(data.qpos, float)
    return {"seed": seed, "duration_s": round(dur, 2), "survived": bool(dur >= seconds - 0.1),
            "final_root_xy": [round(float(v), 2) for v in q[:2]]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", default="Stroke50/TVC03/BWA6_knee80")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--head", default="runs/residual_c2_cpu/residual_head.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--base_noise_scale", type=float, default=1.0,
                    help="noise multiplier of the frozen base policy (1.0 = as trained, 0.0 = deterministic)")
    ap.add_argument("--out", default="runs/phaseC/eval_residual")
    args = ap.parse_args()

    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.motion,
                               horizon=int(args.seconds * 100) + 20)
    head = {k: jnp.asarray(v) for k, v in np.load(args.head).items()} if Path(args.head).exists() else None

    out = {"base_noise_scale": args.base_noise_scale, "head": args.head, "motion": args.motion}
    for use_head in (False, True):
        if use_head and head is None:
            continue
        key = "residual" if use_head else "base"
        rows = []
        for s in args.seeds:
            r = run_seed(bundle, head, s, args.seconds, use_head, args.base_noise_scale)
            rows.append(r)
            print(f"{key:9s} seed {s}: dur={r['duration_s']:.2f} survived={r['survived']}", flush=True)
        out[key] = {"survived": sum(r["survived"] for r in rows), "n": len(rows), "rows": rows}
        print(f"== {key}: {out[key]['survived']}/{out[key]['n']} survived {args.seconds:.0f} s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(str(args.out) + ".json").write_text(json.dumps(out, indent=2))
    print("wrote", args.out + ".json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
