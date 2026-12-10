#!/usr/bin/env python3
"""How much did a finetune actually move the policy weights?

The Phase 2B arms looked "ineffective" until this was measured: after 100 PPO
updates (128 k transitions, 0.006 % of the original 2.05e9-step budget) the
relative parameter change was only ~0.3 %, and `residual_gate_init=-2.0` keeps
the residual branch's action authority near 12 %.  Quoting "the reward change
did not change behaviour" without this number would be an evidence-strength error.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \
        scripts/phase2b_weight_delta.py artifacts/checkpoints/checkpoint_12500 \
            runs/finetune/<run>/checkpoints/<id>/checkpoint_<step> [...]
"""
from __future__ import annotations

import sys

import numpy as np

from _env_builder import build_eval_bundle

MOTION = "Stroke50/TVC03/BWA6_knee80"


def leaves(tree, prefix=""):
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from leaves(value, f"{prefix}/{key}")
    else:
        yield prefix, np.asarray(tree)


def params(checkpoint: str) -> dict:
    bundle = build_eval_bundle(checkpoint_path=checkpoint, motion_path=MOTION)
    return dict(leaves(bundle.agent_state.train_state.params))


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    base = params(argv[1])
    print(f"baseline {argv[1]}: {len(base)} parameter leaves")
    for ckpt in argv[2:]:
        arm = params(ckpt)
        num = den = 0.0
        per_leaf = {}
        for key, value in base.items():
            delta = np.asarray(arm[key], float) - np.asarray(value, float)
            num += float((delta ** 2).sum())
            den += float((np.asarray(value, float) ** 2).sum())
            per_leaf[key] = float(np.abs(delta).max())
        print(f"\n{ckpt}")
        print(f"  ||dtheta||/||theta|| = {np.sqrt(num / den):.3e}")
        for key in sorted(per_leaf):
            if "res_gate" in key or key.endswith("proj/kernel"):
                print(f"  max|d| {key} = {per_leaf[key]:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
