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
NEW_DIMS = 3  # the root xy/yaw feedback appended by patch 0002


def leaves(tree, prefix=""):
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from leaves(value, f"{prefix}/{key}")
    else:
        yield prefix, np.asarray(tree)


def params(checkpoint: str) -> dict:
    bundle = build_eval_bundle(checkpoint_path=checkpoint, motion_path=MOTION)
    return dict(leaves(bundle.agent_state.train_state.params))


def new_input_rows(ckpt: str, n_new: int) -> dict:
    """Norm of the freshly added input columns vs the pre-existing rows.

    For a checkpoint expanded from 2418 to 2418+n_new dims, the first layer's
    kernel has shape (2418+n_new, hidden).  The last n_new rows started at exactly
    zero, so their norm after training is a direct measure of "did the policy
    learn to read the new observations" -- independent of the rest of the weights.
    """
    params = params_of(ckpt)
    out = {}
    for key, value in params.items():
        if "block0" not in key or not key.endswith("kernel"):
            continue
        arr = np.asarray(value, float)
        if arr.ndim != 2 or arr.shape[0] != 2418 + n_new:
            continue  # first layer only
        new_rows = arr[-n_new:]
        old_rows = arr[:-n_new]
        out[key] = {
            "new_rows_norm": float(np.linalg.norm(new_rows)),
            "new_rows_rms": float(np.sqrt((new_rows ** 2).mean())),
            "old_rows_rms": float(np.sqrt((old_rows ** 2).mean())),
            "ratio_new_over_old_rms": float(
                np.sqrt((new_rows ** 2).mean()) / max(np.sqrt((old_rows ** 2).mean()), 1e-12)
            ),
        }
    return out


def params_of(ckpt: str) -> dict:
    return dict(leaves(build_eval_bundle(checkpoint_path=ckpt, motion_path=MOTION).agent_state.train_state.params))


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
            ref = np.asarray(value, float)
            got = np.asarray(arm[key], float)
            if got.shape[0] == ref.shape[0] + NEW_DIMS:
                # expanded checkpoint: the new inputs start at zero, so compare the
                # shared prefix and report the new rows separately below
                got = got[: ref.shape[0]]
            elif got.shape != ref.shape:
                print(f"  SKIP {key}: shape {got.shape} vs {ref.shape}")
                continue
            delta = got - ref
            num += float((delta ** 2).sum())
            den += float((ref ** 2).sum())
            per_leaf[key] = float(np.abs(delta).max())
        print(f"\n{ckpt}")
        print(f"  ||dtheta||/||theta|| = {np.sqrt(num / den):.3e}")
        for key in sorted(per_leaf):
            if "res_gate" in key or key.endswith("proj/kernel"):
                print(f"  max|d| {key} = {per_leaf[key]:.3e}")
        for key, info in new_input_rows(ckpt, NEW_DIMS).items():
            print(f"  NEW-COLS {key}: rms {info['new_rows_rms']:.3e} vs old {info['old_rows_rms']:.3e} "
                  f"(ratio {info['ratio_new_over_old_rms']:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
