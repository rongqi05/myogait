#!/usr/bin/env python3
"""Expand a 2418-dim checkpoint so the policy can consume the 3 root-feedback dims.

Option A of `reports/hemiparetic_adaptation_summary.md`: give the policy a closed
loop on the root's horizontal position and heading, appended as the last three
observation dims (``dx_local, dy_local, dyaw``, see
``patches/0002-obs-local-root-xy-yaw-feedback.patch``).  The observation grows
2418 -> 2421, so the first layer of *both* actor and critic must grow three input
columns and the observation normaliser must grow three entries.

Design of the expansion (keeps the starting policy bit-identical):

* new input columns are exactly 0.0, so with the new dims normalised to their
  own z-score the initial action distribution is unchanged only if those z-scores
  are 0 too -- they are not, so this is *not* an identity mapping.  What is
  guaranteed is that every pre-existing weight is preserved bit for bit and the
  three new inputs contribute nothing but a bias-free linear read-out that
  training has to learn from scratch.  Gate 0 verifies the stronger statement:
  with all three new inputs pinned to 0 the rollout is bit-identical to the
  frozen checkpoint.
* ``run_stats`` var for the new dims is seeded positive (0.25^2, 0.25^2, 0.35^2)
  so the first normalisation never divides by ~0.  The checkpoint's ``count`` is
  huge, so Welford updates leave those values essentially frozen for the whole
  finetune -- the seeded scale is what the policy sees.
* ``opt_state`` leaves that carry a 2418-long axis are padded with zeros as well,
  otherwise the restored optimiser would not match the expanded params.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/expand_ckpt_obs.py \
        --src artifacts/checkpoints/checkpoint_12500 \
        --out_dir runs/finetune/ckpt_12500_obs2421
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

OLD_DIM = 2418
NEW_DIM = 2421
EXTRA_VAR = (0.25 ** 2, 0.25 ** 2, 0.35 ** 2)


class _AgentConf:
    """Minimal stand-in so UnifiedCheckpointManager can serialise the config item."""

    def __init__(self, config):
        self.config = config


def expand_leaf(x, old_dim: int, new_dim: int):
    """Append `new_dim - old_dim` zero rows/columns along the axis of length `old_dim`."""
    arr = np.asarray(x)
    if arr.ndim == 0 or old_dim not in arr.shape:
        return x
    axis = arr.shape.index(old_dim)
    pad_width = [(0, 0)] * arr.ndim
    pad_width[axis] = (0, new_dim - old_dim)
    out = np.pad(arr, pad_width, mode="constant", constant_values=0.0).astype(arr.dtype)
    return jnp.asarray(out)


def expand_tree(tree, path="", report=None):
    if isinstance(tree, dict):
        return {k: expand_tree(v, f"{path}/{k}", report) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(expand_tree(v, f"{path}[{i}]", report) for i, v in enumerate(tree))
    arr = np.asarray(tree)
    if arr.ndim and OLD_DIM in arr.shape:
        if report is not None:
            report.append((path, tuple(arr.shape)))
        return expand_leaf(tree, OLD_DIM, NEW_DIM)
    return tree


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--out_dir", default="runs/finetune/ckpt_12500_obs2421")
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (defaults to source)")
    args = ap.parse_args()

    from musclemimic.algorithms.common.checkpoint_manager import UnifiedCheckpointManager
    from musclemimic.runner.eval_utils import load_checkpoint

    config, agent_state, _ = load_checkpoint(args.src)
    step = args.step if args.step is not None else int(str(Path(args.src).name).split("_")[-1])

    ts = agent_state.train_state
    report: list[tuple[str, tuple[int, ...]]] = []
    params = expand_tree(ts.params, "", report)
    opt_state = expand_tree(ts.opt_state, "", report)

    run_stats = dict(ts.run_stats)
    key = "RunningMeanStd_0"
    rs = dict(run_stats[key])
    mean = np.asarray(rs["mean"], float)
    var = np.asarray(rs["var"], float)
    if mean.shape[-1] != OLD_DIM:
        raise SystemExit(f"unexpected normaliser width {mean.shape[-1]}, expected {OLD_DIM}")
    rs["mean"] = jnp.asarray(np.concatenate([mean, np.zeros(3)]).astype(mean.dtype))
    rs["var"] = jnp.asarray(np.concatenate([var, np.asarray(EXTRA_VAR)]).astype(var.dtype))
    run_stats[key] = rs
    print(f"normaliser count={float(np.asarray(rs['count'])):.3e} (frozen scale for new dims)")

    from musclemimic.algorithms import PPOAgentState

    train_state = ts.replace(params=params, opt_state=opt_state, run_stats=run_stats)
    new_state = PPOAgentState(train_state=train_state)

    # The checkpoint carries its own config; the obs layout must travel with it so
    # that `build_eval_bundle` rebuilds a 2421-dim env without extra flags.
    config.experiment.env_params.goal_params.enable_root_xy_yaw_feedback = True

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mgr = UnifiedCheckpointManager(str(out_dir), max_to_keep=1, async_save=False)
    path = mgr.save_checkpoint(step, _AgentConf(config), new_state)
    print(f"saved {path}")

    print(f"expanded {len(report)} leaves by 3 along the {OLD_DIM}-axis:")
    for name, shape in report:
        print(f"  {name} {shape}")

    summary = {
        "source": str(Path(args.src).resolve()),
        "step": step,
        "old_dim": OLD_DIM,
        "new_dim": NEW_DIM,
        "expanded_leaves": [{"path": n, "shape": list(s)} for n, s in report],
        "extra_var": list(EXTRA_VAR),
        "enable_root_xy_yaw_feedback": True,
    }
    (out_dir / "expand_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out_dir / "expand_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
