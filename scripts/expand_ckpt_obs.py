#!/usr/bin/env python3
"""Expand a 2418-dim checkpoint so the policy can consume the 3 root-feedback dims.

Option A of `reports/hemiparetic_adaptation_summary.md`: give the policy a closed
loop on the root's horizontal position and heading, appended as the last three
observation dims (``dx_local, dy_local, dyaw``, see
``patches/0002-obs-local-root-xy-yaw-feedback.patch``).  The observation grows
2418 -> 2421, so the first layer of *both* actor and critic must grow three input
columns and the observation normaliser must grow three entries.

Design of the expansion (keeps the starting policy bit-identical):

* new input columns are 0.0 by default.  That makes the expansion an exact
  identity (Gate 0 verifies the rollout is bit-identical to the frozen
  checkpoint), but it also means the channel has to grow from zero: with Muon
  and lr 3e-5 the three rows only reached 0.5 % of the original rows' rms after
  600 updates, and the policy's action sensitivity to them was 0.45 % of a
  typical old dim's.  ``--init_scale`` therefore seeds the three rows with
  Gaussian noise of that rms (e.g. 3.5e-3 = 10 % of the typical row), which makes
  the channel live from step 0 at the cost of the exact-identity property; use
  ``scripts/obs2421_sensitivity.py`` to check how live it is before training.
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


def expand_tree(tree, path="", report=None, init_scale=0.0, rng=None, is_param=None):
    """Pad 2418-long axes with 3 entries.  ``is_param`` gates the random init so
    that only *model parameters* get a nonzero seed, never optimiser buffers."""
    if isinstance(tree, dict):
        return {k: expand_tree(v, f"{path}/{k}", report, init_scale, rng, is_param)
                for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(expand_tree(v, f"{path}[{i}]", report, init_scale, rng, is_param)
                          for i, v in enumerate(tree))
    arr = np.asarray(tree)
    if arr.ndim and OLD_DIM in arr.shape:
        if report is not None:
            report.append((path, tuple(arr.shape)))
        out = expand_leaf(tree, OLD_DIM, NEW_DIM)
        if init_scale > 0 and is_param and path.endswith("kernel"):
            pad = np.asarray(out, float)
            axis = arr.shape.index(OLD_DIM)
            noise = rng.normal(0.0, init_scale, size=np.asarray(pad).shape)
            idx = [slice(None)] * arr.ndim
            idx[axis] = slice(OLD_DIM, NEW_DIM)
            pad[tuple(idx)] = noise[tuple(idx)]
            return jnp.asarray(pad.astype(np.asarray(out).dtype))
        return out
    return tree


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--out_dir", default="runs/finetune/ckpt_12500_obs2421")
    ap.add_argument("--step", type=int, default=None, help="checkpoint step (defaults to source)")
    ap.add_argument("--init_scale", type=float, default=0.0,
                    help="rms of the Gaussian used for the three new input rows (0.0 = exact identity)")
    ap.add_argument("--init_seed", type=int, default=0)
    args = ap.parse_args()

    from musclemimic.algorithms.common.checkpoint_manager import UnifiedCheckpointManager
    from musclemimic.runner.eval_utils import load_checkpoint

    config, agent_state, _ = load_checkpoint(args.src)
    step = args.step if args.step is not None else int(str(Path(args.src).name).split("_")[-1])

    ts = agent_state.train_state
    report: list[tuple[str, tuple[int, ...]]] = []
    rng = np.random.default_rng(args.init_seed)
    params = expand_tree(ts.params, "", report, args.init_scale, rng, is_param=True)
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
        "init_scale": args.init_scale,
        "init_seed": args.init_seed,
        "enable_root_xy_yaw_feedback": True,
    }
    (out_dir / "expand_summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out_dir / "expand_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
