"""Build a MyoFullBody evaluation environment the same way `fullbody/eval.py` does.

The official entrypoint does not expose its environment construction as a
function, so this module mirrors the relevant calls (checkpoint load, temporal
parameters, terminal-state defaults, task factory, agent alignment) without
modifying the upstream source tree.

Upstream code is imported from ``external/MuscleMimic``; set ``PYTHONPATH``
accordingly (see README).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from fullbody._eval_terminal import apply_eval_terminal_defaults
from loco_mujoco.task_factories import TaskFactory
from musclemimic.algorithms import PPOJax
from musclemimic.runner.eval_utils import (
    align_agent_state,
    apply_temporal_params,
    apply_trajectory_selection,
    load_checkpoint,
)


@dataclass
class EvalBundle:
    env: Any
    agent_conf: Any
    agent_state: Any
    config: Any
    metadata: Any


def _resolve_hf_endpoint() -> None:
    # huggingface.co is not reachable from this host; the mirror serves the same
    # public repos. Only used when an environment variable is not already set.
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def build_eval_bundle(
    checkpoint_path: str,
    motion_path: str | None = None,
    motion_group: str | None = None,
    start_step: int = 0,
    traj_index: int = 0,
    use_mujoco: bool = True,
    strict_termination: bool = False,
    terminal_state_type: str | None = None,
    terminal_state_params: dict[str, float] | None = None,
    horizon: int | None = None,
    reward_params_override: dict[str, Any] | None = None,
) -> EvalBundle:
    _resolve_hf_endpoint()

    config, agent_state, metadata = load_checkpoint(checkpoint_path)
    OmegaConf.set_struct(config, False)
    config.experiment.env_params = config.experiment.env_params.copy()

    # Evaluation-time overrides that the official entrypoint performs.
    config.experiment.env_params["headless"] = True
    if horizon is not None:
        # The checkpoint was trained with horizon=1000 control steps, which is
        # exactly 10.0 s at dt=0.01. Raising it lets the acceptance criterion be
        # our own 10 s clock instead of the environment's training truncation.
        config.experiment.env_params["horizon"] = int(horizon)
    apply_trajectory_selection(config, traj_index, start_step)
    config.experiment.env_params.th_params["start_from_random_step"] = False
    apply_temporal_params(config)

    if motion_path is not None:
        config.experiment.task_factory.params.amass_dataset_conf.rel_dataset_path = [motion_path]
        config.experiment.task_factory.params.amass_dataset_conf.dataset_group = None
    elif motion_group is not None:
        config.experiment.task_factory.params.amass_dataset_conf.dataset_group = motion_group

    play_env_params = OmegaConf.to_container(config.experiment.env_params, resolve=True)
    if reward_params_override:
        merged_reward = dict(play_env_params.get("reward_params") or {})
        merged_reward.update(reward_params_override)
        play_env_params["reward_params"] = merged_reward
    apply_eval_terminal_defaults(play_env_params, config, strict_termination)
    if terminal_state_type is not None:
        play_env_params["terminal_state_type"] = terminal_state_type
    if terminal_state_params is not None:
        merged = dict(play_env_params.get("terminal_state_params") or {})
        merged.update(terminal_state_params)
        play_env_params["terminal_state_params"] = merged

    if use_mujoco and "Mjx" in play_env_params.get("env_name", ""):
        play_env_params["env_name"] = play_env_params["env_name"].replace("Mjx", "")

    factory = TaskFactory.get_factory_cls(config.experiment.task_factory.name)
    task_params = OmegaConf.to_container(config.experiment.task_factory.params, resolve=True)
    env = factory.make(**{**play_env_params, **task_params})

    agent_conf = PPOJax.init_agent_conf(env, config)
    agent_state = align_agent_state(agent_state, agent_conf)
    return EvalBundle(env=env, agent_conf=agent_conf, agent_state=agent_state, config=config, metadata=metadata)


def env_data(env: Any):
    """Return the concrete MuJoCo MjData regardless of wrapper depth."""
    cur = env
    while cur is not None:
        if hasattr(cur, "data") and hasattr(getattr(cur, "data"), "qpos"):
            return cur.data
        cur = getattr(cur, "env", None)
    raise RuntimeError("could not locate MjData on environment")


def env_model(env: Any):
    cur = env
    while cur is not None:
        if hasattr(cur, "model") and hasattr(getattr(cur, "model"), "nq"):
            return cur.model
        cur = getattr(cur, "env", None)
    raise RuntimeError("could not locate MjModel on environment")


# Which actuator_* array element is the peak isometric force F0 of a MuJoCo
# muscle actuator.  Established empirically, not assumed: scaling gainprm[:, 2]
# by 0.7 scales the active force by exactly 0.700 at a=0.2/0.5/0.8 while
# biasprm[:, 2] scales the passive force; gainprm[:, 0] leaves the force at
# 1.0007 +- 0.003.  See scripts/check_f0_groups.py (the F0 gate).
F0_GAINPRM_COL = 2
F0_BIASPRM_COL = 2

_MUSCLE_GROUPS_CACHE: dict | None = None


def muscle_groups(model) -> dict:
    """Classify all actuators into anatomical groups using the installed
    ``musclemimic_models`` XML (source of truth for the model version).

    MyoFullBody (model v1.0.5, ``disable_fingers=True``) exposes 354 actuators:

    * 210 torso/spine muscles -- ``myotorso_assets.xml`` (105 ``_l`` + 105 ``_r``)
    *  80 leg muscles         -- ``myolegs_muscle.xml``  ( 40 ``_l`` +  40 ``_r``)
    *  64 arm muscles         -- ``myoarm_bimanual_assets.xml``:
        32 right = 24 ``<general>`` upper-arm + 8 ``<muscle>`` forearm, no suffix;
        32 left  = the same with a ``_left`` suffix.

    Note the asymmetric naming convention: legs/torso use ``_l``/``_r`` while the
    arms use ``_left`` for the left side and *no suffix* for the right side.  A
    name-prefix heuristic would therefore miss the 32 left-arm muscles.

    Returns ``{group: {"indices": [...], "names": [...]}}`` for the six groups
    ``left_upper``, ``right_upper``, ``left_lower``, ``right_lower``,
    ``left_trunk``, ``right_trunk``.
    """
    global _MUSCLE_GROUPS_CACHE
    if _MUSCLE_GROUPS_CACHE is not None:
        return _MUSCLE_GROUPS_CACHE

    import pathlib
    import re

    import mujoco

    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]

    try:
        import musclemimic_models  # type: ignore

        model_dir = pathlib.Path(musclemimic_models.__file__).parent / "model"
    except Exception:  # pragma: no cover - fallback to name heuristics
        model_dir = None

    def _tag_names(path: pathlib.Path) -> set[str]:
        text = path.read_text(errors="ignore")
        found = set()
        for pat in (r"<general\b[^>]*>", r"<muscle\b[^>]*>"):
            for m in re.finditer(pat, text):
                nm = re.search(r'name="([^"]+)"', m.group(0))
                if nm:
                    found.add(nm.group(1))
        return found

    arm_tags = _tag_names(model_dir / "arm" / "assets" / "myoarm_bimanual_assets.xml")
    leg_tags = _tag_names(model_dir / "leg" / "assets" / "myolegs_muscle.xml")
    torso_tags = _tag_names(model_dir / "torso" / "assets" / "myotorso_assets.xml")

    groups = {
        key: {"indices": [], "names": []}
        for key in ("left_upper", "right_upper", "left_lower", "right_lower", "left_trunk", "right_trunk")
    }
    for i, name in enumerate(names):
        if name in arm_tags:
            key = "left_upper" if name.endswith("_left") else "right_upper"
        elif name in leg_tags:
            key = "left_lower" if name.endswith("_l") else "right_lower"
        elif name in torso_tags:
            key = "left_trunk" if name.endswith("_l") else "right_trunk"
        else:  # pragma: no cover - should not happen for a matched model version
            raise ValueError(f"unclassified actuator {i}: {name}")
        groups[key]["indices"].append(i)
        groups[key]["names"].append(name)

    _MUSCLE_GROUPS_CACHE = groups
    return groups


def scale_muscle_groups(model, scale_passive: bool = False, **scales: float) -> dict:
    """Scale the peak isometric force F0 of specific anatomical muscle groups.

    ``scales`` maps a group name to a multiplier, e.g.
    ``scale_muscle_groups(model, left_lower=0.7, left_upper=0.7)``.  Groups not
    passed keep their original F0.  Each call works on a fresh model; applying a
    region scale and the legacy ``scale_muscle_f0`` to the same model would
    compose multiplicatively, so callers should use one mechanism per run.

    Where F0 lives: for these ``gaintype="muscle"`` actuators MuJoCo splits the
    force into an activation-proportional gain term and a passive bias term.
    A direct probe (``scripts/check_f0_groups.py``) shows that multiplying
    ``actuator_gainprm[i, 2]`` by 0.7 scales the *active* force by exactly 0.7
    with the passive force unchanged, while ``actuator_biasprm[i, 2]`` does the
    same for the *passive* force.  ``actuator_gainprm[i, 0]`` -- the element the
    two scaling helpers used to touch -- multiplies the active force by
    1.0007 +- 0.003, i.e. it is NOT F0 and all F0 experiments before
    2026-12-14 were effectively no-ops.

    Args:
        model: MuJoCo model (modified in place).
        scale_passive: if True also scale ``biasprm[:, 2]``, which scales the
            passive force-length curve with F0.  Default False keeps the passive
            mechanics independent of the weakness multiplier.
        **scales: group name -> F0 multiplier.
    """
    groups = muscle_groups(model)
    info: dict = {}
    for key, factor in scales.items():
        if factor == 1.0:
            continue
        g = groups[key]
        idx = np.asarray(g["indices"], dtype=int)
        original = model.actuator_gainprm[idx, F0_GAINPRM_COL].copy()
        assert np.all(original > 0), f"non-positive F0 in group {key}: {original[original <= 0]}"
        model.actuator_gainprm[idx, F0_GAINPRM_COL] *= factor
        entry = {
            "scale": float(factor),
            "count": int(len(idx)),
            "names": list(g["names"]),
            "indices": [int(i) for i in idx],
            "f0_original": [float(v) for v in original],
            "f0_scaled": [float(v) for v in model.actuator_gainprm[idx, F0_GAINPRM_COL]],
            "scale_passive": bool(scale_passive),
        }
        if scale_passive:
            passive_original = model.actuator_biasprm[idx, F0_BIASPRM_COL].copy()
            model.actuator_biasprm[idx, F0_BIASPRM_COL] *= factor
            entry["f0_passive_original"] = [float(v) for v in passive_original]
            entry["f0_passive_scaled"] = [float(v) for v in model.actuator_biasprm[idx, F0_BIASPRM_COL]]
        info[key] = entry
    return {"groups_scaled": info}


def scale_muscle_f0(model, left: float = 1.0, right: float = 1.0,
                    scale_passive: bool = False) -> dict:
    """Legacy whole-side F0 scaling.

    Scales every actuator whose name ends in ``_l`` / ``_r``.  Because of the
    asymmetric naming convention (see :func:`muscle_groups`) this touches the
    **torso + leg** muscles of a side (105 + 40 = 145) and does **not** touch the
    32 arm muscles of either side (left-arm ``_left`` and right-arm no-suffix).

    ``actuator_gainprm[i, 2]`` is the peak isometric force F0 of these
    ``gaintype="muscle"`` actuators (see :func:`scale_muscle_groups` for the
    probe that establishes this; ``gainprm[i, 0]`` is not F0).  Must be called
    after ``env_model`` and before the first ``env.reset()`` so every subsequent
    ``mj_forward`` uses the scaled gains.
    """
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    counts = {"left": 0, "right": 0}
    for i, name in enumerate(names):
        factor = left if name.endswith("_l") else (right if name.endswith("_r") else 1.0)
        if factor == 1.0:
            continue
        assert model.actuator_gainprm[i, F0_GAINPRM_COL] > 0, f"non-positive F0 for {name}"
        model.actuator_gainprm[i, F0_GAINPRM_COL] *= factor
        if scale_passive:
            model.actuator_biasprm[i, F0_BIASPRM_COL] *= factor
        if name.endswith("_l"):
            counts["left"] += 1
        else:
            counts["right"] += 1
    return {
        "f0_left": left,
        "f0_right": right,
        "scale_passive": bool(scale_passive),
        "muscles_scaled_left": counts["left"],
        "muscles_scaled_right": counts["right"],
        "note": "legacy: scales '_l'/'_r' = torso+leg only; arm muscles ('_left'/no-suffix) untouched",
    }


def quat_to_tilt_deg(quat_wxyz: np.ndarray) -> float:
    """Angle between the body's +z axis and world +z, in degrees."""
    w, x, y, z = np.asarray(quat_wxyz, dtype=float)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n == 0 or not np.isfinite(n):
        return float("nan")
    w, x, y, z = w / n, x / n, y / n, z / n
    z_axis_z = 1.0 - 2.0 * (x * x + y * y)
    return float(np.degrees(np.arccos(np.clip(z_axis_z, -1.0, 1.0))))
