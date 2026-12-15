"""Physical gate for the F0 (peak isometric force) scaling.

The repo used to scale ``actuator_gainprm[:, 0]`` and call it F0.  A direct
probe shows that element is *not* F0: scaling it by 0.7 leaves the active force
at 1.0007 +- 0.003.  ``actuator_gainprm[:, 2]`` is the element that scales the
active force, and ``actuator_biasprm[:, 2]`` scales the passive force.

This script is the gate for that claim.  It does not trust parameter values, it
measures forces: at two different joint postures, zero velocity and three
activations, it asserts

    target group     F_active^scaled(a) / F_active^normal(a) in [alpha - 0.01, alpha + 0.01]
    other muscles    F_active^scaled(a) / F_active^normal(a) == 1.000 +- 1e-6
    passive force    unchanged when scale_passive=False (== 1.000 +- 1e-6)

with F_active(a) = F(a) - F(0).  Any violation exits non-zero.

Usage:
    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/check_f0_groups.py
"""

from __future__ import annotations

import copy
import json
import pathlib
import sys

import mujoco
import numpy as np

from _env_builder import (
    F0_BIASPRM_COL,
    F0_GAINPRM_COL,
    build_eval_bundle,
    env_model,
    muscle_groups,
    scale_muscle_groups,
)

CHECKPOINT = "artifacts/checkpoints/checkpoint_12500"
MOTION = "Stroke50/TVC03/BWA6_knee80"
ALPHA = 0.7
ALPHA_TOL = 0.01
OTHER_TOL = 1e-6
ACTIVATIONS = (0.2, 0.5, 0.8)
POSTURE_NPZ = "runs/phase1/BWA6_knee80/seed0.npz"
POSTURE_FRAMES = (60, 160)


def _postures(model):
    """Two different joint postures to evaluate the force ratios on.

    Uses the recorded mid-gait postures when the capture file is present; a
    clean checkout without ``runs/`` falls back to the model's default pose plus
    a fixed joint offset so the gate stays self-contained.
    """
    import os

    if os.path.exists(POSTURE_NPZ):
        z = np.load(POSTURE_NPZ)
        return [np.array(z["c_qpos"][k], copy=True) for k in POSTURE_FRAMES]
    q0 = np.array(model.qpos0, copy=True)
    q1 = q0.copy()
    q1[7:] += np.linspace(-0.25, 0.25, model.nq - 7)
    return [q0, q1]


def _forces(model, qpos, act_value: float) -> np.ndarray:
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = qpos
    data.qvel[:] = 0.0
    data.act[:] = 0.0
    mujoco.mj_forward(model, data)
    data.act[:] = act_value
    mujoco.mj_forward(model, data)
    return data.actuator_force.copy()


def main() -> int:
    bundle = build_eval_bundle(checkpoint_path=CHECKPOINT, motion_path=MOTION)
    model = env_model(bundle.env)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    groups = muscle_groups(model)
    qposes = _postures(model)

    print("== 1. grouping completeness / exclusivity ==")
    all_idx: list[int] = []
    for key in ("left_upper", "right_upper", "left_lower", "right_lower", "left_trunk", "right_trunk"):
        all_idx.extend(groups[key]["indices"])
        print(f"  {key:12s} n={len(groups[key]['indices']):3d}")
    ok_exclusive = len(all_idx) == len(set(all_idx)) == model.nu
    print(f"  total={len(all_idx)} nu={model.nu} exclusive={ok_exclusive}")
    if not ok_exclusive:
        print("FAIL: grouping is not complete/exclusive")
        return 1

    print("\n== 2. which parameter column is F0? (probe on soleus) ==")
    probe = [i for i, n in enumerate(names) if n in ("soleus_r", "soleus_l")][:2]
    base_zero = _forces(model, qposes[0], 0.0)
    for arr_name in ("gainprm", "biasprm"):
        for col in (0, 1, 2, 3):
            m2 = copy.deepcopy(model)
            for i in probe:
                if arr_name == "gainprm":
                    m2.actuator_gainprm[i, col] *= ALPHA
                else:
                    m2.actuator_biasprm[i, col] *= ALPHA
            act_ratios, passive_shift = [], 0.0
            for a in ACTIVATIONS:
                f = _forces(m2, qposes[0], a)
                z = _forces(m2, qposes[0], 0.0)
                base = _forces(model, qposes[0], a)
                act_ratios.append(float(np.median((f - z)[probe] / (base - base_zero)[probe])))
                passive_shift = max(passive_shift, float(np.max(np.abs(z[probe] - base_zero[probe]))))
            print(f"  {arr_name}[:, {col}] x{ALPHA}: active ratio {np.round(act_ratios, 4).tolist()} "
                  f"max|dpassive| {passive_shift:.2e} N")
    print(f"  -> F0 = gainprm[:, {F0_GAINPRM_COL}], passive = biasprm[:, {F0_BIASPRM_COL}]")

    report = {"groups": {}, "checks": {}, "slack_muscles": {}, "alpha": ALPHA,
              "postures": list(POSTURE_FRAMES), "activations": list(ACTIVATIONS)}
    failures: list[str] = []

    print("\n== 3. group scaling: physical ratios ==")
    for key in ("left_upper", "left_lower"):
        idx = np.asarray(groups[key]["indices"], dtype=int)
        mask = np.zeros(model.nu, dtype=bool)
        mask[idx] = True
        scaled_model = copy.deepcopy(model)
        scale_muscle_groups(scaled_model, **{key: ALPHA})

        target_lo, target_hi = np.inf, -np.inf
        other_dev = 0.0
        passive_shift = 0.0
        slack_names: set[str] = set()
        for qpos in qposes:
            base_zero_q = _forces(model, qpos, 0.0)
            sc_zero_q = _forces(scaled_model, qpos, 0.0)
            passive_shift = max(passive_shift, float(np.max(np.abs(sc_zero_q - base_zero_q))))
            slack_names |= {names[i] for i in idx
                            if abs(_forces(model, qpos, 1.0)[i] - base_zero_q[i]) < 1e-6}
            for a in ACTIVATIONS:
                fb = _forces(model, qpos, a) - base_zero_q
                fs = _forces(scaled_model, qpos, a) - sc_zero_q
                use = np.abs(fb) > 1.0
                tgt = mask & use
                oth = (~mask) & use
                if tgt.any():
                    r = fs[tgt] / fb[tgt]
                    target_lo = min(target_lo, float(r.min()))
                    target_hi = max(target_hi, float(r.max()))
                if oth.any():
                    other_dev = max(other_dev, float(np.max(np.abs(fs[oth] / fb[oth] - 1.0))))

        print(f"  {key:11s}: target ratio [{target_lo:.6f}, {target_hi:.6f}] "
              f"(want {ALPHA} +- {ALPHA_TOL}); max|other-1| = {other_dev:.2e} "
              f"(want <= {OTHER_TOL}); passive shift = {passive_shift:.2e}; "
              f"slack={sorted(slack_names)}")
        report["checks"][key] = {
            "target_ratio_min": target_lo, "target_ratio_max": target_hi,
            "max_other_abs_dev": other_dev, "max_passive_shift": passive_shift,
            "alpha": ALPHA,
        }
        report["slack_muscles"][key] = sorted(slack_names)
        report["groups"][key] = {"count": int(len(idx)), "names": list(groups[key]["names"])}
        if not (ALPHA - ALPHA_TOL <= target_lo and target_hi <= ALPHA + ALPHA_TOL):
            failures.append(f"{key}: target ratio [{target_lo:.4f},{target_hi:.4f}] outside {ALPHA}+-{ALPHA_TOL}")
        if other_dev > OTHER_TOL:
            failures.append(f"{key}: non-target force changed by {other_dev:.2e}")
        if passive_shift > 1e-6:
            failures.append(f"{key}: passive force shifted by {passive_shift:.2e}")

    ok = not failures
    print("\nPASS" if ok else "\nFAIL: " + "; ".join(failures))
    out = pathlib.Path("runs/f0_ablation/group_check.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"saved -> {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
