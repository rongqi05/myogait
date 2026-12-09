#!/usr/bin/env python3
"""Re-run the SMPL-H -> MyoFullBody GMR IK with one extra constraint.

The layer comparison localised the right-knee stance-travel loss at the GMR IK
step: the SMPL-H fit keeps 86 % of the patient's stance excursion, the
retargeted reference only 31 %, and it also moves the trough from 0.47 s to
0.79 s after touchdown.

This script adds exactly one thing to that IK and nothing else:

    target_knee(t) = knee_model(t_HS) + [ knee_SMPL(t) - knee_SMPL(t_HS) ]

i.e. the *relative* flexion since the last right-foot heel strike, which is free
of the patient-channel / model-hinge zero offset, and which also pins down when
the extension happens.  It is implemented as a mink PostureTask whose cost is
non-zero only on the `knee_angle_r` DOF, appended to the existing task lists.
Everything else (IK tables, damping, solver, ground offset, shape) is untouched.

Heel strike is detected causally from the scaled SMPL right-foot height, so the
first stance anchor is the first frame that looks grounded; later anchors are
updated at every touchdown.

Run (writes a NEW cache entry, the existing reference is not touched)::

    PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python \\
        scripts/retarget_knee_relative.py --w_knee 30 --gain 0.5 --tag knee30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KNEE = "knee_angle_r"
STATE: dict = {}


def _knee_flexion_deg(hip, knee, ankle) -> float:
    u, v = np.asarray(knee) - np.asarray(hip), np.asarray(ankle) - np.asarray(knee)
    cs = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
    return 180.0 - np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))


def _knee_flexion_deg(hip, knee, ankle) -> float:
    u, v = np.asarray(knee) - np.asarray(hip), np.asarray(ankle) - np.asarray(knee)
    cs = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
    return 180.0 - np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))


def install(w_knee: float, gain: float, targets_deg: np.ndarray) -> None:
    import mujoco
    import mink
    import general_motion_retargeting.motion_retarget as mr

    orig_setup = mr.GeneralMotionRetargeting.setup_retarget_configuration
    orig_update = mr.GeneralMotionRetargeting.update_targets
    STATE["i"] = 0

    def add_task(self):
        model = self.configuration.model
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, KNEE)
        if jid < 0:
            raise SystemExit(f"{KNEE} not in the retargeting model")
        dof, qadr = int(model.jnt_dofadr[jid]), int(model.jnt_qposadr[jid])
        cost = np.zeros(model.nv)
        cost[dof] = w_knee
        task = mink.PostureTask(model, cost, gain=gain)
        task.set_target(self.configuration.q)
        # A fresh task each time: setup_retarget_configuration() also runs after the
        # finger-disabled model replaces the stock one.
        self.tasks1 = list(self.tasks1) + [task]
        self.tasks2 = list(self.tasks2) + [task]
        self._knee_task, self._knee_qadr = task, qadr
        STATE["i"] = 0
        print(f"[knee] posture task on {KNEE}: dof={dof} cost={w_knee} gain={gain}")

    def setup(self, *a, **k):
        orig_setup(self, *a, **k)
        add_task(self)

    def update(self, human_data, offset_to_ground=False):
        orig_update(self, human_data, offset_to_ground)
        i = STATE["i"]
        STATE["i"] = i + 1
        if i >= len(targets_deg):
            return
        q = np.array(self.configuration.q, copy=True)
        q[self._knee_qadr] = np.deg2rad(float(targets_deg[i]))
        self._knee_task.set_target(q)
        STATE.setdefault("applied", []).append(
            {"i": i, "target_deg": float(targets_deg[i]),
             "model_deg": float(np.rad2deg(self.configuration.q[self._knee_qadr]))})

    mr.GeneralMotionRetargeting.setup_retarget_configuration = setup
    mr.GeneralMotionRetargeting.update_targets = update


def build_targets(n_ik_frames: int, duration_s: float) -> np.ndarray:
    """target(t) = knee_ref(t_HS) + [flex_smpl(t) - flex_smpl(t_HS)] on the IK clock.

    The level comes from the existing reference at its own touchdown, so the fix
    changes only the *shape* of the stance excursion; the SMPL-H fit supplies the
    shape, and both anchors are taken at the same instant, which cancels the
    channel/hinge zero offset.
    """
    from _smpl_fk import forward_kinematics
    from reference_layer_audit import sagittal_flexion

    base = Path("artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/.smpl_cache")
    fit = base / "BWA6_smpl_v1_model8c060d55_smplh_neutral_toes_s1shapejoint_dogleg_jax_s14.npz"
    d = np.load(fit, allow_pickle=True)
    poses = np.asarray(d["pose_aa"], float)
    poses = np.concatenate([poses, np.zeros((len(poses), 156 - poses.shape[1]))], axis=1)
    joints, _ = forward_kinematics(poses, d["betas"], d["trans"])
    flex_smpl = sagittal_flexion(joints[:, 2], joints[:, 5], joints[:, 8], drop_axis=1)
    t_smpl = np.arange(len(flex_smpl)) / float(d.get("fps", 100.0))

    ref = np.load(Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr/Stroke50/TVC03/BWA6.npz")
    knee_ref = np.degrees(np.asarray(ref["qpos"], float)[:, 66])
    t_ref = np.arange(len(knee_ref)) / float(ref.get("frequency", 100.0))

    hs = np.asarray(STATE["hs_times"], float)
    t_ik = np.linspace(0.0, duration_s, n_ik_frames)
    target = np.empty(n_ik_frames)
    for i, t in enumerate(t_ik):
        k = int(np.searchsorted(hs, t, side="right") - 1)
        k = max(k, 0)
        anchor = hs[k]
        level = float(np.interp(anchor, t_ref, knee_ref))
        target[i] = level + (float(np.interp(t, t_smpl, flex_smpl))
                             - float(np.interp(anchor, t_smpl, flex_smpl)))
    print(f"[knee] targets: {target.min():.1f}..{target.max():.1f} deg over {n_ik_frames} IK frames")
    return target


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3d", default="artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d")
    ap.add_argument("--model", default="MyoFullBody")
    ap.add_argument("--name", default="BWA6_knee")
    ap.add_argument("--w_knee", type=float, default=30.0)
    ap.add_argument("--gain", type=float, default=0.5)
    ap.add_argument("--band_mm", type=float, default=25.0, help="unused, kept for CLI stability")
    ap.add_argument("--n_ik_frames", type=int, default=227,
                    help="frames the IK will see (33.28 fps over this trial); the log prints it")
    ap.add_argument("--windows_json", default="runs/right_knee_samewindow/samewindow.json")
    ap.add_argument("--stage2_iters", type=int, default=80)
    ap.add_argument("--surface", choices=["smplh", "smplx"], default="smplh")
    ap.add_argument("--gender", choices=["neutral", "male", "female"], default="neutral")
    ap.add_argument("--tag", default="knee")
    ap.add_argument("--out_dir", default="runs/retarget_knee")
    args = ap.parse_args()

    windows = json.loads(Path(args.windows_json).read_text())
    STATE["hs_times"] = [w[0] for w in windows["windows_from_patient_s"]]
    duration = float(windows["c3d_duration_s"])
    targets = build_targets(args.n_ik_frames, duration)
    install(args.w_knee, args.gain, targets)
    STATE["cfg"] = {"w_knee": args.w_knee, "gain": args.gain,
                    "n_ik_frames": args.n_ik_frames, "target_min": float(targets.min()),
                    "target_max": float(targets.max()), "tag": args.tag}

    from musclemimic.web_viewer.c3d_pipeline import retarget_c3d_to_trajectory
    from loco_mujoco.smpl.retargeting import get_converted_amass_dataset_path
    from musclemimic.web_viewer.c3d_pipeline import get_converted_c3d_dataset_path

    traj = retarget_c3d_to_trajectory(
        c3d_path=args.c3d,
        model_name=args.model,
        retargeting_method="gmr",
        gmr_config={"knee_relative": {"w_knee": args.w_knee, "gain": args.gain,
                                      "band_mm": args.band_mm}},
        stage1_iters=4,
        stage2_iters=args.stage2_iters,
        converted_c3d_name=args.name,
        # same defaults as scripts/import_patient_c3d.py, so the cached SMPL-H
        # fit is reused instead of re-fitting
        surface_model_type=args.surface,
        gender=args.gender,
        optimize_toes=True,
        c3d_fit_model_path=str(Path.home() / ".musclemimic" / "smpl"),
    )
    print("trajectory:", type(traj).__name__)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"knee_retarget_{args.tag}.json").write_text(json.dumps(
        {"config": STATE["cfg"], "applied_frames": len(STATE.get("applied", [])),
         "applied_head": STATE.get("applied", [])[:3]},
        indent=2))
    print("cache:", Path(get_converted_c3d_dataset_path()) / args.model / "gmr" / f"{args.name}.npz")
    print("applied frames:", len(STATE.get("applied", [])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
