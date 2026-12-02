#!/usr/bin/env python3
"""Import one StrokePiG C3D trial as a MyoFullBody reference trajectory.

Wraps MuscleMimic's official C3D -> SMPL-H fit -> GMR retarget pipeline and then
links the produced trajectory into the AMASS cache that ``eval_walk.py`` reads,
so the patient motion can be replayed with the stock evaluation script.

    python scripts/import_patient_c3d.py --c3d <file.c3d> --key Stroke50/TVC03/BWA6

Requirements (all present locally):  ezc3d, smplx, torch, general_motion_retargeting
in the ``.venv-gmr`` environment, and the licensed SMPL-H models under
``~/.musclemimic/smpl`` (SMPLH_{NEUTRAL,MALE,FEMALE}.pkl).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "MuscleMimic"))


def canonicalize(motion_npz: Path, out_npz: Path) -> dict:
    """Rotate the reference to heading 0 and put frame 0 at the xy origin.

    The stock AMASS/KIT references in this project were prepared with their
    walking direction along +x (``*_h000_rot000``). Raw retargeting keeps the
    patient's own lab heading -- TVC03/BWA6 walks towards -x, i.e. 179 deg off --
    and their own absolute start position. Without this step the imitation
    target points backwards and the offset makes ``ref`` and state disagree from
    the first frame, which is a pure bookkeeping failure, not a gait failure.
    """
    d = np.load(motion_npz, allow_pickle=True)
    qpos = np.array(d["qpos"], dtype=np.float64)
    qvel = np.array(d["qvel"], dtype=np.float64) if "qvel" in d else None

    xy = qpos[:, :2]
    dxy = np.diff(xy, axis=0)
    heading = float(np.arctan2(dxy[:, 1].sum(), dxy[:, 0].sum()))
    c, s = np.cos(-heading), np.sin(-heading)
    rot = np.array([[c, -s], [s, c]])

    origin = xy[0].copy()
    qpos[:, :2] = (xy - origin) @ rot.T

    # qpos[3:7] is (w, x, y, z); left-multiply by the yaw quaternion.  The
    # slices must be copied: qpos[:, 3:7] is a view, so writing qpos[:, 3]
    # would silently change the qpos[:, 4:7] values still being read.
    yaw = np.array([np.cos(-heading / 2.0), 0.0, 0.0, np.sin(-heading / 2.0)])
    quat = np.array(qpos[:, 3:7], copy=True)
    w1, x1, y1, z1 = yaw
    w2, x2, y2, z2 = quat.T
    rotated = np.empty_like(quat)
    rotated[:, 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    rotated[:, 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    rotated[:, 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    rotated[:, 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    qpos[:, 3:7] = rotated

    if qvel is not None and qvel.shape[1] >= 6:
        qvel[:, :2] = qvel[:, :2] @ rot.T
        qvel[:, 3:5] = qvel[:, 3:5] @ rot.T

    payload = {k: d[k] for k in d.files if k not in ("qpos", "qvel")}
    payload["qpos"] = qpos.astype(np.float32)
    if qvel is not None:
        payload["qvel"] = qvel.astype(np.float32)
    payload["canonicalization"] = np.array(
        [f"heading_deg={np.degrees(heading):.3f}", f"origin={origin.round(4).tolist()}"])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **payload)
    return {"heading_deg": float(np.degrees(heading)),
            "origin_xy": origin.round(4).tolist(),
            "root_xy_after": qpos[0, :2].round(6).tolist()}


def verify_reference(motion_npz: Path) -> dict:
    """Geometric sanity check of the written reference.

    A rigid rotation must leave the body's own lateral geometry intact, so the
    left foot has to stay on the left of the right foot and the body has to face
    the walking direction.  This is exactly what a broken quaternion composition
    violates -- it once turned a legible walk into a crossed-legs pose that
    toppled in 1.5 s -- so check it explicitly rather than trusting the maths.
    """
    d = np.load(motion_npz, allow_pickle=True)
    qpos = np.asarray(d["qpos"], dtype=np.float64)
    out = {"frames": int(qpos.shape[0]), "nan": bool(np.isnan(qpos).any())}
    if out["nan"]:
        return {**out, "verdict": "failed: NaN in qpos"}
    try:
        import mujoco
        import musclemimic_models

        xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
        model = mujoco.MjModel.from_xml_path(str(xml))
    except Exception as exc:  # model package not in this interpreter
        return {**out, "verdict": f"skipped: {type(exc).__name__}"}

    adr, a = {}, 0
    for name, jtype in zip(d["joint_names"], d["jnt_type"]):
        adr[str(name)] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(jtype), 1)

    data = mujoco.MjData(model)
    lf = model.site("l_foot_touch").id
    rf = model.site("r_foot_touch").id
    lh = model.site("hip_l").id
    rh = model.site("hip_r").id
    stride = max(1, qpos.shape[0] // 200)
    sep, facing = [], []
    for row in qpos[::stride]:
        data.qpos[:] = 0.0
        for name, src in adr.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            w = {0: 7, 3: 1, 2: 1}.get(int(model.jnt_type[jid]), 1)
            at = model.jnt_qposadr[jid]
            data.qpos[at:at + w] = row[src:src + w]
        mujoco.mj_kinematics(model, data)
        sep.append(data.site_xpos[lf][1] - data.site_xpos[rf][1])
        v = np.cross(data.site_xpos[lh] - data.site_xpos[rh], [0.0, 0.0, 1.0])
        facing.append(v[:2] / max(np.linalg.norm(v[:2]), 1e-9))
    sep = np.asarray(sep)
    walk = qpos[-1, :2] - qpos[0, :2]
    walk = walk / max(np.linalg.norm(walk), 1e-9)
    face = np.mean(facing, axis=0)
    angle = float(np.degrees(np.arctan2(face[0] * walk[1] - face[1] * walk[0], face @ walk)))

    out.update({
        "left_foot_on_left": round(float((sep > 0).mean()), 3),
        "median_foot_separation_m": round(float(np.median(sep)), 4),
        "facing_vs_walking_deg": round(angle, 1),
        "root_xy_start": qpos[0, :2].round(4).tolist(),
    })
    ok = (out["left_foot_on_left"] >= 0.9 and abs(angle) <= 60.0
          and np.linalg.norm(qpos[0, :2]) < 1e-3)
    out["verdict"] = "ok" if ok else "FAILED (check canonicalisation)"
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3d", required=True, help="path to the dynamic (BWA) C3D trial")
    ap.add_argument("--key", required=True, help="cache key, e.g. Stroke50/TVC03/BWA6")
    ap.add_argument("--model", default="MyoFullBody")
    ap.add_argument("--surface", choices=["smplh", "smplx"], default="smplh")
    ap.add_argument("--gender", choices=["neutral", "male", "female"], default="neutral")
    ap.add_argument("--model-path", default=str(Path.home() / ".musclemimic" / "smpl"),
                    help="directory holding SMPLH_{NEUTRAL,MALE,FEMALE}.pkl")
    ap.add_argument("--optimize-toes", action="store_true", default=True)
    ap.add_argument("--stage1-iters", type=int, default=4,
                    help="dogleg iterations per Stage-I annealing phase (shape solve)")
    ap.add_argument("--stage2-iters", type=int, default=80)
    ap.add_argument("--no-canonicalize", action="store_true",
                    help="link the raw retarget instead of aligning it to heading 0 at the origin")
    ap.add_argument("--link-only", action="store_true",
                    help="skip fitting/retargeting and only (re)do the cache step")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from musclemimic.web_viewer.c3d_pipeline import (
        get_converted_c3d_dataset_path,
        retarget_c3d_to_trajectory,
    )
    from loco_mujoco.smpl.retargeting import get_converted_amass_dataset_path

    if not args.link_only:
        traj = retarget_c3d_to_trajectory(
            c3d_path=args.c3d,
            model_name=args.model,
            retargeting_method="gmr",
            surface_model_type=args.surface,
            gender=args.gender,
            c3d_fit_model_path=args.model_path,
            optimize_toes=args.optimize_toes,
            stage1_iters=args.stage1_iters,
            stage2_iters=args.stage2_iters,
            converted_c3d_name=args.key,
        )
        print("trajectory:", type(traj).__name__)

    src = Path(get_converted_c3d_dataset_path()) / args.model / "gmr" / f"{args.key}.npz"
    dst = Path(get_converted_amass_dataset_path()) / args.model / "gmr" / f"{args.key}.npz"
    if not src.exists():
        print(f"[error] expected converted trajectory at {src}", file=sys.stderr)
        return 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    if args.no_canonicalize:
        dst.symlink_to(src)
        print(f"[link] {dst} -> {src}")
        return 0
    info = canonicalize(src, dst)
    print(f"[canonical] heading {info['heading_deg']:.2f} deg, origin {info['origin_xy']} "
          f"-> written {dst}")
    check = verify_reference(dst)
    print(f"[verify] {check['verdict']}: " + ", ".join(
        f"{k}={v}" for k, v in check.items() if k != "verdict"))
    return 0 if check["verdict"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
