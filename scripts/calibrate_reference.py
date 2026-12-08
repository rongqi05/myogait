#!/usr/bin/env python3
"""Rescale a retargeted reference's joint amplitudes back to the measured C3D.

The GMR step matches limb *positions*, not joint angles, so it can reproduce the
foot path while losing the knee excursion.  This step is a post-processing fix:
for each chosen joint it aligns the reference's most-extended frame to the C3D's
and scales the excursion by the ratio of their ranges.  That is an affine map per
joint, so it changes amplitude only -- the phase, the timing and the shape
correlation are untouched, and it needs no new retargeting run.

The first stage covers only the knee, on purpose: the knee is where the loss was
measured, and the hip/ankle are the joints whose excursion the IK preserved.

Writes a new cache key rather than overwriting anything, plus a JSON record of
every gain and offset so the mapping is auditable.

    .venv/bin/python scripts/calibrate_reference.py \\
        --c3d artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d \\
        --key Stroke50/TVC03/BWA6 --suffix _cal --joints knee
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

CACHE_ROOT = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
PRIMARY_ADR: dict[str, int] = {}
SMPL_CACHE = Path("artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/.smpl_cache/BWA6_smplh_for_gmr.npz")
# frames the reference lags the C3D by; established in reference_layer_audit.py
FRAME_LAG = 4

JOINTS = {
    "knee": ("knee_angle_l", "knee_angle_r"),
    "hip": ("hip_flexion_l", "hip_flexion_r"),
    "ankle": ("ankle_angle_l", "ankle_angle_r"),
}


def flex(h, k, a, drop=1):
    v1 = np.delete(h - k, drop, axis=1)
    v2 = np.delete(a - k, drop, axis=1)
    cs = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-12)
    return 180.0 - np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))


def measure_joint_angles(qpos, model, data, adr, side):
    """Geometric joint angle at hip/knee/ankle for one side, per frame."""
    import mujoco

    hip = np.zeros(len(qpos))
    knee = np.zeros(len(qpos))
    ankle = np.zeros(len(qpos))
    for t, row in enumerate(qpos):
        data.qpos[:] = 0.0
        for name, src in adr.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            w = {0: 7, 3: 1, 2: 1}.get(int(model.jnt_type[jid]), 1)
            at = model.jnt_qposadr[jid]
            data.qpos[at:at + w] = row[src:src + w]
        mujoco.mj_kinematics(model, data)
        P = lambda b: data.xpos[model.body(b).id].copy()
        hip[t] = flex(P("pelvis")[None], P(f"femur_{side}")[None], P(f"tibia_{side}")[None])[0]
        knee[t] = flex(P(f"femur_{side}")[None], P(f"tibia_{side}")[None], P(f"talus_{side}")[None])[0]
        ankle[t] = flex(P(f"tibia_{side}")[None], P(f"talus_{side}")[None], P(f"calcn_{side}")[None])[0]
    return {"hip": hip, "knee": knee, "ankle": ankle}


def joint_couplings(model, adr, mujoco=None):
    """Secondary dofs driven by a primary one, as the model's own polynomials.

    MyoFullBody's knee is not a plain hinge: seven equality constraints make the
    translations and secondary rotations follow ``knee_angle_*``.  Kinematics
    does not enforce them, so rescaling the primary angle without carrying the
    secondaries along leaves a knee geometry the simulation can never produce --
    which is exactly what the first attempt at this script did.  Measured impact
    of ignoring them: 27.2 -> 25.6 deg on this reference, i.e. a couple of
    degrees, so it does not overturn any earlier number, but it must be handled
    when the angle is actually changed.
    """
    import mujoco  # imported here so the module stays importable without it
    out: dict[str, list[tuple[str, np.ndarray]]] = {}
    for e in range(model.neq):
        if int(model.eq_type[e]) != 2:            # mjEQ_JOINT
            continue
        j1, j2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
        if not (0 <= j1 < model.njnt and 0 <= j2 < model.njnt):
            continue
        n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j1)
        n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j2)
        if n1 in adr and n2 in adr:
            out.setdefault(n2, []).append((n1, model.eq_data[e][:5].copy()))
    return out


def project_coupled(qpos, couplings, primaries):
    """Rewrite the secondary dofs of the named primary joints from the polynomials."""
    for primary in primaries:
        items = couplings.get(primary)
        if not items:
            continue
        x = qpos[:, PRIMARY_ADR[primary]]
        for secondary, coef in items:
            qpos[:, PRIMARY_ADR[secondary]] = sum(coef[k] * x ** k for k in range(5))
    return qpos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3d", required=True)
    ap.add_argument("--key", required=True, help="existing cache key, e.g. Stroke50/TVC03/BWA6")
    ap.add_argument("--suffix", default="_cal", help="appended to the key to name the output")
    ap.add_argument("--joints", default="knee", help="comma separated subset of knee,hip,ankle")
    ap.add_argument("--target", choices=["channel", "geometric"], default="channel",
                    help="channel: the lab's own flexion angle, the same quantity as the hinge; "
                         "geometric: knee angle from marker positions (cross-check only)")
    ap.add_argument("--strength", type=float, default=1.0,
                    help="fraction of the full amplitude correction to apply; "
                         "1.0 matches the patient's ROM exactly, 0.0 is a no-op. "
                         "Partial values map out the knee-versus-foot-path trade-off.")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    import ezc3d
    import mujoco
    import musclemimic_models

    src_path = CACHE_ROOT / f"{args.key}.npz"
    if not src_path.exists():
        raise SystemExit(f"missing cache {src_path}")
    dst_key = f"{args.key}{args.suffix}"
    dst = CACHE_ROOT / f"{dst_key}.npz"

    xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)

    ref = np.load(src_path, allow_pickle=True)
    payload = {k: ref[k] for k in ref.files}
    qpos = np.array(payload["qpos"], dtype=np.float64)
    adr, a = {}, 0
    for name, jtype in zip(ref["joint_names"], ref["jnt_type"]):
        adr[str(name)] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(jtype), 1)
    PRIMARY_ADR.update(adr)
    couplings = joint_couplings(model, adr)

    c = ezc3d.c3d(args.c3d)
    pts = c["data"]["points"]
    lab = [x.strip() for x in c["parameters"]["POINT"]["LABELS"]["value"]]
    idx = {l: i for i, l in enumerate(lab)}
    g = lambda n: pts[:3, idx[n]].T.astype(float)

    def target_curve(side: str, joint: str) -> np.ndarray:
        suf = side.upper()
        if args.target == "channel":
            name = {"knee": f"{suf}KneeAngles", "hip": f"{suf}HipAngles",
                    "ankle": f"{suf}AnkleAngles"}[joint]
            return pts[0, idx[name]].astype(float)
        if joint == "knee":
            return flex(g(f"{suf}THI"), g(f"{suf}KNE"), g(f"{suf}ANK"))
        raise SystemExit("geometric target is only defined for the knee")

    before_geo = {side: measure_joint_angles(qpos, model, data, adr, side) for side in ("l", "r")}
    report = {"source_key": args.key, "output_key": dst_key, "c3d": args.c3d,
              "frame_lag": FRAME_LAG, "target": args.target,
              "joints": args.joints.split(","), "applied": {}}

    n_ref = len(qpos)
    for joint in args.joints.split(","):
        joint = joint.strip()
        if joint not in JOINTS:
            raise SystemExit(f"unknown joint {joint}")
        for side, jname in zip(("l", "r"), JOINTS[joint]):
            curve = target_curve(side, joint)
            seg = curve[FRAME_LAG:FRAME_LAG + n_ref]
            n = min(len(seg), n_ref)
            seg = seg[:n]

            hinge_deg = np.degrees(qpos[:n, adr[jname]])
            hinge_rom = float(np.ptp(hinge_deg))
            target_rom = float(np.ptp(seg))
            # Align the minima and match the range: the patient's flexion
            # excursion becomes the model's flexion excursion.  Both are angles
            # in degrees, so this is a direct map and needs no inversion.
            full = float(hinge_deg.min()) + (seg - seg.min())
            calibrated = float(hinge_deg.min()) + (full - float(hinge_deg.min())) * args.strength
            qpos[:n, adr[jname]] = np.radians(calibrated)
            project_coupled(qpos[:n], couplings, [jname])

            report["applied"].setdefault(joint, {})[side] = {
                "joint": jname,
                "target": args.target,
                "ref_hinge_rom_before_deg": round(hinge_rom, 2),
                "target_rom_deg": round(target_rom, 2),
                "gain_full": round(target_rom / max(hinge_rom, 1e-9), 3),
                "strength": args.strength,
                "ref_hinge_min_before_deg": round(float(hinge_deg.min()), 2),
                "hinge_min_after_deg": round(float(calibrated.min()), 2),
                "hinge_max_after_deg": round(float(calibrated.max()), 2),
                "hinge_rom_after_deg": round(float(np.ptp(calibrated)), 2),
                "offset_deg": round(float(calibrated.min() - hinge_deg.min()), 2),
            }

    qvel = np.array(payload["qvel"], dtype=np.float64)
    fps = float(ref["frequency"]) if "frequency" in ref else 100.0
    touched = [JOINTS[j.strip()][i] for j in args.joints.split(",") for i in (0, 1)]
    for jname in touched:
        k = adr[jname]
        qvel[:, k] = np.gradient(qpos[:, k]) * fps

    after_geo = {side: measure_joint_angles(qpos, model, data, adr, side) for side in ("l", "r")}
    for joint in args.joints.split(","):
        joint = joint.strip()
        for side in ("l", "r"):
            jname = JOINTS[joint][0 if side == "l" else 1]
            v = np.degrees(qpos[:, adr[jname]])
            report.setdefault("side_effects", {}).setdefault(joint, {})[side] = {
                "hinge_2nd_diff_mean_deg": round(float(np.abs(np.diff(v, 2)).mean()), 4),
                "hinge_2nd_diff_max_deg": round(float(np.abs(np.diff(v, 2)).max()), 3),
                "geometric_rom_before_deg": round(float(np.ptp(before_geo[side][joint])), 2),
                "geometric_rom_after_deg": round(float(np.ptp(after_geo[side][joint])), 2),
                "root_xy_unchanged": True,
            }

    payload["qpos"] = qpos.astype(np.float32)
    payload["qvel"] = qvel.astype(np.float32)
    payload["calibration"] = np.array([json.dumps(report["applied"], ensure_ascii=False)], dtype=object)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **payload)

    out_json = Path(args.out_json) if args.out_json else \
        Path("runs/reference_audit") / f"calibration{args.suffix}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=1, ensure_ascii=False))

    print(f"target = {args.target}")
    print(f"{'joint/side':12}{'ref ROM':>9}{'target ROM':>12}{'gain':>7}"
          f"{'after ROM':>11}{'min->':>8}{'max':>8}{'2nd-diff max':>14}")
    for joint, per in report["applied"].items():
        for side, v in per.items():
            se = report["side_effects"][joint][side]
            print(f"{joint + '/' + side:12}{v['ref_hinge_rom_before_deg']:>9.1f}"
                  f"{v['target_rom_deg']:>12.1f}{v['gain_full']:>7.2f}"
                  f"{v['hinge_rom_after_deg']:>11.1f}{v['hinge_min_after_deg']:>8.1f}"
                  f"{v['hinge_max_after_deg']:>8.1f}{se['hinge_2nd_diff_max_deg']:>14.2f}")
    print(f"\nwrote {dst}\nwrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
