#!/usr/bin/env python3
"""Where in the retargeting the knee amplitude is lost.

Measures hip, knee and foot excursion with one definition (the included angle at
a joint from three joint positions, projected on the sagittal plane) at each
stage of the pipeline:

    ① C3D markers            LTHI/LKNE/LANK and R
    ② SMPL-H fit             joints re-computed from the fitted poses
    ③ MyoFullBody reference  femur/tibia/talus body origins of the cached qpos

and then reports the ceiling of a pure amplitude+offset calibration: how much of
the reference's error a per-joint gain can remove, which separates "the amplitude
is wrong" from "the shape is wrong too".

    PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python \\
        scripts/retarget_stage_audit.py --out runs/reference_audit/retarget_stages
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

CACHE = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr/Stroke50/TVC03/BWA6.npz"
SMPL = Path("artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/.smpl_cache/BWA6_smplh_for_gmr.npz")


def flex(h, k, a, drop=1):
    v1 = np.delete(h - k, drop, axis=1)
    v2 = np.delete(a - k, drop, axis=1)
    cs = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-12)
    return 180.0 - np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3d", default="artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d")
    ap.add_argument("--smpl", default=str(SMPL))
    ap.add_argument("--ref", default=str(CACHE))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import ezc3d
    import mujoco

    from _smpl_fk import forward_kinematics
    from step_alignment import Kinematics, joint_map

    rep: dict = {"c3d": args.c3d, "smpl": args.smpl, "ref": args.ref, "stages": {}}

    # ① C3D markers
    c = ezc3d.c3d(args.c3d)
    pts = c["data"]["points"]
    lab = [x.strip() for x in c["parameters"]["POINT"]["LABELS"]["value"]]
    idx = {l: i for i, l in enumerate(lab)}
    g = lambda n: pts[:3, idx[n]].T.astype(float)
    mid = (g("LASI") + g("RASI")) / 2
    # Hip is taken from the Vicon kinematic channel rather than recomputed from
    # markers: the only marker-based substitute would be an angle at the ASIS
    # midpoint, which is not the hip joint (an earlier version of this script
    # used flex(mid_ASIS, KNE, ANK), a knee-centred angle, and mislabelled it).
    # ROM is comparable across conventions even though the zeros are not.
    c3d = {}
    for suf in ("L", "R"):
        c3d[suf] = {"hip": pts[0, idx[f"{suf}HipAngles"]].astype(float),
                    "knee": flex(g(f"{suf}THI"), g(f"{suf}KNE"), g(f"{suf}ANK")),
                    "ankle_z_mm": pts[2, idx[f"{suf}ANK"]].astype(float)}
    rep["stages"]["1_c3d_markers"] = {
        s: {"hip_rom_deg": round(float(np.ptp(v["hip"])), 1),
            "knee_rom_deg": round(float(np.ptp(v["knee"])), 1),
            "ankle_excursion_mm": round(float(np.ptp(v["ankle_z_mm"])), 1)}
        for s, v in c3d.items()}

    # ② SMPL-H fit
    d = np.load(args.smpl, allow_pickle=True)
    J, _ = forward_kinematics(d["poses"], d["betas"], d["trans"])
    smpl = {}
    for suf, hj, kj, aj in (("L", 1, 4, 7), ("R", 2, 5, 8)):
        smpl[suf] = {"hip": flex(J[:, 0], J[:, hj], J[:, kj]),
                     "knee": flex(J[:, hj], J[:, kj], J[:, aj]),
                     "ankle_z_mm": J[:, aj, 2] * 1000.0}
    rep["stages"]["2_smpl_fit"] = {
        s: {"hip_rom_deg": round(float(np.ptp(v["hip"])), 1),
            "knee_rom_deg": round(float(np.ptp(v["knee"])), 1),
            "ankle_excursion_mm": round(float(np.ptp(v["ankle_z_mm"])), 1)}
        for s, v in smpl.items()}

    # ③ MyoFullBody reference
    kin = Kinematics()
    m = kin.m
    r = np.load(args.ref, allow_pickle=True)
    adr = joint_map(r["joint_names"], r["jnt_type"])
    q = np.asarray(r["qpos"], float)
    data = mujoco.MjData(m)
    n = len(q)
    ref = {s: {"hip": np.zeros(n), "knee": np.zeros(n), "foot_z_mm": np.zeros(n)} for s in ("l", "r")}
    for t, row in enumerate(q):
        data.qpos[:] = 0.0
        for name, src in adr.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            w = {0: 7, 3: 1, 2: 1}.get(int(m.jnt_type[jid]), 1)
            data.qpos[m.jnt_qposadr[jid]:m.jnt_qposadr[jid] + w] = row[src:src + w]
        mujoco.mj_kinematics(m, data)
        P = lambda b: data.xpos[m.body(b).id].copy()
        for s in ("l", "r"):
            ref[s]["hip"][t] = flex(P("pelvis")[None], P(f"femur_{s}")[None], P(f"tibia_{s}")[None])[0]
            ref[s]["knee"][t] = flex(P(f"femur_{s}")[None], P(f"tibia_{s}")[None],
                                     P(f"talus_{s}")[None])[0]
            ref[s]["foot_z_mm"][t] = 1000.0 * P(f"talus_{s}")[2]   # ankle joint, comparable to ①②
    rep["stages"]["3_myofullbody_ref"] = {
        s.upper(): {"hip_rom_deg": round(float(np.ptp(v["hip"])), 1),
                    "knee_rom_deg": round(float(np.ptp(v["knee"])), 1),
                    "ankle_excursion_mm": round(float(np.ptp(v["foot_z_mm"])), 1)}
        for s, v in ref.items()}

    # ---- ceiling of a pure amplitude + offset calibration ------------------
    off = 4                     # reference lags the C3D by 4 frames (see reference_layer_audit)
    cal = {}
    for suf in ("L", "R"):
        key = suf.lower()
        ref_knee = ref[key]["knee"]
        c3d_knee = c3d[suf]["knee"][off:off + len(ref_knee)]
        n_ov = min(len(ref_knee), len(c3d_knee))
        a = c3d_knee[:n_ov] - c3d_knee[:n_ov].min()
        b = ref_knee[:n_ov] - ref_knee[:n_ov].min()
        gain = float(np.ptp(a) / max(np.ptp(b), 1e-9))
        cal[suf] = {
            "c3d_rom_deg": round(float(np.ptp(a)), 1),
            "ref_rom_deg": round(float(np.ptp(b)), 1),
            "gain": round(gain, 2),
            "rmse_min_aligned_deg": round(float(np.sqrt(np.mean((a - b) ** 2))), 1),
            "rmse_after_gain_deg": round(float(np.sqrt(np.mean((a - b * gain) ** 2))), 1),
            "shape_corr": round(float(np.corrcoef(a, b)[0, 1]), 3),
        }
    rep["amplitude_calibration_ceiling"] = cal

    # ---- segment lengths, the reason the IK redistributes ------------------
    femur = np.linalg.norm(J[:, 4] - J[:, 1], axis=1).mean()
    tibia = np.linalg.norm(J[:, 7] - J[:, 4], axis=1).mean()
    mujoco.mj_forward(m, data)
    mf = np.linalg.norm(data.xpos[m.body("tibia_l").id] - data.xpos[m.body("femur_l").id])
    mt = np.linalg.norm(data.xpos[m.body("talus_l").id] - data.xpos[m.body("tibia_l").id])
    rep["leg_segments_mm"] = {
        "subject_femur": round(1000 * float(femur), 0),
        "subject_tibia": round(1000 * float(tibia), 0),
        "subject_thigh_over_shank": round(float(femur / tibia), 3),
        "model_femur": round(1000 * float(mf), 0),
        "model_tibia": round(1000 * float(mt), 0),
        "model_thigh_over_shank": round(float(mf / mt), 3),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))

    print(f"{'stage':24}{'hip L/R':>14}{'knee L/R':>14}{'ankle L/R (mm)':>20}")
    for name in ("1_c3d_markers", "2_smpl_fit", "3_myofullbody_ref"):
        v = rep["stages"][name]
        print(f"{name:24}{v['L']['hip_rom_deg']:>7.1f}/{v['R']['hip_rom_deg']:<6.1f}"
              f"{v['L']['knee_rom_deg']:>7.1f}/{v['R']['knee_rom_deg']:<6.1f}"
              f"{v['L']['ankle_excursion_mm']:>9.1f}/{v['R']['ankle_excursion_mm']:<10.1f}")
    print()
    for s, v in cal.items():
        print(f"{s} knee: gain x{v['gain']}, RMSE {v['rmse_min_aligned_deg']} -> "
              f"{v['rmse_after_gain_deg']} deg, shape corr {v['shape_corr']:+.3f}")
    seg = rep["leg_segments_mm"]
    print(f"\nleg: subject {seg['subject_femur']}+{seg['subject_tibia']} mm "
          f"(thigh/shank {seg['subject_thigh_over_shank']}), "
          f"model {seg['model_femur']}+{seg['model_tibia']} mm "
          f"(thigh/shank {seg['model_thigh_over_shank']})")
    print(f"\nwrote {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
