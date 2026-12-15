#!/usr/bin/env python3
"""Verify left/right mirror symmetry of MyoFullBody 1.0.5 and a test trajectory.

The Stage-0 mirror-augmentation safety check.  It performs three independent
checks before any mirrored data is allowed into Stage 1:

1. **Model definitions** — compares left/right joint ranges and axes, extracts
   the left/right knee polynomial constraint coefficients, and records the
   hip adduction / rotation axes.
2. **Mirror mapping** — derives the joint sign convention from the compiled
   MuJoCo model (reflection across the model's own sagittal plane) and mirrors
   the reference trajectory ``Stroke50/TVC33/BWA04`` frame by frame.
3. **Forward-kinematics verification** — runs ``mj_forward`` on every original
   and mirrored frame and checks left/right foot ``site_xpos``, ``subtree_com``,
   ground height, floor penetration and knee hyperextension.

    .venv/bin/python scripts/check_mirror_symmetry.py \\
        --key Stroke50/TVC33/BWA04 \\
        --out reports/stage0_dataset/mirror_check.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
MODEL_VERSION = "1.0.5"

# Tolerances are dominated by the model's rounded `euler="1.57 -1.57 0"`
# (pi/2 is 1.570796...), which leaves ~0.1-0.6 mm left/right mismatch in the
# stock geometry.  They are diagnostic gates, not fitted parameters.
TOL_SITE_M = 2.0e-3
TOL_COM_M = 5.0e-3
TOL_Z_M = 2.0e-3
TOL_PENETRATION_M = 2.0e-3
KNEE_HYPEREXT_DEG = 0.0

# Expected relation of the left knee polynomial coefficients to the right ones
# in the 1.0.5 model (the 1.0.6 bug negated the left-knee constraint signs).
EXPECTED_KNEE_POLYCOEF_RELATION = {
    "knee_angle_translation2": "negated",
    "knee_angle_translation1": "identical",
    "knee_angle_rotation2": "identical",
    "knee_angle_rotation3": "negated",
    "knee_angle_beta_translation2": "identical",
    "knee_angle_beta_translation1": "identical",
    "knee_angle_beta_rotation1": "identical",
}

FOOT_SITE_PAIRS = [
    ("l_foot_touch", "r_foot_touch"),
    ("l_toes_touch", "r_toes_touch"),
    ("ankle_l", "ankle_r"),
    ("knee_l", "knee_r"),
    ("hip_l", "hip_r"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(model_dir: str | None = None):
    """Load the MyoFullBody xml, pinned to the locked model version.

    ``--model-dir`` overrides the xml taken from the installed package (used to
    compare against another model version); it then bypasses the 1.0.5 pin, and
    the installed version is still reported for the record.
    """
    import importlib.metadata as md
    import mujoco

    version = md.version("musclemimic_models")
    if model_dir:
        # absolute: the xml pulls its sub-trees in with relative <include>s
        xml = Path(model_dir).expanduser().resolve() / "model/body/myofullbody.xml"
        if not xml.exists():
            raise SystemExit(f"no MyoFullBody xml under --model-dir: {xml}")
    else:
        if version != MODEL_VERSION:
            raise SystemExit(f"musclemimic_models is {version}, expected {MODEL_VERSION}")
        import musclemimic_models

        xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    return model, xml, version


def joint_qpos_map(joint_names, jnt_type):
    adr, a = {}, 0
    for name, jtype in zip(joint_names, jnt_type):
        adr[str(name)] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(jtype), 1)
    return adr


def _body_world_rot(model, data, body_id):
    return data.xmat[int(body_id)].reshape(3, 3).copy()


def analyse_model_symmetry(model) -> dict:
    """Inspect joint definitions and derive per-joint mirror signs.

    At the identity root pose the model's own sagittal symmetry plane is
    ``x = 0`` (lateral axis is model-local x).  For a body frame with world
    rotation ``R`` the corresponding local reflection is ``M = R^T S R`` with
    ``S = diag(-1, 1, 1)``.
    """
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    data.qpos[3] = 1.0
    mujoco.mj_kinematics(model, data)
    S = np.diag([-1.0, 1.0, 1.0])

    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    jid = {n: i for i, n in enumerate(names)}
    ranges_equal = True
    pair_records = {}
    sign_map = {}
    non_symmetric = []
    for n in names:
        if not n.endswith("_r"):
            continue
        other = n[:-2] + "_l"
        if other not in jid:
            continue
        jr, jl = jid[n], jid[other]
        rr, rl = model.jnt_range[jr], model.jnt_range[jl]
        equal = bool(np.allclose(rr, rl, atol=1e-5))
        ranges_equal &= equal
        Rr = _body_world_rot(model, data, model.jnt_bodyid[jr])
        Rl = _body_world_rot(model, data, model.jnt_bodyid[jl])
        M_loc = Rl.T @ S @ Rr
        ar = model.jnt_axis[jr].astype(float)
        al = model.jnt_axis[jl].astype(float)
        # Hinge: world reflection conjugation gives R(-M a, q), so a_l ~ -M a_r
        # means q_l = +q_r.  Slide: a vector transforms as M a, so a_l ~ +M a_r
        # means q_l = +q_r.
        is_slide = int(model.jnt_type[jr]) == 2
        plus_axis = (M_loc @ ar) if is_slide else -(M_loc @ ar)
        cos_plus = float(np.dot(al, plus_axis) / (np.linalg.norm(al) * np.linalg.norm(ar)))
        cos_minus = float(-np.dot(al, plus_axis) / (np.linalg.norm(al) * np.linalg.norm(ar)))
        sign = 1 if cos_plus >= cos_minus else -1
        best_cos = max(cos_plus, cos_minus)
        if abs(best_cos) < 0.99:
            non_symmetric.append({"joint": n, "counterpart": other, "cos": best_cos})
        sign_map[n] = sign
        sign_map[other] = sign
        pair_records[n[:-2]] = {
            "joint_r": n, "joint_l": other,
            "axis_r": np.round(ar, 6).tolist(), "axis_l": np.round(al, 6).tolist(),
            "ranges_equal": equal,
            "range_r_rad": np.round(rr, 6).tolist(), "range_l_rad": np.round(rl, 6).tolist(),
            "mirror_sign": sign,
            "axis_alignment_cos": round(best_cos, 6),
        }

    unpaired = {}
    for n in names[1:]:
        if n.endswith("_r") or n.endswith("_l"):
            other = n[:-2] + ("_l" if n.endswith("_r") else "_r")
            if other in jid:
                continue
        j = jid[n]
        R = _body_world_rot(model, data, model.jnt_bodyid[j])
        M = R.T @ S @ R
        a = model.jnt_axis[j].astype(float)
        ma = M @ a
        dot = float(np.dot(a, ma) / (np.linalg.norm(a) * np.linalg.norm(ma)))
        if int(model.jnt_type[j]) == 2:  # slide: vector transforms like M a
            sign = 1 if dot >= 0 else -1
        else:  # hinge: pseudo-vector flips under reflection
            sign = 1 if dot < 0 else -1
        sign_map[n] = sign
        unpaired[n] = {
            "joint_type": "slide" if int(model.jnt_type[j]) == 2 else "hinge",
            "axis_local": np.round(a, 6).tolist(),
            "mirror_sign": sign,
            "axis_dot": round(dot, 6),
        }

    # Knee polycoef equality constraints.
    poly = {}
    by_base = {}
    for i in range(model.neq):
        if int(model.eq_type[i]) != 2:  # joint equality
            continue
        j1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.eq_obj1id[i]))
        j2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.eq_obj2id[i]))
        if not j2 or "knee_angle" not in j2:
            continue
        if j1 is None:
            continue
        base = j1[:-2] if (j1.endswith("_r") or j1.endswith("_l")) else j1
        side = j1[-1] if (j1.endswith("_r") or j1.endswith("_l")) else "?"
        by_base.setdefault(base, {})[side] = (i, j1, j2, np.asarray(model.eq_data[i][:5], float).copy())
    for base, sides in sorted(by_base.items()):
        if "r" not in sides or "l" not in sides:
            continue
        i_r, j1_r, j2_r, coef_r = sides["r"]
        i_l, j1_l, j2_l, coef_l = sides["l"]
        if np.allclose(coef_r, coef_l, atol=1e-5):
            rel = "identical"
        elif np.allclose(coef_r, -coef_l, atol=1e-5):
            rel = "negated"
        else:
            rel = "other"
        expected = EXPECTED_KNEE_POLYCOEF_RELATION.get(base)
        poly[base] = {
            "constraint_r": j1_r, "constraint_l": j1_l,
            "polycoef_r": [float(x) for x in coef_r],
            "polycoef_l": [float(x) for x in coef_l],
            "relation": rel,
            "expected_relation": expected,
            "consistent": bool(expected is None or rel == expected),
        }

    hip_focus = {}
    for base in ("hip_adduction", "hip_rotation", "hip_flexion", "knee_angle"):
        if base in pair_records:
            rec = pair_records[base]
            hip_focus[base] = {
                "axis_r": rec["axis_r"], "axis_l": rec["axis_l"],
                "ranges_equal": rec["ranges_equal"],
                "mirror_sign": rec["mirror_sign"],
            }

    poly_ok = all(v["consistent"] for v in poly.values())
    model_sym_ok = bool(ranges_equal and poly_ok and not non_symmetric)
    return {
        "model_symmetry_plane": "model-local x=0 at identity root; canonical world sagittal plane y=0",
        "paired_joint_count": len(pair_records),
        "all_paired_ranges_equal": bool(ranges_equal),
        "paired_mirror_sign_counts": {
            str(s): sum(1 for v in pair_records.values() if v["mirror_sign"] == s)
            for s in sorted({v["mirror_sign"] for v in pair_records.values()})
        },
        "non_symmetric_pairs": non_symmetric,
        "joint_pairs": pair_records,
        "unpaired_joint_signs": unpaired,
        "hip_and_knee_focus": hip_focus,
        "knee_polycoef": poly,
        "knee_polycoef_consistent": bool(poly_ok),
        "structural_symmetry_ok": model_sym_ok,
        "sign_map": sign_map,
    }


def mirror_qpos_frame(row: np.ndarray, names, jnt_type, adr, sign_map,
                      S_world, S_local, prev_quat=None) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    out = np.array(row, copy=True, dtype=np.float64)
    # root: world position y -> -y; orientation R' = S_world R S_local.
    out[1] = -out[1]
    w, x, y, z = row[3:7]
    R = Rotation.from_quat([x, y, z, w]).as_matrix()
    R2 = S_world @ R @ S_local
    q_xyzw = Rotation.from_matrix(R2).as_quat()
    q_new = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    q_new /= max(np.linalg.norm(q_new), 1e-12)
    if prev_quat is not None and np.dot(q_new, prev_quat) < 0:
        q_new = -q_new
    out[3:7] = q_new

    # paired joints: swap left/right values with the model-derived sign
    for name in names[1:]:
        if name.endswith("_r") or name.endswith("_l"):
            base = name[:-2]
            other = base + ("_l" if name.endswith("_r") else "_r")
            if other in adr:
                out[adr[name]] = sign_map.get(name, 1) * row[adr[other]]
            else:
                out[adr[name]] = sign_map.get(name, 1) * row[adr[name]]
        else:
            out[adr[name]] = sign_map.get(name, 1) * row[adr[name]]
    return out


def set_model_qpos(model, data, row_npz, names_npz, adr_npz):
    import mujoco

    data.qpos[:] = 0.0
    for name in names_npz:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            continue
        width = {0: 7, 3: 1, 2: 1}.get(int(model.jnt_type[jid]), 1)
        at = int(model.jnt_qposadr[jid])
        data.qpos[at:at + width] = row_npz[adr_npz[name]:adr_npz[name] + width]


def verify_mirror(model, qpos_orig: np.ndarray, names, jnt_type, adr, sign_map,
                  save_mirror_path: Path | None) -> dict:
    import mujoco

    data = mujoco.MjData(model)
    S_world = np.diag([1.0, -1.0, 1.0])
    S_local = np.diag([-1.0, 1.0, 1.0])

    # paired bodies and sites
    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
    body_id = {n: i for i, n in enumerate(body_names)}
    body_pairs, body_mid = [], []
    for i, name in enumerate(body_names):
        if name.endswith("_r") and (name[:-2] + "_l") in body_id:
            body_pairs.append((i, body_id[name[:-2] + "_l"]))
        elif name.endswith("_l") and (name[:-2] + "_r") in body_id:
            continue
        else:
            body_mid.append(i)
    body_pairs = np.array(body_pairs, dtype=int) if body_pairs else np.zeros((0, 2), int)
    body_mid = np.array(body_mid, dtype=int)

    site_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(model.nsite)]
    site_id = {n: i for i, n in enumerate(site_names)}
    site_pairs = []
    for n in site_names:
        if n.endswith("_r") and (n[:-2] + "_l") in site_id:
            site_pairs.append((site_id[n[:-2] + "_l"], site_id[n]))
    site_pairs = np.array(site_pairs, dtype=int) if site_pairs else np.zeros((0, 2), int)
    floor_id = model.geom("floor").id if "floor" in [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)] else -1
    foot_geoms = set()
    for i in range(model.ngeom):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i]))
        if bname in ("calcn_l", "calcn_r", "toes_l", "toes_r"):
            foot_geoms.add(i)

    n_frames = len(qpos_orig)
    mirror_q = np.zeros_like(qpos_orig)
    site_err_max = {}
    site_err_sq = {}
    for lname, rname in FOOT_SITE_PAIRS:
        site_err_max[f"{lname}<->{rname}"] = 0.0
        site_err_sq[f"{lname}<->{rname}"] = 0.0
    z_err_max = 0.0
    ground_z_orig = {"l_foot_touch": [], "r_foot_touch": []}
    ground_z_mirror = {"l_foot_touch": [], "r_foot_touch": []}
    all_site_max = 0.0
    com_err_max = 0.0
    com_err_sq = 0.0
    com_worst = ("", 0.0)
    mid_com_err_max = 0.0
    ncom_tot = 0
    contact_min = float("inf")
    contact_min_orig = float("inf")
    contact_min_mirror = float("inf")
    penetration_frames_orig = 0
    penetration_frames_mirror = 0
    max_contacts = 0
    count_frames = 0
    prev_quat = None
    for t in range(n_frames):
        row_o = qpos_orig[t]
        row_m = mirror_qpos_frame(row_o, names, jnt_type, adr, sign_map,
                                  S_world, S_local, prev_quat)
        prev_quat = row_m[3:7].copy()
        mirror_q[t] = row_m

        set_model_qpos(model, data, row_o, names, adr)
        mujoco.mj_forward(model, data)
        orig_site = data.site_xpos.copy()
        orig_com = data.subtree_com.copy()
        # floor contacts on original and mirrored pose.  Kept apart on purpose:
        # the raw reference can already penetrate the floor (it is a kinematic
        # retarget with offset_to_ground=false), and only a penetration the
        # *mirror* adds should fail this gate.
        for k in range(data.ncon):
            c = data.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == floor_id and g2 in foot_geoms) or (g2 == floor_id and g1 in foot_geoms):
                max_contacts += 1
                dval = float(c.dist)
                contact_min = min(contact_min, dval)
                contact_min_orig = min(contact_min_orig, dval)
                if dval < -TOL_PENETRATION_M:
                    penetration_frames_orig += 1

        set_model_qpos(model, data, row_m, names, adr)
        mujoco.mj_forward(model, data)
        mir_site = data.site_xpos.copy()
        mir_com = data.subtree_com.copy()
        for k in range(data.ncon):
            c = data.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == floor_id and g2 in foot_geoms) or (g2 == floor_id and g1 in foot_geoms):
                dval = float(c.dist)
                contact_min = min(contact_min, dval)
                contact_min_mirror = min(contact_min_mirror, dval)
                if dval < -TOL_PENETRATION_M:
                    penetration_frames_mirror += 1

        # foot sites / ground height
        for lname, rname in FOOT_SITE_PAIRS:
            il, ir = site_id[lname], site_id[rname]
            # mirrored left should be reflection(original right)
            tgt_l = orig_site[ir].copy(); tgt_l[1] *= -1
            tgt_r = orig_site[il].copy(); tgt_r[1] *= -1
            e_l = np.linalg.norm(mir_site[il] - tgt_l)
            e_r = np.linalg.norm(mir_site[ir] - tgt_r)
            e = max(e_l, e_r)
            key = f"{lname}<->{rname}"
            site_err_max[key] = max(site_err_max[key], float(e))
            site_err_sq[key] += float(e * e)
        for sname in ("l_foot_touch", "r_foot_touch"):
            i = site_id[sname]
            ground_z_orig[sname].append(float(orig_site[i, 2]))
            ground_z_mirror[sname].append(float(mir_site[i, 2]))
        z_err = abs(mir_site[site_id["l_foot_touch"], 2] - orig_site[site_id["r_foot_touch"], 2])
        z_err = max(z_err, abs(mir_site[site_id["r_foot_touch"], 2] - orig_site[site_id["l_foot_touch"], 2]))
        z_err_max = max(z_err_max, float(z_err))

        if len(site_pairs):
            l_ids, r_ids = site_pairs[:, 0], site_pairs[:, 1]
            # mirrored left vs reflected original right
            diff_l = mir_site[l_ids] - orig_site[r_ids] * np.array([1.0, -1.0, 1.0])
            diff_r = mir_site[r_ids] - orig_site[l_ids] * np.array([1.0, -1.0, 1.0])
            all_site_max = max(all_site_max, float(np.linalg.norm(diff_l, axis=1).max()),
                               float(np.linalg.norm(diff_r, axis=1).max()))

        # subtree COM
        if len(body_pairs):
            r_ids, l_ids = body_pairs[:, 0], body_pairs[:, 1]
            tgt_l = orig_com[r_ids] * np.array([1.0, -1.0, 1.0])
            tgt_r = orig_com[l_ids] * np.array([1.0, -1.0, 1.0])
            d_l = np.linalg.norm(mir_com[l_ids] - tgt_l, axis=1)
            d_r = np.linalg.norm(mir_com[r_ids] - tgt_r, axis=1)
            com_err_sq += float((d_l ** 2).sum() + (d_r ** 2).sum())
            ncom_tot += 2 * len(body_pairs)
            for idx, val in zip(l_ids, d_l):
                if val > com_worst[1]:
                    com_worst = (body_names[idx], float(val))
            com_err_max = max(com_err_max, float(d_l.max()), float(d_r.max()))
        if len(body_mid):
            d_mid = np.linalg.norm(mir_com[body_mid] - orig_com[body_mid] * np.array([1.0, -1.0, 1.0]), axis=1)
            mid_com_err_max = max(mid_com_err_max, float(d_mid.max()))
        count_frames += 1

    # Save the mirrored test trajectory as a compact npz in the ignored runs dir.
    if save_mirror_path is not None:
        save_mirror_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            save_mirror_path,
            qpos=mirror_q.astype(np.float32),
            joint_names=np.asarray(names),
            jnt_type=np.asarray(jnt_type, dtype=np.int32),
            frequency=np.array(100.0),
            mirrored_from=np.array(str(Path("Stroke50/TVC33/BWA04"))),
        )

    # knee angles from the mirrored trajectory
    knee_l = np.degrees(mirror_q[:, adr["knee_angle_l"]])
    knee_r = np.degrees(mirror_q[:, adr["knee_angle_r"]])
    orig_knee_l = np.degrees(qpos_orig[:, adr["knee_angle_l"]])
    orig_knee_r = np.degrees(qpos_orig[:, adr["knee_angle_r"]])
    hyper_l = int(np.count_nonzero(knee_l < KNEE_HYPEREXT_DEG))
    hyper_r = int(np.count_nonzero(knee_r < KNEE_HYPEREXT_DEG))
    knee_range_ok = bool(
        knee_l.min() >= 0.0 and knee_r.min() >= 0.0
        and knee_l.max() <= 120.0 + 0.1 and knee_r.max() <= 120.0 + 0.1
    )

    site_rms = {k: float(np.sqrt(v / max(count_frames, 1))) for k, v in site_err_sq.items()}
    z_orig_l = np.asarray(ground_z_orig["l_foot_touch"])
    z_orig_r = np.asarray(ground_z_orig["r_foot_touch"])
    z_mir_l = np.asarray(ground_z_mirror["l_foot_touch"])
    z_mir_r = np.asarray(ground_z_mirror["r_foot_touch"])
    depth_orig = max(0.0, -contact_min_orig) if np.isfinite(contact_min_orig) else 0.0
    depth_mirror = max(0.0, -contact_min_mirror) if np.isfinite(contact_min_mirror) else 0.0
    checks = {
        "foot_site_xpos_symmetric": all(v <= TOL_SITE_M for v in site_err_max.values()),
        "all_paired_sites_symmetric": all_site_max <= TOL_SITE_M,
        "subtree_com_symmetric": com_err_max <= TOL_COM_M and mid_com_err_max <= TOL_COM_M,
        "ground_height_symmetric": z_err_max <= TOL_Z_M,
        # the gate is "the mirror adds no penetration the reference does not
        # already have" -- see the split counters below for the raw reference
        "no_new_ground_penetration": bool(
            penetration_frames_mirror <= penetration_frames_orig
            and depth_mirror <= depth_orig + TOL_PENETRATION_M
        ),
        "no_knee_hyperextension": (hyper_l == 0 and hyper_r == 0 and knee_range_ok),
    }
    return {
        "mirrored_trajectory": {
            "path": str(save_mirror_path) if save_mirror_path else None,
            "frames": int(n_frames),
            "frequency_hz": 100.0,
            "root_position_mirror": "[x, -y, z]",
            "root_orientation_mirror": "R' = diag(1,-1,1) R diag(-1,1,1)",
        },
        "verification": {
            "frames_checked_with_mj_forward": int(count_frames),
            "foot_site_xpos_max_error_m": site_err_max,
            "foot_site_xpos_rms_error_m": site_rms,
            "all_paired_sites_max_error_m": float(all_site_max),
            "subtree_com_max_error_m": float(com_err_max),
            "subtree_com_rms_error_m": float(np.sqrt(com_err_sq / max(ncom_tot, 1))),
            "subtree_com_worst_body": {"body": com_worst[0], "error_m": float(com_worst[1])},
            "subtree_com_midline_max_error_m": float(mid_com_err_max),
            "ground_height": {
                "z_error_max_m": float(z_err_max),
                "left_foot_touch_min_z_m": {"original": float(z_orig_l.min()), "mirror": float(z_mir_l.min())},
                "right_foot_touch_min_z_m": {"original": float(z_orig_r.min()), "mirror": float(z_mir_r.min())},
                "foot_floor_contact_min_dist_m": None if not np.isfinite(contact_min) else float(contact_min),
                "foot_floor_contact_frames": int(max_contacts),
                "foot_floor_contact_min_dist_m_original": None if not np.isfinite(contact_min_orig) else float(contact_min_orig),
                "foot_floor_contact_min_dist_m_mirror": None if not np.isfinite(contact_min_mirror) else float(contact_min_mirror),
                "foot_floor_penetration_depth_m": {"original": float(depth_orig), "mirror": float(depth_mirror)},
                "penetration_frames_below_2mm_original": int(penetration_frames_orig),
                "penetration_frames_below_2mm_mirror": int(penetration_frames_mirror),
                "penetration_frames_below_2mm": int(penetration_frames_orig + penetration_frames_mirror),
            },
            "knee_angles_deg": {
                "original_left_min_max": [round(float(orig_knee_l.min()), 3), round(float(orig_knee_l.max()), 3)],
                "original_right_min_max": [round(float(orig_knee_r.min()), 3), round(float(orig_knee_r.max()), 3)],
                "mirrored_left_min_max": [round(float(knee_l.min()), 3), round(float(knee_l.max()), 3)],
                "mirrored_right_min_max": [round(float(knee_r.min()), 3), round(float(knee_r.max()), 3)],
                "left_hyperextension_frames_below_0deg": hyper_l,
                "right_hyperextension_frames_below_0deg": hyper_r,
                "mirror_swaps_left_right": bool(
                    np.allclose(knee_l, orig_knee_r, atol=1e-4)
                    and np.allclose(knee_r, orig_knee_l, atol=1e-4)
                ),
            },
        },
        "checks": checks,
        "tolerances": {
            "foot_site_xpos_m": TOL_SITE_M,
            "subtree_com_m": TOL_COM_M,
            "ground_height_m": TOL_Z_M,
            "penetration_m": TOL_PENETRATION_M,
            "knee_hyperextension_deg": KNEE_HYPEREXT_DEG,
        },
        "verdict": "PASS" if all(checks.values()) else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="Stroke50/TVC33/BWA04")
    ap.add_argument("--cache-root", default=str(CACHE_ROOT))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out", default=str(ROOT / "reports/stage0_dataset/mirror_check.json"))
    ap.add_argument("--mirror-out", default=str(ROOT / "runs/stage0_dataset/TVC33_BWA04_mirror.npz"))
    args = ap.parse_args()

    model, xml, version = load_model(args.model_dir)
    src = Path(args.cache_root) / f"{args.key}.npz"
    if not src.exists():
        raise SystemExit(f"trajectory not found: {src}")
    d = np.load(src, allow_pickle=True)
    qpos = np.asarray(d["qpos"], dtype=np.float64)
    names = [str(x) for x in d["joint_names"]]
    jnt_type = np.asarray(d["jnt_type"], dtype=int)
    freq = float(d["frequency"]) if "frequency" in d.files else 100.0
    adr = joint_qpos_map(names, jnt_type)

    model_sym = analyse_model_symmetry(model)
    sign_map = model_sym.pop("sign_map")
    verify = verify_mirror(model, qpos, names, jnt_type, adr, sign_map, Path(args.mirror_out))

    report = {
        "check": "MyoFullBody mirror-symmetry safety check",
        "model": {
            "name": "MyoFullBody",
            "musclemimic_models_version": version,
            "xml": str(xml),
            "nq_full_xml": int(model.nq),
            "nv_full_xml": int(model.nv),
        },
        "source": {
            "key": args.key,
            "path": str(src),
            "sha256": sha256(src),
            "frames": int(len(qpos)),
            "frequency_hz": freq,
            "duration_s": round((len(qpos) - 1) / freq, 4),
        },
        "model_symmetry": model_sym,
        **verify,
    }
    report["verdict"] = (
        "PASS" if (model_sym["structural_symmetry_ok"] and verify["verdict"] == "PASS") else "FAIL"
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"[wrote] {out}")
    print(json.dumps({
        "verdict": report["verdict"],
        "structural_symmetry_ok": model_sym["structural_symmetry_ok"],
        "knee_polycoef_consistent": model_sym["knee_polycoef_consistent"],
        "checks": verify["checks"],
        "foot_site_xpos_max_error_m": verify["verification"]["foot_site_xpos_max_error_m"],
        "subtree_com_max_error_m": verify["verification"]["subtree_com_max_error_m"],
        "ground_z_error_max_m": verify["verification"]["ground_height"]["z_error_max_m"],
        "foot_floor_contact_min_dist_m": verify["verification"]["ground_height"]["foot_floor_contact_min_dist_m"],
        "penetration_frames_below_2mm": {
            "original": verify["verification"]["ground_height"]["penetration_frames_below_2mm_original"],
            "mirror": verify["verification"]["ground_height"]["penetration_frames_below_2mm_mirror"],
        },
        "knee_angles_deg": verify["verification"]["knee_angles_deg"],
    }, indent=2))
    return 0 if report["verdict"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
