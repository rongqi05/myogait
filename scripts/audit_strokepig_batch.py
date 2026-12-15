#!/usr/bin/env python3
"""Audit every retargeted StrokePiG MyoFullBody reference and mark PASS/REJECT.

Reads the retargeted trajectories under the AMASS cache and their original C3D
trials, and writes:

  reports/stage0_dataset/strokepig_inventory.csv
  reports/stage0_dataset/summary.json

Checks per trajectory:
  * duration / frame count / finite values
  * per-frame hinge-joint jump (> 20 deg is flagged; any flagged jump rejects)
  * pelvis net displacement and mean speed v_ref (m/s)
  * left/right knee ROM and time-aligned correlation with the raw C3D knee
    angle channel (the same knee-channel validation used for TVC33/TVC39)
  * knee joint-range / hyperextension sanity and a lightweight foot ground
    clearance check with MuJoCo kinematics

The original references TVC03/BWA6, BWA6_knee80, TVC33/BWA04 and TVC39/BWA03
are read-only inputs; derived variants are listed with is_variant=true and
are never treated as a dataset training trial.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
DEFAULT_RAW_ROOT = ROOT / "artifacts/datasets/stroke50/c3d/50_StrokePiG"
DEFAULT_INVENTORY = ROOT / "reports/stage0_dataset/strokepig_raw_inventory.csv"
DEFAULT_OUT_DIR = ROOT / "reports/stage0_dataset"

VARIANT_SUFFIXES = ("_knee80", "_knee30", "_knee2", "_cal05", "_cal", "_placebo", "_smplret", "_d005", "_s2300")
MIN_DURATION_S = 3.0
# Raw eligibility is >=3.0 s at 100 Hz, but GMR aligns to 30 fps first; allow
# up to 0.1 s of frame-rounding loss on the resampled 100 Hz trajectory.
DURATION_RESAMPLE_TOLERANCE_S = 0.10
JOINT_JUMP_DEG = 20.0
MIN_CORR_PASS = 0.50
MIN_ANY_CORR_PASS = 0.05
MIN_VREF_MPS = 0.03
GROUND_SITE_MIN_Z_M = -0.010  # foot_touch site ~3 cm above sole; below -1 cm is penetration
KNEE_MIN_DEG = -5.0
KNEE_MAX_DEG = 120.1  # 2.0944 rad model limit, with small tolerance


def _norm_trial_id(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", stem).upper()


def _load_inventory(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _joint_address_map(names, jnt_type):
    adr, a = {}, 0
    for name, jtype in zip(names, jnt_type):
        adr[str(name)] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(jtype), 1)
    return adr


def _read_raw_c3d(path: Path) -> dict:
    import ezc3d

    c = ezc3d.c3d(str(path))
    pts = c["data"]["points"]
    labels = [l.strip() for l in c["parameters"]["POINT"]["LABELS"]["value"]]
    idx = {l: i for i, l in enumerate(labels)}
    out = {"fps": float(c["parameters"]["POINT"]["RATE"]["value"][0]),
           "frames": int(pts.shape[2]), "path": str(path)}
    for side in ("L", "R"):
        key = f"{side}KneeAngles"
        if key in idx:
            out[key] = pts[0, idx[key]].astype(float)
    return out


def _aligned_corr(ref_sig: np.ndarray, ref_fps: float,
                  raw_sig: np.ndarray, raw_fps: float,
                  max_offset_frames: int = 25) -> tuple[float | None, int | None]:
    if ref_sig.size < 5 or raw_sig.size < 5 or not np.isfinite(ref_sig).all():
        return None, None
    t_ref = np.arange(ref_sig.size) / ref_fps
    t_raw = np.arange(raw_sig.size) / raw_fps
    best_corr, best_off = -2.0, None
    for off in range(-max_offset_frames, max_offset_frames + 1):
        tt = t_ref + off / raw_fps
        ok = (tt >= 0.0) & (tt <= t_raw[-1])
        if ok.sum() < max(10, int(0.8 * ref_sig.size)):
            continue
        raw_i = np.interp(tt[ok], t_raw, raw_sig)
        if np.std(raw_i) < 1e-8 or np.std(ref_sig[ok]) < 1e-8:
            continue
        corr = float(np.corrcoef(ref_sig[ok], raw_i)[0, 1])
        if np.isfinite(corr) and corr > best_corr:
            best_corr, best_off = corr, off
    if best_off is None:
        return None, None
    return round(best_corr, 4), int(best_off)


def _load_model():
    import mujoco
    import musclemimic_models

    xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
    return mujoco.MjModel.from_xml_path(str(xml))


def _kinematic_checks(model, qpos: np.ndarray, names, jnt_type, adr) -> dict:
    """Lightweight per-frame foot-site clearance and joint-limit check."""
    import mujoco

    data = mujoco.MjData(model)
    lf = model.site("l_foot_touch").id
    rf = model.site("r_foot_touch").id
    # qpos joint limits for the hinge/slide joints present in the trajectory
    joints_present = []
    for name in names[1:]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0 and int(model.jnt_limited[jid]) and int(model.jnt_type[jid]) in (2, 3):
            joints_present.append((name, float(model.jnt_range[jid][0]), float(model.jnt_range[jid][1])))
    min_zl = min_zr = float("inf")
    limit_violations = 0
    for row in qpos:
        data.qpos[:] = 0.0
        for name in names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            width = {0: 7, 3: 1, 2: 1}.get(int(model.jnt_type[jid]), 1)
            at = int(model.jnt_qposadr[jid])
            data.qpos[at:at + width] = row[adr[name]:adr[name] + width]
        mujoco.mj_kinematics(model, data)
        min_zl = min(min_zl, float(data.site_xpos[lf][2]))
        min_zr = min(min_zr, float(data.site_xpos[rf][2]))
        for name, lo, hi in joints_present:
            val = float(row[adr[name]])
            if val < lo - 1e-3 or val > hi + 1e-3:
                limit_violations += 1
    return {
        "min_left_foot_site_z_m": round(min_zl, 5),
        "min_right_foot_site_z_m": round(min_zr, 5),
        "joint_limit_violations": int(limit_violations),
    }


def _match_raw_trial(subject: str, stem: str, raw_by_subject: dict[str, list[dict]]) -> tuple[dict | None, bool]:
    rows = raw_by_subject.get(subject, [])
    exact = [r for r in rows if r["trial_id"] == stem]
    if exact:
        return exact[0], False
    matches = []
    for r in rows:
        tid = r["trial_id"]
        if stem.startswith(tid + "_") or stem.startswith(tid):
            matches.append((len(tid), r))
    if not matches:
        return None, True
    matches.sort(key=lambda x: -x[0])
    return matches[0][1], True


def audit_one(path: Path, key: str, raw_row: dict | None, is_variant: bool,
              model) -> dict:
    d = np.load(path, allow_pickle=True)
    qpos = np.asarray(d["qpos"], dtype=np.float64)
    qvel = np.asarray(d["qvel"], dtype=np.float64) if "qvel" in d.files else None
    freq = float(d["frequency"]) if "frequency" in d.files else 100.0
    names = [str(x) for x in d["joint_names"]]
    jnt_type = np.asarray(d["jnt_type"], dtype=int)
    adr = _joint_address_map(names, jnt_type)
    n_frames = int(qpos.shape[0])
    duration = (n_frames - 1) / freq if freq > 0 else float("nan")

    nan_count = int(np.count_nonzero(~np.isfinite(qpos)))
    if qvel is not None:
        nan_count += int(np.count_nonzero(~np.isfinite(qvel)))

    # hinge jump warning
    max_jump = 0.0
    worst_joint = ""
    jump_events = 0
    jump_joints = []
    for name, jtype in zip(names, jnt_type):
        if int(jtype) != 3:  # hinge
            continue
        sig = np.degrees(qpos[:, adr[name]])
        if len(sig) < 2:
            continue
        dq = np.abs(np.diff(sig))
        m = float(dq.max())
        if m > max_jump:
            max_jump, worst_joint = m, name
        n_ev = int(np.count_nonzero(dq > JOINT_JUMP_DEG))
        if n_ev:
            jump_events += n_ev
            jump_joints.append(f"{name}:{n_ev}@max{m:.1f}deg")
    joint_jump_warning = jump_events > 0

    # pelvis net displacement / v_ref from the root free joint xy
    root_cols = [i for i, name in enumerate(names) if str(name) == "root"]
    if root_cols:
        root_adr = adr[names[root_cols[0]]]
    else:
        root_adr = 0
    xy = qpos[:, root_adr:root_adr + 2]
    net = float(np.linalg.norm(xy[-1] - xy[0])) if n_frames > 1 else 0.0
    path_len = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if n_frames > 1 else 0.0
    v_ref = net / duration if duration > 0 else float("nan")

    # knee ROM from model hinge angles
    knee_info = {}
    for side, lname in (("L", "knee_angle_l"), ("R", "knee_angle_r")):
        if lname in adr:
            vals = np.degrees(qpos[:, adr[lname]])
            knee_info[side] = {
                "min": round(float(vals.min()), 3),
                "max": round(float(vals.max()), 3),
                "rom": round(float(np.ptp(vals)), 3),
                "signal": vals,
            }
        else:
            knee_info[side] = {"min": None, "max": None, "rom": None, "signal": None}

    # raw knee correlation
    raw_info = {}
    if raw_row and raw_row.get("relative_path"):
        raw_path = ROOT / raw_row["relative_path"] if not Path(raw_row["relative_path"]).is_absolute() else Path(raw_row["relative_path"])
        if raw_path.exists():
            try:
                raw = _read_raw_c3d(raw_path)
                raw_info = raw
            except Exception as exc:
                raw_info = {"error": f"{type(exc).__name__}: {exc}"}
    corr = {}
    for side, chan in (("L", "LKneeAngles"), ("R", "RKneeAngles")):
        sig = knee_info[side]["signal"]
        if sig is not None and chan in raw_info:
            c, off = _aligned_corr(sig, freq, raw_info[chan], raw_info["fps"])
            corr[side] = {"corr": c, "offset_frames": off,
                          "raw_rom_deg": round(float(np.ptp(raw_info[chan])), 2)}
        else:
            corr[side] = {"corr": None, "offset_frames": None, "raw_rom_deg": None}

    if model is not None:
        kin = _kinematic_checks(model, qpos, names, jnt_type, adr)
    else:
        kin = {
            "min_left_foot_site_z_m": None,
            "min_right_foot_site_z_m": None,
            "joint_limit_violations": 0,
        }

    reject_reasons = []
    warnings = []
    if nan_count > 0:
        reject_reasons.append("nan_or_inf")
    if not (duration + DURATION_RESAMPLE_TOLERANCE_S >= MIN_DURATION_S):
        reject_reasons.append(f"duration<{MIN_DURATION_S - DURATION_RESAMPLE_TOLERANCE_S:.1f}s")
    if joint_jump_warning:
        warnings.append("joint_jump>20deg")
        reject_reasons.append("joint_jump>20deg")
    if not np.isfinite(v_ref) or v_ref < MIN_VREF_MPS:
        reject_reasons.append("v_ref_too_low")
    for side in ("L", "R"):
        k = knee_info[side]
        if k["rom"] is None or k["rom"] <= 0.5:
            reject_reasons.append(f"knee_{side}_rom_invalid")
        if k["min"] is not None and (k["min"] < KNEE_MIN_DEG or k["max"] > KNEE_MAX_DEG):
            reject_reasons.append(f"knee_{side}_out_of_range")
    corr_vals = [corr[s]["corr"] for s in ("L", "R") if corr[s]["corr"] is not None]
    if corr_vals:
        if max(corr_vals) < MIN_CORR_PASS:
            reject_reasons.append("knee_corr_low")
        elif affected := (raw_row or {}).get("affected_side"):
            side_key = affected.upper()
            c_aff = corr.get(side_key, {}).get("corr")
            if c_aff is not None and c_aff < MIN_CORR_PASS:
                reject_reasons.append(f"affected_knee_corr_low({side_key})")
        if min(corr_vals) < MIN_ANY_CORR_PASS:
            reject_reasons.append("knee_corr_very_low_one_side")
    else:
        reject_reasons.append("no_raw_knee_corr")
    if kin["min_left_foot_site_z_m"] is not None and min(
            kin["min_left_foot_site_z_m"], kin["min_right_foot_site_z_m"]) < GROUND_SITE_MIN_Z_M:
        reject_reasons.append("foot_ground_penetration")
    if kin["joint_limit_violations"] > 0:
        warnings.append(f"joint_limit_violations={kin['joint_limit_violations']}")

    # de-duplicate while preserving order
    reject_reasons = list(dict.fromkeys(reject_reasons))
    warnings = list(dict.fromkeys(warnings))
    verdict = "PASS" if not reject_reasons else "REJECT"

    return {
        "key": key,
        "subject_id": key.split("/")[1] if key.count("/") >= 1 else "",
        "trial_id": key.split("/")[-1] if "/" in key else key,
        "raw_trial_id": (raw_row or {}).get("trial_id"),
        "is_canonical_trial": not is_variant,
        "is_variant": bool(is_variant),
        "retargeted_path": str(path),
        "raw_c3d": (raw_row or {}).get("relative_path"),
        "frames": n_frames,
        "frequency_hz": freq,
        "duration_s": round(float(duration), 4),
        "nan_count": nan_count,
        "joint_jump_warning": bool(joint_jump_warning),
        "max_hinge_jump_deg": round(max_jump, 3),
        "worst_jump_joint": worst_joint,
        "jump_events_over_20deg": int(jump_events),
        "jump_joints_over_20deg": ";".join(jump_joints[:8]),
        "pelvis_net_displacement_m": round(net, 4),
        "pelvis_path_length_m": round(path_len, 4),
        "v_ref_mps": round(float(v_ref), 4) if np.isfinite(v_ref) else None,
        "knee_L_min_deg": knee_info["L"]["min"],
        "knee_L_max_deg": knee_info["L"]["max"],
        "knee_L_rom_deg": knee_info["L"]["rom"],
        "knee_R_min_deg": knee_info["R"]["min"],
        "knee_R_max_deg": knee_info["R"]["max"],
        "knee_R_rom_deg": knee_info["R"]["rom"],
        "raw_L_knee_rom_deg": corr["L"]["raw_rom_deg"],
        "raw_R_knee_rom_deg": corr["R"]["raw_rom_deg"],
        "corr_L_vs_raw_knee": corr["L"]["corr"],
        "corr_R_vs_raw_knee": corr["R"]["corr"],
        "corr_L_best_offset_frames": corr["L"]["offset_frames"],
        "corr_R_best_offset_frames": corr["R"]["offset_frames"],
        "affected_side": (raw_row or {}).get("affected_side"),
        "side_confidence": (raw_row or {}).get("side_confidence"),
        "min_left_foot_site_z_m": kin["min_left_foot_site_z_m"],
        "min_right_foot_site_z_m": kin["min_right_foot_site_z_m"],
        "joint_limit_violations": kin["joint_limit_violations"],
        "verdict": verdict,
        "reject_reasons": ";".join(reject_reasons),
        "warnings": ";".join(warnings),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE))
    ap.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT))
    ap.add_argument("--inventory", default=str(DEFAULT_INVENTORY))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--keys", nargs="*", help="optional explicit cache keys to audit")
    ap.add_argument("--no-kinematics", action="store_true")
    args = ap.parse_args()

    cache_root = Path(args.cache_root).expanduser()
    raw_root = Path(args.raw_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = _load_inventory(Path(args.inventory))
    raw_by_subject = defaultdict(list)
    for r in raw_rows:
        raw_by_subject[r["subject_id"]].append(r)
    model = None if args.no_kinematics else _load_model()

    entries: list[tuple[Path, str]] = []
    if args.keys:
        for key in args.keys:
            p = cache_root / f"{key}.npz"
            if p.exists():
                entries.append((p, key))
            else:
                print(f"[warn] missing key: {p}")
    else:
        for p in sorted((cache_root / "Stroke50").glob("**/*.npz")):
            key = str(p.relative_to(cache_root).with_suffix(""))
            entries.append((p, key))

    rows = []
    for path, key in entries:
        parts = key.split("/")
        subject = parts[1] if len(parts) > 2 else ""
        stem = _norm_trial_id(parts[-1]) if parts else _norm_trial_id(path.stem)
        raw_row, is_variant = _match_raw_trial(subject, stem, raw_by_subject)
        rec = audit_one(path, key, raw_row, is_variant, model)
        rows.append(rec)

    if not rows:
        raise SystemExit("no retargeted Stroke50 trajectories found")

    csv_path = out_dir / "strokepig_inventory.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    canonical = [r for r in rows if r["is_canonical_trial"]]
    variants = [r for r in rows if not r["is_canonical_trial"]]
    pass_rows = [r for r in rows if r["verdict"] == "PASS"]
    pass_canonical = [r for r in canonical if r["verdict"] == "PASS"]
    by_subject = defaultdict(list)
    for r in canonical:
        by_subject[r["subject_id"]].append(r)
    subject_summary = []
    for subj in sorted(by_subject):
        rs = by_subject[subj]
        prs = [r for r in rs if r["verdict"] == "PASS"]
        speeds = [r["v_ref_mps"] for r in prs if r["v_ref_mps"] is not None]
        subject_summary.append({
            "subject_id": subj,
            "affected_side": rs[0].get("affected_side"),
            "side_confidence": rs[0].get("side_confidence"),
            "n_retargeted_trials": len(rs),
            "n_pass_trials": len(prs),
            "pass_trials": [r["trial_id"] for r in prs],
            "v_ref_pass_min_mps": round(min(speeds), 4) if speeds else None,
            "v_ref_pass_median_mps": round(float(np.median(speeds)), 4) if speeds else None,
            "v_ref_pass_max_mps": round(max(speeds), 4) if speeds else None,
            "subject_verdict": "PASS" if prs else "REJECT",
        })

    summary = {
        "n_trajectories": len(rows),
        "n_canonical_trial_trajectories": len(canonical),
        "n_variant_trajectories": len(variants),
        "n_pass_trajectories": len(pass_rows),
        "n_reject_trajectories": len(rows) - len(pass_rows),
        "n_pass_canonical_trials": len(pass_canonical),
        "n_subjects_retargeted": len(subject_summary),
        "n_subjects_pass": sum(1 for s in subject_summary if s["subject_verdict"] == "PASS"),
        "n_subjects_reject": sum(1 for s in subject_summary if s["subject_verdict"] == "REJECT"),
        "reject_reason_counts": dict(Counter(
            reason for r in rows for reason in (r["reject_reasons"].split(";") if r["reject_reasons"] else [])
        )),
        "warning_counts": dict(Counter(
            w for r in rows for w in (r["warnings"].split(";") if r["warnings"] else [])
        )),
        "canonical_pass_speed_quantiles_mps": (
            np.round(np.quantile([r["v_ref_mps"] for r in pass_canonical], [0, .25, .5, .75, 1]), 4).tolist()
            if pass_canonical else []
        ),
        "protected_reference_status": {
            r["key"]: {"verdict": r["verdict"], "reject_reasons": r["reject_reasons"]}
            for r in rows if r["key"] in {
                "Stroke50/TVC03/BWA6", "Stroke50/TVC03/BWA6_knee80",
                "Stroke50/TVC33/BWA04", "Stroke50/TVC39/BWA03"}
        },
        "subjects": subject_summary,
        "trajectories": [
            {k: r[k] for k in (
                "key", "subject_id", "trial_id", "is_canonical_trial", "is_variant",
                "frames", "duration_s", "v_ref_mps", "knee_L_rom_deg", "knee_R_rom_deg",
                "corr_L_vs_raw_knee", "corr_R_vs_raw_knee", "verdict", "reject_reasons")}
            for r in rows
        ],
        "criteria": {
            "min_duration_s": MIN_DURATION_S,
            "duration_resample_tolerance_s": DURATION_RESAMPLE_TOLERANCE_S,
            "min_duration_effective_s": round(MIN_DURATION_S - DURATION_RESAMPLE_TOLERANCE_S, 2),
            "joint_jump_deg": JOINT_JUMP_DEG,
            "min_corr_pass": MIN_CORR_PASS,
            "min_any_corr_pass": MIN_ANY_CORR_PASS,
            "min_v_ref_mps": MIN_VREF_MPS,
            "ground_site_min_z_m": GROUND_SITE_MIN_Z_M,
            "knee_min_deg": KNEE_MIN_DEG,
            "knee_max_deg": KNEE_MAX_DEG,
            "corr_method": "Pearson on 100 Hz retargeted hinge knee angle vs raw C3D KneeAngles channel, best offset in +-25 frames",
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[wrote] {csv_path}")
    print(f"[wrote] {out_dir / 'summary.json'}")
    print(json.dumps({k: summary[k] for k in (
        "n_trajectories", "n_canonical_trial_trajectories", "n_variant_trajectories",
        "n_pass_canonical_trials", "n_subjects_retargeted", "n_subjects_pass",
        "reject_reason_counts", "canonical_pass_speed_quantiles_mps",
        "protected_reference_status")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
