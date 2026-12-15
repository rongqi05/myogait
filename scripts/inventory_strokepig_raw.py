#!/usr/bin/env python3
"""Inventory every raw StrokePiG C3D trial and infer the affected side.

Step 1 of the Stage-0 data build.  It reads the 50 subject folders under
``artifacts/datasets/stroke50/c3d/50_StrokePiG``, the published normalised gait
curves in the Excel workbook (``Pside`` / ``Nside``) and the subject
characterisation sheet, and writes one row per dynamic (``BWA``) trial.

For each trial it reports the raw duration, the horizontal COM net displacement
and mean speed, missing/short status, and -- when a complete gait cycle is
available -- the correlation of the C3D knee-angle channel with the Excel
``Pside`` / ``Nside`` curves (the same cycle-shape test used by
``patient_gait_reference.py`` for TVC33/TVC39).  The per-trial evidence is then
aggregated to one subject-level affected side (L/R) with a confidence score.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from patient_gait_reference import (  # noqa: E402
    CHAR,
    EXCEL,
    cycle_normalise,
    heel_strikes,
    resample101,
    shape_corr,
    subject_code,
)

MIN_DURATION_S = 3.0
MISSING_FRACTION_MAX = 0.05


def _kinematics_ok(labels, idx, name):
    return name in idx


def _finite_fraction(values: np.ndarray) -> float:
    return float(np.isfinite(values).all(axis=-1).mean()) if len(values) else 0.0


def _trial_side_scores(knee: dict[str, np.ndarray], heel_z: dict[str, np.ndarray],
                       rate: float, p_curve: np.ndarray, n_curve: np.ndarray) -> dict:
    out = {"L": {}, "R": {}}
    for side in ("L", "R"):
        if side not in knee or side not in heel_z:
            out[side] = {"status": "missing_channel"}
            continue
        z = np.asarray(heel_z[side], float)
        zs = np.convolve(z, np.ones(5) / 5.0, mode="same")
        thr = zs.min() + 0.15 * (zs.max() - zs.min())
        contact = zs <= thr
        strikes = np.flatnonzero(contact[1:] & ~contact[:-1]) + 1
        out[side]["n_heel_strikes"] = int(len(strikes))
        if len(strikes) < 2:
            out[side]["status"] = "no_full_cycle"
            continue
        i0, i1 = int(strikes[0]), int(strikes[1])
        if i1 - i0 < 3:
            out[side]["status"] = "short_cycle"
            continue
        cyc = cycle_normalise(knee[side], i0, i1)
        rp = shape_corr(cyc, p_curve)
        rn = shape_corr(cyc, n_curve)
        out[side].update({
            "status": "ok",
            "cycle_frame_span": [i0, i1],
            "corr_Pside": round(rp, 4),
            "corr_Nside": round(rn, 4),
            "separation": round(abs(rp - rn), 4),
        })
    if out["L"].get("status") == "ok" and out["R"].get("status") == "ok":
        score_l = ((out["L"]["corr_Pside"] - out["L"]["corr_Nside"])
                   + (out["R"]["corr_Nside"] - out["R"]["corr_Pside"]))
        evidence = "both_sides"
    elif out["L"].get("status") == "ok":
        score_l = out["L"]["corr_Pside"] - out["L"]["corr_Nside"]
        evidence = "left_only"
    elif out["R"].get("status") == "ok":
        score_l = out["R"]["corr_Nside"] - out["R"]["corr_Pside"]
        evidence = "right_only"
    else:
        score_l = None
        evidence = "none"
    return {"sides": out, "side_score_L": None if score_l is None else round(float(score_l), 4),
            "side_evidence": evidence}


def _read_trial(path: Path, p_curve: np.ndarray, n_curve: np.ndarray) -> dict:
    import ezc3d

    c = ezc3d.c3d(str(path))
    pts = c["data"]["points"]
    raw_labels = [l.strip() for l in c["parameters"]["POINT"]["LABELS"]["value"]]
    labels = []
    for lab in raw_labels:
        if ":" in lab:
            lab = lab.split(":", 1)[1]
        labels.append(lab.upper())
    idx = {name: i for i, name in enumerate(labels)}
    fps = float(c["parameters"]["POINT"]["RATE"]["value"][0])
    n_frames = int(pts.shape[2])
    duration = n_frames / fps if fps > 0 else float("nan")

    def channel(name: str) -> np.ndarray | None:
        if name not in idx:
            return None
        return pts[:3, idx[name]].T.astype(float)

    com = channel("CENTREOFMASS")
    lasi, rasi = channel("LASI"), channel("RASI")
    pelo = channel("PELO")
    if com is not None and _finite_fraction(com) >= 1.0 - MISSING_FRACTION_MAX:
        pos, pos_source = com, "CentreOfMass"
    elif lasi is not None and rasi is not None:
        pos, pos_source = (lasi + rasi) / 2.0, "LASI/RASI_midpoint"
    elif pelo is not None:
        pos, pos_source = pelo, "PELO"
    else:
        pos, pos_source = None, "missing"

    net_m = path_m = float("nan")
    if pos is not None:
        finite = np.isfinite(pos).all(axis=1)
        if finite.sum() >= 2:
            pf = pos[finite]
            net_m = float(np.linalg.norm(pf[-1, :2] - pf[0, :2]) / 1000.0)
            path_m = float(np.linalg.norm(np.diff(pf[:, :2], axis=0), axis=1).sum() / 1000.0)
    v_ref = net_m / duration if duration > 0 and np.isfinite(net_m) else float("nan")

    knee, heel_z = {}, {}
    for side in ("L", "R"):
        k = channel(f"{side}KNEEANGLES")
        h = channel(f"{side}HEE")
        if k is not None and _finite_fraction(k) >= 1.0 - MISSING_FRACTION_MAX:
            knee[side] = k[:, 0]
        if h is not None and _finite_fraction(h) >= 1.0 - MISSING_FRACTION_MAX:
            heel_z[side] = h[:, 2]

    missing = []
    if pos_source == "missing":
        missing.append("pelvis_/com_markers")
    for side in ("L", "R"):
        if side not in knee:
            missing.append(f"{side}KneeAngles")
        if side not in heel_z:
            missing.append(f"{side}HEE")
    for name in ("LASI", "RASI", "LHEE", "RHEE", "LKNE", "RKNE", "LANK", "RANK"):
        if name not in idx:
            missing.append(name)

    side_info = _trial_side_scores(knee, heel_z, fps, p_curve, n_curve)
    short = duration < MIN_DURATION_S
    status = "short" if short else ("missing" if missing else "eligible")
    return {
        "frames": n_frames,
        "fps": round(fps, 3),
        "duration_s": round(duration, 3),
        "pos_source": pos_source,
        "walking_distance_m": round(net_m, 4) if np.isfinite(net_m) else None,
        "path_length_m": round(path_m, 4) if np.isfinite(path_m) else None,
        "v_ref_mps": round(v_ref, 4) if np.isfinite(v_ref) else None,
        "raw_knee_rom_L_deg": round(float(np.ptp(knee["L"])), 2) if "L" in knee else None,
        "raw_knee_rom_R_deg": round(float(np.ptp(knee["R"])), 2) if "R" in knee else None,
        "missing": ";".join(sorted(set(missing))),
        "short": bool(short),
        "eligible": bool(status == "eligible"),
        "status": status,
        **side_info,
    }


def _parse_float(value):
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return None if not np.isfinite(value) else float(value)
    text = str(value).strip().replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _subject_metadata(char_path: Path) -> dict[str, dict]:
    import pandas as pd

    df = pd.read_excel(char_path, sheet_name="Sheet1")
    codes = [str(c).strip() for c in df.columns if str(c).strip().upper().startswith("TVC")]
    wanted = {"Bodymass": "body_mass_kg", "Height": "height_mm",
              "LLegLength": "leg_length_l_mm", "RLegLength": "leg_length_r_mm"}
    out = {code: {} for code in codes}
    for _, row in df.iterrows():
        label = str(row["LABEL"]).strip()
        if label not in wanted:
            continue
        for code in codes:
            out[code][wanted[label]] = _parse_float(row[code])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default=str(ROOT / "artifacts/datasets/stroke50/c3d/50_StrokePiG"))
    ap.add_argument("--excel", default=str(ROOT / EXCEL) if not Path(EXCEL).is_absolute() else str(EXCEL))
    ap.add_argument("--char", default=str(ROOT / CHAR) if not Path(CHAR).is_absolute() else str(CHAR))
    ap.add_argument("--out-dir", default=str(ROOT / "reports/stage0_dataset"))
    args = ap.parse_args()

    import pandas as pd

    cohort = Path(args.cohort)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_by_subject = _subject_metadata(Path(args.char))

    xl = pd.ExcelFile(args.excel)
    excel_curves = {}
    for i in range(1, 51):
        df = pd.read_excel(args.excel, sheet_name=f"Sub{i:02d}").dropna(how="all")
        excel_curves[f"Sub{i:02d}"] = {
            "Pside_KneeAngles": resample101(df["Pside_KneeAngles"].to_numpy(float)),
            "Nside_KneeAngles": resample101(df["Nside_KneeAngles"].to_numpy(float)),
        }

    rows = []
    subjects = sorted(p.name for p in cohort.iterdir() if p.is_dir() and p.name.upper().startswith("TVC"))
    trial_files = []
    for subj in subjects:
        for p in sorted((cohort / subj).glob("[Bb][Ww][Aa]*.c3d")):
            trial_files.append(p)
    if not trial_files:
        raise SystemExit(f"no dynamic BWA C3D files found under {cohort}")

    for path in sorted(trial_files, key=lambda p: (p.parent.name, p.name)):
        subj = path.parent.name
        match = re.match(r"TVC0*(\d+)", subj.upper())
        subject_number = int(match.group(1)) if match else None
        sub_id = subject_code(subject_number, Path(args.char)) if subject_number else None
        # subject_code expects SubNN and derives SubNN from TVC ordering; use direct column order instead
        import pandas as pd

        codes = [str(c).strip() for c in pd.read_excel(args.char, nrows=0).columns
                 if str(c).strip().upper().startswith("TVC")]
        sub_id = f"Sub{codes.index(subj) + 1:02d}" if subj in codes else None
        curves = excel_curves.get(sub_id, {})
        info = _read_trial(path, curves["Pside_KneeAngles"], curves["Nside_KneeAngles"])
        trial_id = re.sub(r"[^A-Za-z0-9]+", "", path.stem).upper()
        row = {
            "subject_id": subj,
            "sub_id": sub_id,
            "trial_id": trial_id,
            "trial_file": path.name,
            "relative_path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "frames": info["frames"],
            "fps": info["fps"],
            "duration_s": info["duration_s"],
            "walking_distance_m": info["walking_distance_m"],
            "path_length_m": info["path_length_m"],
            "v_ref_mps": info["v_ref_mps"],
            "raw_knee_rom_L_deg": info["raw_knee_rom_L_deg"],
            "raw_knee_rom_R_deg": info["raw_knee_rom_R_deg"],
            "pos_source": info["pos_source"],
            "L_corr_Pside": info["sides"]["L"].get("corr_Pside"),
            "L_corr_Nside": info["sides"]["L"].get("corr_Nside"),
            "L_cycles": info["sides"]["L"].get("n_heel_strikes"),
            "R_corr_Pside": info["sides"]["R"].get("corr_Pside"),
            "R_corr_Nside": info["sides"]["R"].get("corr_Nside"),
            "R_cycles": info["sides"]["R"].get("n_heel_strikes"),
            "trial_side_score_L": info["side_score_L"],
            "trial_side_evidence": info["side_evidence"],
            "missing": info["missing"],
            "short": info["short"],
            "eligible": info["eligible"],
            "status": info["status"],
        }
        rows.append(row)

    # subject-level affected-side aggregation
    by_subject = defaultdict(list)
    for r in rows:
        by_subject[r["subject_id"]].append(r)

    patient_rows = []
    for subj in sorted(by_subject):
        trs = by_subject[subj]
        scores = [r["trial_side_score_L"] for r in trs if r["trial_side_score_L"] is not None]
        if scores:
            mean_score = float(np.mean(scores))
            side = "L" if mean_score > 0 else "R"
            abs_mean = abs(mean_score)
            conf = "high" if abs_mean >= 0.5 else ("moderate" if abs_mean >= 0.2 else "low")
        else:
            mean_score, side, conf = 0.0, "unknown", "none"
        for r in trs:
            r["affected_side"] = side
            r["side_confidence"] = conf
            r["subject_side_score_L"] = round(mean_score, 4)
        eligible = [r for r in trs if r["eligible"]]
        speeds = [r["v_ref_mps"] for r in eligible if r["v_ref_mps"] is not None]
        meta = meta_by_subject.get(subj, {})
        patient_rows.append({
            "subject_id": subj,
            "sub_id": trs[0]["sub_id"],
            "affected_side": side,
            "side_confidence": conf,
            "side_score_L": round(mean_score, 4),
            "n_trials": len(trs),
            "n_eligible_trials": len(eligible),
            "n_short_trials": sum(1 for r in trs if r["short"]),
            "n_missing_trials": sum(1 for r in trs if r["status"] == "missing"),
            "eligible_trials": ";".join(r["trial_id"] for r in eligible),
            "v_ref_min_mps": round(min(speeds), 4) if speeds else None,
            "v_ref_median_mps": round(float(np.median(speeds)), 4) if speeds else None,
            "v_ref_max_mps": round(max(speeds), 4) if speeds else None,
            **{k: meta.get(k) for k in ("body_mass_kg", "height_mm", "leg_length_l_mm", "leg_length_r_mm")},
        })

    trial_csv = out_dir / "strokepig_raw_inventory.csv"
    with trial_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    patient_csv = out_dir / "strokepig_patient_metadata.csv"
    with patient_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(patient_rows[0].keys()))
        writer.writeheader()
        writer.writerows(patient_rows)

    summary = {
        "cohort": str(Path(args.cohort).relative_to(ROOT)) if Path(args.cohort).is_relative_to(ROOT) else args.cohort,
        "n_subjects": len(patient_rows),
        "n_trials": len(rows),
        "n_eligible_trials": sum(1 for r in rows if r["eligible"]),
        "n_short_trials": sum(1 for r in rows if r["short"]),
        "n_missing_trials": sum(1 for r in rows if r["status"] == "missing"),
        "n_subjects_with_eligible_trial": sum(1 for p in patient_rows if p["n_eligible_trials"] > 0),
        "n_subjects_without_eligible_trial": [p["subject_id"] for p in patient_rows if p["n_eligible_trials"] == 0],
        "side_counts": {
            "L": sum(1 for p in patient_rows if p["affected_side"] == "L"),
            "R": sum(1 for p in patient_rows if p["affected_side"] == "R"),
            "unknown": sum(1 for p in patient_rows if p["affected_side"] == "unknown"),
        },
        "side_confidence_counts": {
            c: sum(1 for p in patient_rows if p["side_confidence"] == c)
            for c in ("high", "moderate", "low", "none")
        },
        "duration_threshold_s": MIN_DURATION_S,
        "short_trials": [
            {"subject_id": r["subject_id"], "trial_id": r["trial_id"],
             "duration_s": r["duration_s"], "frames": r["frames"]}
            for r in rows if r["short"]
        ],
        "missing_trials": [
            {"subject_id": r["subject_id"], "trial_id": r["trial_id"],
             "missing": r["missing"]}
            for r in rows if r["status"] == "missing"
        ],
    }
    (out_dir / "raw_inventory_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"[wrote] {trial_csv}")
    print(f"[wrote] {patient_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
