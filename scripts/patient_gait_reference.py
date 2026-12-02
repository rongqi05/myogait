#!/usr/bin/env python3
"""Build the gait-cycle reference curves for one StrokePiG subject.

Two independent sources are aligned here, which is what makes the import
auditable:

* ``excel``    the published per-subject sheet: sagittal joint angles and EMG
               normalised to 0-100 % of the gait cycle, split into ``Pside``
               (paretic) and ``Nside`` (non-paretic).
* ``c3d``      the raw trial: Vicon PiG joint-angle channels and marker
               trajectories at 100 Hz, from which a gait cycle is cut between
               two consecutive heel strikes of the same foot.

The script picks which C3D knee-angle channel matches ``Pside`` better, which
both identifies the paretic side for the trial and checks the
``SubNN <-> TVCnn`` numbering assumption.

    python scripts/patient_gait_reference.py --subject 1 --trial artifacts/.../TVC03/BWA6.c3d \
        --out runs/patient_import/TVC03/BWA6_gait_cycle.npz

    # rank all subjects by marker quality before picking one
    python scripts/patient_gait_reference.py --screen artifacts/datasets/stroke50/c3d/50_StrokePiG \
        --screen-csv runs/patient_import/screening.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EXCEL = Path("artifacts/datasets/stroke50/excel/MAT_normalizedData_PostStrokeAdults_v27-02-23.xlsx")
CHAR = Path("artifacts/datasets/stroke50/c3d/50_StrokePiG/SubjectChar.xlsx")


def subject_code(subject: int, char_path: Path = CHAR) -> str | None:
    """TVC code of ``SubNN``, from the column order of SubjectChar.xlsx.

    The characterisation sheet has one column per subject, whose order matches
    the folder names after sorting; that is the only place the anonymous
    ``SubNN`` numbering is tied to the public TVC codes.
    """
    try:
        import pandas as pd

        cols = [str(c).strip() for c in pd.read_excel(char_path, nrows=0).columns]
    except Exception:
        return None
    codes = [c for c in cols if c.upper().startswith("TVC")]
    return codes[subject - 1] if 0 <= subject - 1 < len(codes) else None


def read_excel_subject(path: Path, subject: int) -> dict:
    import pandas as pd

    sheet = f"Sub{subject:02d}"
    df = pd.read_excel(path, sheet_name=sheet)
    df = df.dropna(how="all")
    out = {c: df[c].to_numpy(dtype=float) for c in df.columns}
    out["_n"] = len(df)
    return out


def read_c3d(path: Path) -> tuple[dict, dict]:
    import ezc3d

    c = ezc3d.c3d(str(path))
    pts = c["data"]["points"]          # (4, n_markers, n_frames)
    labels = [l.strip() for l in c["parameters"]["POINT"]["LABELS"]["value"]]
    rate = float(c["parameters"]["POINT"]["RATE"]["value"][0])
    ch = {l: pts[:3, i].copy() for i, l in enumerate(labels)}
    return ch, {"rate_hz": rate, "frames": int(pts.shape[2]), "markers": len(labels)}


def heel_strikes(heel_xyz: np.ndarray, rate: float) -> np.ndarray:
    """Frame indices of heel strikes: local minima of heel height followed by contact."""
    z = heel_xyz[2]
    zs = np.convolve(z, np.ones(5) / 5.0, mode="same")
    thr = zs.min() + 0.15 * (zs.max() - zs.min())
    contact = zs <= thr
    idx = np.flatnonzero(contact[1:] & ~contact[:-1]) + 1
    return idx


def cycle_normalise(signal: np.ndarray, i0: int, i1: int, n: int = 101) -> np.ndarray:
    x = np.linspace(0.0, 1.0, i1 - i0, endpoint=False)
    xi = np.linspace(0.0, 1.0, n)
    return np.interp(xi, x, signal[i0:i1])


def resample101(y: np.ndarray) -> np.ndarray:
    return np.interp(np.linspace(0, 1, 101), np.linspace(0, 1, len(y)), y)


def shape_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / d) if d > 0 else float("nan")


def screen_one(i: int, excel: Path, cohort: Path) -> dict | None:
    """Marker-quality score of subject ``i`` on its first dynamic trial."""
    import glob

    code = subject_code(i)
    trials = sorted(glob.glob(str(cohort / code / "BWA*.c3d"))) if code else []
    if not trials:
        return None
    ex = read_excel_subject(excel, i)
    p_curve = resample101(ex["Pside_KneeAngles"])
    n_curve = resample101(ex["Nside_KneeAngles"])
    ch, meta = read_c3d(Path(trials[0]))
    best = None
    for side in ("L", "R"):
        strikes = heel_strikes(ch[f"{side}HEE"], meta["rate_hz"])
        if len(strikes) < 2:
            continue
        cyc = cycle_normalise(ch[f"{side}KneeAngles"][0], int(strikes[0]), int(strikes[1]))
        rp, rn = shape_corr(cyc, p_curve), shape_corr(cyc, n_curve)
        if best is None or rp > best[1]:
            best = (side, rp, rn)
    if best is None:
        return None
    side, rp, rn = best
    return {"subject": f"Sub{i:02d}", "code": code, "trial": Path(trials[0]).name,
            "side": side, "corr_paretic": round(rp, 4),
            "corr_nonparetic": round(rn, 4), "separation": round(abs(rp - rn), 4)}


def screen(cohort: Path, excel: Path, subjects: int = 50) -> list[dict]:
    """Rank every subject by how cleanly the C3D matches the paretic Excel curve.

    Selection matters: the paretic side is only identifiable when the two
    published curves differ enough to tell apart, and marker quality decides
    whether the C3D knee channel follows either.  ``separation`` is
    ``|corr(c3d, Pside) - corr(c3d, Nside)|`` for the better-matching side, so
    it is high only when the C3D picks out one side unambiguously.
    """
    rows = []
    for i in range(1, subjects + 1):
        try:
            row = screen_one(i, excel, cohort)
        except Exception as exc:  # unreadable sheet / C3D: skip, do not abort
            print(f"[skip] Sub{i:02d}: {str(exc)[:70]}")
            continue
        if row:
            rows.append(row)
    return sorted(rows, key=lambda r: -r["separation"])


def report_screening(rows: list[dict]) -> None:
    if not rows:
        print("no subject could be scored")
        return
    print(f"{'code':8} {'side':>4} {'corr_Pside':>11} {'corr_Nside':>11} {'separation':>11}")
    for r in rows:
        print(f"{r['code']:8} {r['side']:>4} {r['corr_paretic']:>11.3f} "
              f"{r['corr_nonparetic']:>11.3f} {r['separation']:>11.3f}")
    seps = np.array([r["separation"] for r in rows])
    print(f"\n{len(rows)} subjects scored; median separation {np.median(seps):.3f}; "
          f"separation > 0.5: {(seps > 0.5).sum()}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", type=int, help="1..50, i.e. the SubNN sheet")
    ap.add_argument("--trial", help="dynamic (BWA) C3D trial")
    ap.add_argument("--excel", default=str(EXCEL))
    ap.add_argument("--out", help="output npz (default: runs/patient_import/<trial>_gait_cycle.npz)")
    ap.add_argument("--screen", metavar="C3D_COHORT_DIR",
                    help="rank every subject's marker quality instead of analysing one trial")
    ap.add_argument("--screen-csv", help="write the screening table to this csv")
    args = ap.parse_args()

    if args.screen:
        rows = screen(Path(args.screen), Path(args.excel))
        report_screening(rows)
        if args.screen_csv and rows:
            import csv

            out = Path(args.screen_csv)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"[wrote] {out}")
        return 0

    if args.subject is None or args.trial is None:
        ap.error("--subject and --trial are required unless --screen is given")
    if args.out is None:
        args.out = f"runs/patient_import/{Path(args.trial).stem}_gait_cycle.npz"

    ex = read_excel_subject(Path(args.excel), args.subject)
    ch, meta = read_c3d(Path(args.trial))

    result = {"subject": f"Sub{args.subject:02d}", "trial": str(args.trial), "c3d": meta,
              "excel_samples": int(ex["_n"])}
    code = subject_code(args.subject)
    result["expected_subject_code"] = code
    result["code_matches_trial"] = bool(code and code.lower() in str(args.trial).lower())

    # --- cut one gait cycle per side from the C3D -------------------------
    cyc = {}
    for side in ("L", "R"):
        strikes = heel_strikes(ch[f"{side}HEE"], meta["rate_hz"])
        result[f"{side}_heel_strike_frames"] = strikes.tolist()
        if len(strikes) < 2:
            continue
        i0, i1 = int(strikes[0]), int(strikes[1])
        cycle = {k: cycle_normalise(ch[f"{side}{k}"][0], i0, i1) for k in
                 ("KneeAngles", "AnkleAngles", "HipAngles")}
        cycle["frame_span"] = [i0, i1]
        cyc[side] = cycle
    result["cycles"] = {s: {"frame_span": v["frame_span"]} for s, v in cyc.items()}

    # --- align the Excel paretic curve with the matching C3D side ---------
    p_knee = resample101(ex["Pside_KneeAngles"])
    n_knee = resample101(ex["Nside_KneeAngles"])
    best = None
    for side, c in cyc.items():
        r_p = shape_corr(c["KneeAngles"], p_knee)
        r_n = shape_corr(c["KneeAngles"], n_knee)
        result[f"corr_{side}_vs_Pside"] = round(r_p, 4)
        result[f"corr_{side}_vs_Nside"] = round(r_n, 4)
        if best is None or r_p > best[1]:
            best = (side, r_p)
    if best:
        result["paretic_side_from_c3d"] = best[0]
        result["paretic_side_corr"] = round(best[1], 4)
        result["paretic_side_confidence"] = (
            "high" if best[1] > 0.8 else "moderate" if best[1] > 0.5 else "low")
        c = cyc[best[0]]
        result["knee_range_deg"] = [round(float(c["KneeAngles"].min()), 2),
                                   round(float(c["KneeAngles"].max()), 2)]
        result["excel_paretic_knee_range_deg"] = [round(float(p_knee.min()), 2),
                                                  round(float(p_knee.max()), 2)]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"gait_phase": np.linspace(0, 1, 101),
              "excel_paretic_knee": p_knee, "excel_noparetic_knee": n_knee,
              "excel_paretic_ankle": resample101(ex["Pside_AnkleAngles"]),
              "excel_paretic_hip": resample101(ex["Pside_HipAngles"]),
              "excel_noparetic_ankle": resample101(ex["Nside_AnkleAngles"]),
              "excel_noparetic_hip": resample101(ex["Nside_HipAngles"])}
    for side, c in cyc.items():
        for k, v in c.items():
            if k != "frame_span":
                arrays[f"c3d_{side}_{k}"] = np.asarray(v)
    np.savez(out, **arrays)
    (out.with_suffix(".json")).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"[wrote] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
