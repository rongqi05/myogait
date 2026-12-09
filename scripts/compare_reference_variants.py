#!/usr/bin/env python3
"""Score a retargeting variant against the baseline on the accepted criteria.

Given the baseline reference and one or more variants produced by
``scripts/retarget_knee_relative.py``, report the numbers the fix was supposed to
move, plus the ones that must not regress:

    stance travel on the patient's own stance windows   (target >= 12 deg)
    time from touchdown to the most-extended instant     (target 0.47-0.55 s)
    right foot frames within 15 mm of the floor          (must stay >= 75 %)
    geometric penetration                                (must not get worse)
    loaded foot slip                                     (must not increase)
    left-knee stance travel                              (must not drop >10 %)

Run::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/compare_reference_variants.py \\
            --base ~/.musclemimic/caches/AMASS/MyoFullBody/gmr/Stroke50/TVC03/BWA6.npz \\
            --variant new=~/.musclemimic/caches/C3D/MyoFullBody/gmr/BWA6_knee2.npz
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from knee_phase_alignment import from_qpos
from reference_foot_clearance import foot_geoms, floor_geom, measure

CACHE = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr/Stroke50/TVC03/BWA6.npz"
KNEE_R, KNEE_L = "knee_angle_r", "knee_angle_l"


def stance_metrics(knee: np.ndarray, windows, fps: float, dur: float) -> tuple[list, list]:
    t = np.linspace(0.0, dur, len(knee))
    ts = np.arange(len(knee)) / fps
    ranges, times = [], []
    for a, b in windows:
        ia, ib = int(round(a * fps)), int(round(b * fps))
        seg = np.interp(ts[ia : ib + 1], t, knee)
        ranges.append(float(seg.max() - seg.min()))
        times.append(float(np.argmin(seg)) / fps)
    return ranges, times


def stance_drift(xy: np.ndarray, clearance: np.ndarray, fps: float, band: float = 0.015) -> dict:
    """Net horizontal displacement of the toe over each loaded interval.

    Not a pure material-point slip: the foot still rolls from heel to toe, so this
    is an upper bound.  It is used only as a before/after check on the same
    measurement, never as an absolute slip number.
    """
    from playback_contact_audit import episodes

    loaded = clearance <= band
    spans = episodes(loaded, 1.0 / fps, 0.15, 0.10)
    disp = [float(np.linalg.norm(xy[b] - xy[a])) for a, b in spans if b > a + 5]
    return {"stance_drift_m": float(np.mean(disp)) if disp else float("nan"),
            "n_intervals": len(disp), "loaded_fraction": float(loaded.mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(CACHE))
    ap.add_argument("--variant", nargs="+", default=[],
                    help="name=path pairs, e.g. knee2=/path/to/BWA6_knee2.npz")
    ap.add_argument("--windows_json", default="runs/right_knee_samewindow/samewindow.json")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--key", default="Stroke50/TVC03/BWA6")
    ap.add_argument("--out_dir", default="runs/reference_variants")
    ap.add_argument("--table", default="reports/reference_variants.csv")
    args = ap.parse_args()

    import mujoco

    from _env_builder import build_eval_bundle, env_data, env_model

    w = json.loads(Path(args.windows_json).read_text())
    windows = [tuple(x) for x in w["windows_from_patient_s"]]
    dur = float(w["c3d_duration_s"])
    fps = 100.0

    jn = np.load(CACHE)["joint_names"]
    jt = np.load(CACHE)["jnt_type"]

    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.key)
    model, data = env_model(bundle.env), env_data(bundle.env)
    floor = floor_geom(model)
    gids = {s: foot_geoms(model, s) for s in ("left", "right")}
    knee_r = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, KNEE_R)])
    knee_l = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, KNEE_L)])
    # Toe site, not the calcaneus: during stance the heel lifts and the ankle
    # travels forward, so the ankle origin would count the heel-toe roll as slip.
    # The toe contact point is the one that is supposed to stay put.
    calcn = {s: model.site(f"{s[0]}_toes_touch").id for s in ("left", "right")}

    variants = [("base", args.base)]
    for spec in args.variant:
        name, _, path = spec.partition("=")
        variants.append((name, str(Path(path).expanduser())))

    rows = []
    for name, path in variants:
        qpos = np.asarray(np.load(path, allow_pickle=True)["qpos"], float)
        d = from_qpos(path, joint_names=jn, jnt_type=jt)
        kr = np.asarray(d["right"]["knee"], float)
        kl = np.asarray(d["left"]["knee"], float)
        r_r, t_r = stance_metrics(kr, windows, fps, dur)
        r_l, _ = stance_metrics(kl, windows, fps, dur)

        m = measure(qpos, model, data, gids, floor,
                    {s: [model.site(f"{p}_touch").id for p in (f"{s[0]}_foot", f"{s[0]}_toes")]
                     for s in ("left", "right")})
        # foot XY needs its own forward pass
        xy = {s: np.zeros((len(qpos), 2)) for s in ("left", "right")}
        for i in range(len(qpos)):
            data.qpos[:] = qpos[i]
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            for s in ("left", "right"):
                xy[s][i] = data.site_xpos[calcn[s]][:2]
        slip = {s: stance_drift(xy[s], m["clearance"][s], fps) for s in ("left", "right")}

        rows.append({
            "variant": name,
            "path": path,
            "right_stance_range_deg": round(float(np.mean(r_r)), 2),
            "right_stance_range_sd": round(float(np.std(r_r)), 2),
            "right_stance_per_window": [round(v, 1) for v in r_r],
            "right_time_to_max_ext_s": round(float(np.mean(t_r)), 3),
            "right_time_per_window": [round(v, 2) for v in t_r],
            "left_stance_range_deg": round(float(np.mean(r_l)), 2),
            "right_rom_deg": round(float(kr.max() - kr.min()), 2),
            "right_knee_mean_deg": round(float(kr.mean()), 2),
            "left_rom_deg": round(float(kl.max() - kl.min()), 2),
            "right_frac_within_15mm": round(float(np.mean(m["clearance"]["right"] <= 0.015)), 3),
            "right_penetration_mm": round(float(m["clearance"]["right"].min() * 1000), 2),
            "left_penetration_mm": round(float(m["clearance"]["left"].min() * 1000), 2),
            "right_stance_drift_m": round(slip["right"]["stance_drift_m"], 3),
            "left_stance_drift_m": round(slip["left"]["stance_drift_m"], 3),
            "pelvis_mean_m": round(float(m["pelvis_z"].mean()), 4),
        })

    base = rows[0]
    print(f"{'variant':10}{'R stance':>10}{'t_maxext':>10}{'L stance':>10}{'R ≤15mm':>9}"
          f"{'R pen':>8}{'R toe':>8}{'pelvis':>8}")
    for r in rows:
        print(f"{r['variant'][:9]:10}{r['right_stance_range_deg']:>10.2f}"
              f"{r['right_time_to_max_ext_s']:>10.2f}{r['left_stance_range_deg']:>10.2f}"
              f"{r['right_frac_within_15mm']:>9.2f}{r['right_penetration_mm']:>8.1f}"
              f"{r['right_stance_drift_m']:>8.3f}{r['pelvis_mean_m']:>8.4f}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "variants.json").write_text(json.dumps({"windows": windows, "rows": rows}, indent=2))
    csv_path = Path(args.table)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    for r in rows[1:]:
        print(f"\n[{r['variant']}] vs base")
        print(f"  承重期变化 {base['right_stance_range_deg']:.2f} -> {r['right_stance_range_deg']:.2f}"
              f"  ({(r['right_stance_range_deg']/base['right_stance_range_deg']-1)*100:+.0f}%, 目标 >=12)")
        print(f"  最伸直时刻 {base['right_time_to_max_ext_s']:.2f} -> {r['right_time_to_max_ext_s']:.2f}"
              f"  (目标 0.47-0.55)")
        print(f"  右脚 ≤15mm {base['right_frac_within_15mm']:.2f} -> {r['right_frac_within_15mm']:.2f}")
        print(f"  右/左穿地 {r['right_penetration_mm']:.1f}/{r['left_penetration_mm']:.1f} mm；"
              f"右脚每次支撑的趾端位移 {base['right_stance_drift_m']:.3f} -> {r['right_stance_drift_m']:.3f} m")
        print(f"  左膝承重期变化 {base['left_stance_range_deg']:.2f} -> {r['left_stance_range_deg']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
