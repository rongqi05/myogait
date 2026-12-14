#!/usr/bin/env python3
"""Phase 1 analysis: where does the frozen policy lose the first support transfer?

Reads the 2 ms capture written by ``scripts/phase1_capture.py`` and answers the
three Phase-1 questions per seed on ``0.5–2.0 s`` plus the falling step:

1. lateral balance: the COM's lateral velocity relative to the loaded foot,
   ``Δẏ_CoM-foot``, against the reference's own value on the same clock; and the
   extrapolated COM (XCoM = y + ẏ/ω0, ω0 = sqrt(g/l)) against the loaded foot's
   contact polygon, with the exact time it leaves it;
2. reference frontal plane (is the knee fix leaking into it?): pelvis list /
   axial rotation / hip adduction of both references, plus the lateral offsets of
   the 16 mimic sites;
3. policy side: lateral ground-reaction impulse per stance and the hip
   ab-/adductor muscle output (glmed/glmin/tfl/addlong/addmag) per stance.

Support phases come from the 2 ms vertical force with the repository criterion
(>20 N, gaps < 0.15 s merged, phases < 0.10 s dropped).  Nothing here is trained.

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/phase1_analyse.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FORCE_N = 20.0
MERGE_GAP_S = 0.15
MIN_STANCE_S = 0.10
T_LO, T_HI = 0.5, 2.0
G = 9.81
HIP_MUSCLES = ("glmed", "glmin", "tfl", "addlong", "addmag")


def episodes(mask, dt, gap_s=0.0, min_s=0.0):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs, start, prev = [], idx[0], idx[0]
    for k in idx[1:]:
        if k != prev + 1:
            runs.append([start, prev])
            start = k
        prev = k
    runs.append([start, prev])
    if gap_s > 0:
        merged = [runs[0]]
        for s, e in runs[1:]:
            if (s - merged[-1][1]) * dt <= gap_s:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        runs = merged
    return [(s, e) for s, e in runs if (e - s + 1) * dt >= min_s]


def load(root: Path, arm: str, seed: int) -> dict:
    d = np.load(root / arm / f"seed{seed}.npz")
    return {k: d[k] for k in d.files}


def ref(arm_dir: Path) -> dict:
    d = np.load(arm_dir / "reference.npz")
    return {k: d[k] for k in d.files}


def stance_phases(rec):
    dt = float(rec["s_t"][1] - rec["s_t"][0])
    out = []
    for side in ("l", "r"):
        for s, e in episodes(rec[f"s_fz_{side}"] > FORCE_N, dt, MERGE_GAP_S, MIN_STANCE_S):
            out.append({"side": side, "s": s, "e": e,
                        "t0": float(rec["s_t"][s]), "t1": float(rec["s_t"][e]),
                        "mean_fz": float(rec[f"s_fz_{side}"][s:e + 1].mean())})
    out.sort(key=lambda r: r["t0"])
    return out, dt


def ref_value(refrec, key, t):
    """Linear interpolation of a (T, d) reference series at times t."""
    arr = np.asarray(refrec[key], float)
    if arr.ndim == 1:
        return np.interp(t, refrec["t"], arr)
    return np.stack([np.interp(t, refrec["t"], arr[:, j]) for j in range(arr.shape[1])],
                    axis=1)


def smooth(x, n):
    """Moving average with edge padding (zero padding would fake a step)."""
    if n <= 1:
        return np.asarray(x, float)
    k = np.ones(n) / n
    pad = n // 2
    xp = np.pad(np.asarray(x, float), (pad, n - 1 - pad), mode="edge")
    return np.convolve(xp, k, mode="valid")


def analyse_seed(rec, refrec, arm: str, seed: int, dt: float):
    t = rec["s_t"]
    com = rec["s_com"]
    rows = []
    phases, _ = stance_phases(rec)
    # lateral velocity of the COM, 20 ms smoothed derivative of the substep series
    vel_y = np.gradient(smooth(com[:, 1], 5), dt)
    # full-series derivatives of (COM_y - foot_y) per side, then sliced per phase
    d_full = {}
    for side in ("l", "r"):
        foot_all = rec[f"s_calcn_{side}"][:, 1]
        d_full[side] = np.gradient(
            smooth(com[:, 1] - foot_all, 5) * 0 + (com[:, 1] - foot_all), 5) / dt if False else \
            np.gradient(smooth(com[:, 1] - foot_all, 5), dt)
    for ph in phases:
        side = ph["side"]
        if ph["t1"] < T_LO or ph["t0"] > T_HI + 0.35:
            continue
        s, e = ph["s"], ph["e"]
        foot = rec[f"s_calcn_{side}"][s:e + 1]
        # COM lateral velocity relative to the loaded foot = COM velocity, since
        # the foot is (nearly) stationary in stance; express it outward-positive
        out_sign = 1.0 if side == "l" else -1.0
        v_rel = out_sign * vel_y[s:e + 1]
        # reference counterpart: same clock, same side, same duration
        rcom = ref_value(refrec, "com", t[s:e + 1])
        rfoot = ref_value(refrec, f"foot_{side}", t[s:e + 1])
        # derivative of (com_y - foot_y), precomputed on the full series so the
        # window edges do not produce derivative spikes
        d_sim = d_full[side][s:e + 1]
        # reference: same quantity on the reference's own 100 Hz series, sliced by
        # the same clock (the reference's derivative is computed once, globally)
        if "_dref" not in refrec:
            refrec["_dref"] = {sd: np.gradient(
                smooth(np.asarray(refrec["com"])[:, 1] - np.asarray(refrec[f"foot_{sd}"])[:, 1], 5),
                0.01) for sd in ("l", "r")}
        d_ref_full = refrec["_dref"][side]
        d_ref = np.interp(t[s:e + 1], refrec["t"], d_ref_full)
        # XCoM vs the loaded foot's contact polygon
        ymin, ymax = rec[f"s_ymin_{side}"][s:e + 1], rec[f"s_ymax_{side}"][s:e + 1]
        l_eff = np.maximum(com[s:e + 1, 2] - foot[:, 2], 0.2)
        w0 = np.sqrt(G / l_eff)
        xcom = com[s:e + 1, 1] + vel_y[s:e + 1] / w0
        # a contact polygon needs a moment to form (touchdown is a single point),
        # so only judge the XCoM from 80 ms after the phase starts and only when
        # the polygon is at least 5 cm wide
        warm = np.arange(s, e + 1) >= s + int(round(0.08 / dt))
        wide = (ymax - ymin) >= 0.05
        valid = np.isfinite(ymin) & np.isfinite(ymax) & wide & warm
        margin = np.where(valid, np.minimum(xcom - ymin, ymax - xcom), np.nan)
        # sustained exit: >=50 ms with the XCoM outside the polygon
        out_run = int(round(0.05 / dt))
        outside = np.zeros(len(xcom), bool)
        outside[valid] = (xcom[valid] > ymax[valid]) | (xcom[valid] < ymin[valid])
        i_out = -1
        if outside.sum() >= out_run:
            c = np.convolve(outside.astype(int), np.ones(out_run, int), mode="valid")
            hit = np.flatnonzero(c == out_run)
            if len(hit):
                i_out = int(hit[0])
        fy = rec[f"s_fy_{side}"][s:e + 1]
        rows.append({
            "arm": arm, "seed": seed, "side": side,
            "t0": round(ph["t0"], 3), "t1": round(ph["t1"], 3),
            "dur_s": round(ph["t1"] - ph["t0"], 3),
            "mean_fz_n": round(ph["mean_fz"], 0),
            "dydt_sim_out_cm_s": round(float(np.mean(v_rel)) * 100, 2),
            "d_com_foot_sim_cm_s": round(float(np.mean(d_sim)) * 100, 2),
            "d_com_foot_ref_cm_s": round(float(np.mean(d_ref)) * 100, 2),
            "delta_vs_ref_cm_s": round(float(np.mean(d_sim - d_ref)) * 100, 2),
            "net_drift_cm": round(float(np.sum(d_sim) * dt) * 100, 1),
            "frac_out_pos": round(float(np.mean(d_sim > 0.02)), 2),
            "reversal_after_peak_cm_s": (
                round(float(np.min(d_sim[int(np.argmax(d_sim)):])) * 100, 1)
                if len(d_sim) else float("nan")),
            "xcom_margin_min_cm": round(float(np.nanmin(margin)) * 100, 2)
            if np.isfinite(margin).any() else float("nan"),
            "xcom_out_at_s": round(float(t[s + i_out]), 3) if i_out >= 0 else float("nan"),
            "fy_impulse_ns": round(float(np.sum(fy) * dt), 2),
        })
    return rows


def ref_audit(arm_dir_b: Path, arm_dir_k: Path):
    A, B = ref(arm_dir_b), ref(arm_dir_k)
    t = A["t"]
    sel = (t >= T_LO) & (t <= T_HI)
    out = {"t0": T_LO, "t1": T_HI, "joints": [], "sites": [], "com_lateral_drift_mm": 0.0}
    import mujoco

    from _env_builder import build_eval_bundle, env_model

    bundle = build_eval_bundle(checkpoint_path="artifacts/checkpoints/checkpoint_12500",
                              motion_path="Stroke50/TVC03/BWA6")
    m = env_model(bundle.env)
    names = ("flex_extension", "lat_bending", "axial_rotation",
             "hip_adduction_r", "hip_adduction_l", "hip_flexion_r", "hip_flexion_l")
    for n in names:
        a = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
        x, y = np.degrees(A["qpos"][sel, a]), np.degrees(B["qpos"][sel, a])
        out["joints"].append({"joint": n,
                              "bwa6_mean_deg": round(float(x.mean()), 2),
                              "knee80_mean_deg": round(float(y.mean()), 2),
                              "max_abs_diff_deg": round(float(np.abs(x - y).max()), 2),
                              "corr": round(float(np.corrcoef(x, y)[0, 1]), 3)
                              if np.std(x) > 1e-9 else float("nan")})
    site_names = [str(s) for s in A["site_names"]]
    ra = A["site_rpos"][sel].reshape(len(t[sel]), len(site_names), 3)
    rb = B["site_rpos"][sel].reshape(len(t[sel]), len(site_names), 3)
    for i, nm in enumerate(site_names):
        out["sites"].append({"site": nm,
                             "bwa6_lat_cm": round(float(ra[:, i, 1].mean()) * 100, 2),
                             "knee80_lat_cm": round(float(rb[:, i, 1].mean()) * 100, 2),
                             "max_abs_diff_cm": round(float(np.abs(ra[:, i, 1] - rb[:, i, 1]).max()) * 100, 2)})
    out["com_lateral_drift_mm"] = round(float((B["com"][int(T_HI / 0.01), 1]
                                               - A["com"][int(T_HI / 0.01), 1])), 6)
    return out


def muscle_audit(recs, arm: str, checkpoint: str = "artifacts/checkpoints/checkpoint_12500"):
    """Hip ab-/adductor output on the loaded side, first two stances.

    ``checkpoint`` only matters for the actuator *names* (the model is shared),
    but passing it explicitly keeps the audit tied to the policy that produced
    the recorded ``c_act``/``c_actuator_force``.
    """
    import mujoco

    from _env_builder import build_eval_bundle, env_model

    bundle = build_eval_bundle(checkpoint_path=checkpoint,
                              motion_path=f"Stroke50/TVC03/{arm}")
    m = env_model(bundle.env)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    idx = {s: [i for i, a in enumerate(names)
               if a.endswith(f"_{s}") and any(k in a.lower() for k in HIP_MUSCLES)]
           for s in ("l", "r")}
    out = []
    for seed, rec in recs.items():
        t = rec["c_t"]
        act, force = rec["c_act"], rec["c_actuator_force"]
        for side in ("l", "r"):
            sel = (t >= T_LO) & (t <= T_HI)
            sub = act[sel][:, idx[side]]
            fsub = force[sel][:, idx[side]]
            out.append({"seed": seed, "side": side,
                        "act_mean": round(float(sub.mean()), 4),
                        "act_peak": round(float(sub.max()), 4),
                        "force_mean_n": round(float(fsub.mean()), 1),
                        "force_peak_n": round(float(np.abs(fsub).max()), 1),
                        "per_muscle": {names[i]: {
                            "act_mean": round(float(act[sel][:, i].mean()), 4),
                            "force_mean_n": round(float(force[sel][:, i].mean()), 1)}
                            for i in idx[side]}})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/phase1")
    ap.add_argument("--arms", nargs="+", default=["BWA6", "BWA6_knee80"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--table", default="reports/phase1_transitions.csv")
    ap.add_argument("--out", default="runs/phase1/summary.json")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500",
                    help="policy whose muscle output is audited (names come from its model)")
    args = ap.parse_args()

    root = Path(args.root)
    all_rows = []
    per_arm = {}
    for arm in args.arms:
        refrec = ref(root / arm)
        recs = {}
        for seed in args.seeds:
            rec = load(root, arm, seed)
            recs[seed] = rec
            dt = float(rec["s_t"][1] - rec["s_t"][0])
            all_rows.extend(analyse_seed(rec, refrec, arm, seed, dt))
            per_arm.setdefault(arm, {})[seed] = {
                "t_end": round(float(rec["c_t"][-1]), 2),
                "end": "fall" if bool(rec["c_done"][-1]) else "window_end",
            }
        per_arm[arm]["muscles"] = muscle_audit(recs, arm, args.checkpoint)

    tpath = Path(args.table)
    tpath.parent.mkdir(parents=True, exist_ok=True)
    keys = list(all_rows[0])
    with tpath.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    print(f"[wrote] {tpath}")

    audit = ref_audit(root / "BWA6", root / "BWA6_knee80")
    summary = {"phases": all_rows, "reference_audit": audit, "arms": per_arm}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"[wrote] {args.out}")

    print("\n=== 支撑相（0.5–2.35 s）质心-承重足横向速度：仿真 vs 参考 ===")
    print(f"{'arm':>7} {'seed':>4} {'side':>4} {'t0':>5} {'dur':>5} "
          f"{'sim':>7} {'ref':>7} {'Δ':>7} {'净漂':>6} {'反超':>6} {'Fy冲量':>7}")
    for r in all_rows:
        print(f"{r['arm']:>7} {r['seed']:>4} {r['side']:>4} {r['t0']:5.2f} {r['dur_s']:5.2f} "
              f"{r['d_com_foot_sim_cm_s']:7.1f} {r['d_com_foot_ref_cm_s']:7.1f} "
              f"{r['delta_vs_ref_cm_s']:7.1f} {r['net_drift_cm']:6.1f} "
              f"{r['reversal_after_peak_cm_s']:6.1f} {r['fy_impulse_ns']:7.1f}")

    print("\n=== 参考前额面审计（0.5–2.0 s，BWA6 vs knee80）===")
    print(f"{'joint':20s} {'BWA6':>8} {'knee80':>8} {'max|Δ|':>7} {'corr':>7}")
    for j in audit["joints"]:
        print(f"{j['joint']:20s} {j['bwa6_mean_deg']:8.2f} {j['knee80_mean_deg']:8.2f} "
              f"{j['max_abs_diff_deg']:7.2f} {j['corr']:7.3f}")
    print(f"{'site':20s} {'BWA6 y':>8} {'knee80 y':>9} {'max|Δ|':>7}   (cm)")
    for s in audit["sites"]:
        print(f"{s['site']:20s} {s['bwa6_lat_cm']:8.2f} {s['knee80_lat_cm']:9.2f} "
              f"{s['max_abs_diff_cm']:7.2f}")

    print("\n=== 髋内外展肌（0.5–2.0 s，act 与力）===")
    for arm in args.arms:
        mus = per_arm[arm]["muscles"]
        for side in ("l", "r"):
            sel = [m for m in mus if m["side"] == side]
            for m in sel:
                pm = m["per_muscle"]
                detail = " ".join(f"{k.replace('_l','').replace('_r','')}={v['act_mean']:.3f}/"
                                  f"{v['force_mean_n']:.0f}N" for k, v in sorted(pm.items()))
                print(f"   seed {m['seed']} {side}: {detail}")
            print(f"{arm:>12} {side}: act mean {np.mean([m['act_mean'] for m in sel]):.4f} "
                  f"peak {np.max([m['act_peak'] for m in sel]):.4f} | "
                  f"force mean {np.mean([m['force_mean_n'] for m in sel]):.1f} N "
                  f"peak {np.max([m['force_peak_n'] for m in sel]):.0f} N")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
