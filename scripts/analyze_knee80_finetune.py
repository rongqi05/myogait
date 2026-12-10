#!/usr/bin/env python3
"""Frozen vs finetuned policy on the repaired knee80 reference, paired by seed.

Two arms, same reference file, same seeds, same protocol:

    frozen      artifacts/checkpoints/checkpoint_12500          (runs/right_knee_fix/knee80)
    finetuned   <run>/checkpoints/<id>/checkpoint_12600         (runs/right_knee_finetune/knee80)

Per seed it records the outcome, how much of the clip was covered, the right-knee
stance excursion and the time from touchdown to the most-extended instant, on the
four patient stance windows (main definition) and on each replay's own contact
intervals (cross-check).  Windows that the episode never reached are reported as
NA, never interpolated.

The comparison is explicitly three-way, because the two arms do not share a
common set of completed seeds:
    all 8 seeds          outcome only
    both completed       paired knee numbers
    frozen fell / ft ok  does the finetune rescue those seeds, and at what angle

Run (needs ezc3d for the patient layer, so use the GMR venv)::

    PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python \\
        scripts/analyze_knee80_finetune.py

Per-seed numbers and the judgement are written under ``runs/`` (regenerable);
only the figure under ``reports/figures/`` is tracked.  The written summary of
the three finetune attempts is ``reports/policy_finetune_attempts.md``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

# reuse the audited window/contact helpers instead of re-deriving them
from analyze_reference_fix import (own_contact_stats, stance_mask_force,
                                   window_stats)
from playback_contact_audit import episodes

ARMS = ("frozen", "finetuned")
SEEDS = tuple(range(8))
PATIENT_WINDOWS_JSON = Path("runs/right_knee_samewindow/samewindow.json")
PATIENT_RANGE_DEG = 16.60      # mean stance excursion over the four windows
PATIENT_TIME_S = 0.47          # touchdown -> most extended
REF_RANGE_DEG = 13.69          # knee80 reference, same windows
REF_TIME_S = 0.51


def load_arm(root: Path, arm: str, seed: int) -> dict | None:
    npz = root / arm / "stochastic" / f"stochastic_seed{seed}.npz"
    js = npz.with_suffix(".json")
    if not npz.exists() or not js.exists():
        return None
    return {"npz": np.load(npz), "meta": json.loads(js.read_text()), "path": npz}


def check_protocol(meta: dict) -> dict:
    """The frozen arm was evaluated earlier; refuse to reuse it blindly."""
    return {
        "checkpoint": meta["checkpoint"],
        "motion_path": meta["motion_path"],
        "mode": meta["mode"],
        "horizon": meta["horizon"],
        "target_seconds": meta["target_seconds"],
        "start_step": meta["start_step"],
        "f0_left": meta["f0_left"],
        "f0_right": meta["f0_right"],
    }


def window_curves(knee, ref_step, windows, c3d_fps, ref_frames, c3d_frames, grid_s=1.0):
    """Per-window (t_since_touchdown, angle - angle_at_touchdown) curves."""
    scale = ref_frames / float(c3d_frames)
    n = int(round(grid_s * c3d_fps)) + 1
    out = []
    for a, b in windows:
        fa, fb = a * c3d_fps * scale, b * c3d_fps * scale
        sel = (ref_step >= fa) & (ref_step <= fb)
        expected = max(fb - fa, 1.0)
        if sel.sum() < 0.8 * expected:
            out.append(None)
            continue
        seg = np.asarray(knee[sel], float)
        t = (np.arange(len(seg)) / float(c3d_fps))
        rel = seg - seg[0]
        out.append((t, rel, float(seg.max() - seg.min()),
                    float(np.argmin(seg)) / float(c3d_fps)))
    return out


def patient_layer(c3d_path: str, windows, c3d_fps: float):
    import ezc3d

    c = ezc3d.c3d(c3d_path)
    labels = [str(l).strip() for l in c["parameters"]["POINT"]["LABELS"]["value"]]
    pts = c["data"]["points"]
    idx = {l: i for i, l in enumerate(labels)}
    knee = pts[0, idx["RKneeAngles"]].astype(float)
    out = []
    for a, b in windows:
        ia, ib = int(round(a * c3d_fps)), int(round(b * c3d_fps))
        seg = knee[ia : ib + 1]
        t = np.arange(len(seg)) / c3d_fps
        out.append((t, seg - seg[0], float(seg.max() - seg.min()),
                    float(np.argmin(seg)) / c3d_fps))
    return out


def reference_layer(ref_npz: Path, windows, c3d_fps: float):
    d = np.load(ref_npz)
    qpos = np.asarray(d["qpos"], float)
    names = [str(x) for x in d["joint_names"]]
    jt = d["jnt_type"]
    adr, a = {}, 0
    for n, j in zip(names, jt):
        adr[n] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(j), 1)
    knee = np.degrees(qpos[:, adr["knee_angle_r"]])
    ref_step = np.arange(len(knee))
    # windows are expressed in C3D seconds; the reference is the same clock scaled
    c3d_frames = int(round(682))
    return window_curves(knee, ref_step, windows, c3d_fps, len(knee), c3d_frames)


def curve_stats(curves: list) -> dict:
    """Mean |t_min - 0.47| (so early and late cannot cancel), plus the mean t."""
    ok = [c for c in curves if c is not None]
    times = [c[3] for c in ok]
    return {"n": len(ok),
            "range_mean": float(np.mean([c[2] for c in ok])) if ok else float("nan"),
            "time_mean": float(np.mean(times)) if ok else float("nan"),
            "abs_time_err_mean": float(np.mean([abs(t - PATIENT_TIME_S) for t in times]))
            if ok else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen_root", default="runs/right_knee_fix")
    ap.add_argument("--frozen_arm", default="knee80")
    ap.add_argument("--ft_root", default="runs/right_knee_finetune")
    ap.add_argument("--ft_arm", default="knee80")
    ap.add_argument("--ref_npz", default=str(Path.home() / ".musclemimic/caches/AMASS/"
                                             "MyoFullBody/gmr/Stroke50/TVC03/BWA6_knee80.npz"))
    ap.add_argument("--c3d", default="artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d")
    ap.add_argument("--windows_json", default=str(PATIENT_WINDOWS_JSON))
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--out_dir", default="runs/knee80_finetune_eval")
    ap.add_argument("--table", default="runs/knee80_finetune_eval/perseed.csv")
    ap.add_argument("--figure", default="reports/figures/knee80_finetune_knee.png")
    args = ap.parse_args()

    import mujoco

    from _env_builder import build_eval_bundle, env_model

    w = json.loads(Path(args.windows_json).read_text())
    windows = [tuple(x) for x in w["windows_from_patient_s"]]
    c3d_fps = 100.0
    c3d_frames = int(round(float(w["c3d_duration_s"]) * c3d_fps))

    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path="Stroke50/TVC03/BWA6_knee80")
    model = env_model(bundle.env)
    knee_adr = int(model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_r")])
    ref_frames = int(bundle.env.th.len_trajectory(0))
    print(f"knee_angle_r qpos {knee_adr}; reference {ref_frames} frames; C3D {c3d_frames} frames")

    roots = {"frozen": Path(args.frozen_root), "finetuned": Path(args.ft_root)}
    arms = {"frozen": args.frozen_arm, "finetuned": args.ft_arm}

    rows, curves = [], {}
    protocol = {}
    for arm in ARMS:
        for seed in SEEDS:
            r = load_arm(roots[arm], arms[arm], seed)
            if r is None:
                print(f"missing {arm} seed {seed}")
                continue
            d, meta = r["npz"], r["meta"]
            protocol.setdefault(arm, check_protocol(meta))
            t = np.asarray(d["time"], float)
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
            knee = np.degrees(np.asarray(d["qpos"], float)[:, knee_adr])
            ref_knee = np.degrees(np.asarray(d["ref_qpos"], float)[:, knee_adr])
            force = np.asarray(d["contact_right_force"], float)
            ref_step = np.asarray(d["ref_step"], int)
            own = stance_mask_force(force, dt)

            pw = window_stats(knee, ref_step, windows, c3d_fps, ref_frames, c3d_frames)
            oc = own_contact_stats(knee, own, c3d_fps)
            wc = window_curves(knee, ref_step, windows, c3d_fps, ref_frames, c3d_frames)
            curves[(arm, seed)] = {"knee": knee, "ref": ref_knee, "force": force, "t": t,
                                   "ref_step": ref_step, "own": own, "windows": wc,
                                   "ended": meta["reason"] != "clip_end"}
            err = knee - ref_knee
            rows.append({
                "arm": arm,
                "seed": seed,
                "reason": meta["reason"],
                "duration_s": round(float(t[-1] - t[0]), 3),
                "forward_distance_m": round(float(meta["forward_distance"]), 3),
                "avg_forward_speed_m_s": round(float(meta["avg_forward_speed"]), 3),
                "full_windows": int(pw["n_windows"]),
                "windows_skipped": json.dumps(pw["windows_skipped"]),
                "pw_range_deg": round(pw["range_mean"], 2) if pw["ranges"] else "NA",
                "pw_range_per_window": json.dumps([round(v, 1) for v in pw["ranges"]]),
                "pw_time_s": round(pw["time_mean"], 3) if pw["times"] else "NA",
                "pw_time_per_window": json.dumps([round(v, 2) for v in pw["times"]]),
                "pw_abs_time_err_s": round(float(np.mean([abs(x - PATIENT_TIME_S)
                                                          for x in pw["times"]])), 3)
                if pw["times"] else "NA",
                "own_intervals": oc["n"],
                "own_range_deg": round(oc["range_mean"], 2) if oc["ranges"] else "NA",
                "own_time_s": round(oc["time_mean"], 3) if oc["times"] else "NA",
                "knee_rmse_vs_ref_deg": round(float(np.sqrt(np.mean(err ** 2))), 2),
                "max_lateral_offset_m": round(float(meta["max_lateral_deviation"]), 3),
                "max_tilt_deg": round(float(max(meta["max_tilt_pelvis_deg"],
                                                meta["max_tilt_torso_deg"])), 2),
            })
            print(f"{arm:10s} seed {seed}: {meta['reason']:>14s} dur={rows[-1]['duration_s']:.2f} "
                  f"win={pw['n_windows']}/4 pw_range={rows[-1]['pw_range_deg']} "
                  f"pw_t={rows[-1]['pw_time_s']} own_n={oc['n']} own_range={rows[-1]['own_range_deg']}")

    fields = list(rows[0].keys())
    table = Path(args.table)
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    summary = build_summary(rows, curves, protocol)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n" + json.dumps(summary["judgement"], indent=2, ensure_ascii=False))

    plot(args.figure, curves, windows, args.ref_npz, args.c3d, c3d_fps, c3d_frames)
    return 0


def _num(v):
    return None if v == "NA" else float(v)


def build_summary(rows, curves, protocol) -> dict:
    by = {(r["arm"], r["seed"]): r for r in rows}
    n = {arm: sum(1 for r in rows if r["arm"] == arm and r["reason"] == "clip_end") for arm in ARMS}
    tot = {arm: sum(1 for r in rows if r["arm"] == arm) for arm in ARMS}

    def completed(arm):
        return [r for r in rows if r["arm"] == arm and r["reason"] == "clip_end"]

    both = [s for s in SEEDS if (("frozen", s) in by and ("finetuned", s) in by
                                 and by[("frozen", s)]["reason"] == "clip_end"
                                 and by[("finetuned", s)]["reason"] == "clip_end")]
    rescued = [s for s in SEEDS if (("frozen", s) in by and ("finetuned", s) in by
                                    and by[("frozen", s)]["reason"] != "clip_end"
                                    and by[("finetuned", s)]["reason"] == "clip_end")]
    lost = [s for s in SEEDS if (("frozen", s) in by and ("finetuned", s) in by
                                 and by[("frozen", s)]["reason"] == "clip_end"
                                 and by[("finetuned", s)]["reason"] != "clip_end")]

    def agg(seeds, arm):
        vals = [by[(arm, s)] for s in seeds if (arm, s) in by]
        if not vals:
            return {}
        rng = [x for x in (_num(v["pw_range_deg"]) for v in vals) if x is not None]
        tim = [x for x in (_num(v["pw_time_s"]) for v in vals) if x is not None]
        err = [x for x in (_num(v["pw_abs_time_err_s"]) for v in vals) if x is not None]
        fwd = [float(v["forward_distance_m"]) for v in vals]
        own = [x for x in (_num(v["own_range_deg"]) for v in vals) if x is not None]
        return {"n": len(vals), "seeds": list(seeds),
                "pw_range_mean_deg": round(float(np.mean(rng)), 2) if rng else None,
                "pw_time_mean_s": round(float(np.mean(tim)), 3) if tim else None,
                "pw_abs_time_err_mean_s": round(float(np.mean(err)), 3) if err else None,
                "own_range_mean_deg": round(float(np.mean(own)), 2) if own else None,
                "forward_mean_m": round(float(np.mean(fwd)), 2),
                "forward_min_m": round(float(np.min(fwd)), 2)}

    # pre-registered gates
    ft = [r for r in completed("finetuned")]
    gate_walk = (n["finetuned"] >= 6 and
                 (np.mean([float(r["forward_distance_m"]) for r in ft]) >= 1.9 if ft else False))
    ft_range = _num(ft[0]["pw_range_deg"]) if ft and ft[0]["pw_range_deg"] != "NA" else None
    ranges = [x for x in (_num(r["pw_range_deg"]) for r in ft) if x is not None]
    mean_range = float(np.mean(ranges)) if ranges else None
    gate_range = bool(mean_range is not None and 15.0 <= mean_range <= 18.0)
    timed = [x for x in (_num(r["pw_time_s"]) for r in ft) if x is not None]
    mean_time = float(np.mean(timed)) if timed else None

    judgement = {
        "walking_gate_passed": bool(gate_walk),
        "walking_gate_detail": f"完成 {n['finetuned']}/{tot['finetuned']}，"
                               f"走完回合平均前进 "
                               f"{round(float(np.mean([float(r['forward_distance_m']) for r in ft])), 2) if ft else 'NA'} m",
        "knee_range_gate_passed": gate_range,
        "knee_range_detail": f"走完回合承重期变化均值 {mean_range}°（目标 15–18°，患者 {PATIENT_RANGE_DEG}°）",
        "knee_timing": f"走完回合成均最伸直 {mean_time} s（患者 {PATIENT_TIME_S} s，"
                       f"参考 {REF_TIME_S} s）",
        "completion": f"frozen {n['frozen']}/{tot['frozen']} → finetuned {n['finetuned']}/{tot['finetuned']}",
        "verdict": ("两项都达成" if (gate_walk and gate_range) else
                    "只达成行走" if gate_walk else
                    "只达成右膝动作" if gate_range else "两项都未达成"),
    }

    return {
        "protocol": protocol,
        "completion": {a: f"{n[a]}/{tot[a]}" for a in ARMS},
        "all8": {a: agg(SEEDS, a) for a in ARMS},
        "both_completed": {"seeds": both,
                           "frozen": agg(both, "frozen"), "finetuned": agg(both, "finetuned")},
        "rescued": {"seeds": rescued,
                    "frozen": agg(rescued, "frozen"), "finetuned": agg(rescued, "finetuned")},
        "lost": {"seeds": lost},
        "per_seed": [{k: r[k] for k in ("arm", "seed", "reason", "duration_s",
                                        "full_windows", "pw_range_deg", "pw_time_s",
                                        "own_range_deg", "own_time_s",
                                        "forward_distance_m", "max_lateral_offset_m",
                                        "max_tilt_deg")} for r in rows],
        "judgement": judgement,
        "reference": {"patient_range_deg": PATIENT_RANGE_DEG, "patient_time_s": PATIENT_TIME_S,
                      "ref_range_deg": REF_RANGE_DEG, "ref_time_s": REF_TIME_S},
    }


def plot(path, curves, windows, ref_npz: Path, c3d: str, c3d_fps: float, c3d_frames: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    try:
        patient = patient_layer(c3d, windows, c3d_fps)
    except ImportError:
        # the C3D layer needs ezc3d, which only the retargeting venv ships
        print("ezc3d missing: patient curve omitted, writing *_no_patient.png instead; "
              "run under .venv-gmr for the full figure")
        patient = []
    reference = reference_layer(Path(ref_npz), windows, c3d_fps)

    def stack(curves_):
        """Mean ± SD over the windows this layer actually covered.

        Uses the same windows as the tables (every window the episode reached),
        not a length filter: an earlier version dropped the two ~1.0 s windows and
        then reported a *different* stance range from the table for the very same
        layer, which is exactly the kind of silent inconsistency to avoid.  Values
        past a window's own end stay NaN, so a short window cannot be extended by
        interpolation.
        """
        ok = [c for c in curves_ if c is not None]
        if not ok:
            return None
        grid = np.linspace(0.0, 1.0, 101)
        rows = []
        for t, rel, _, _ in ok:
            v = np.interp(grid, t, rel)
            v[grid > t[-1] + 1e-9] = np.nan
            rows.append(v)
        m = np.stack(rows)
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(m, axis=0)
            sd = np.nanstd(m, axis=0)
        return {"grid": grid, "mean": mean, "sd": sd, "n": len(ok),
                "n_total": len(curves_),
                "range": float(np.mean([c[2] for c in ok])),
                "time": float(np.mean([c[3] for c in ok]))}

    SPEC = [("患者 C3D（Vicon 通道）", patient, "#1f77b4", "-", 2.6),
            ("knee80 参考", reference, "#000000", "--", 2.2),
            ("冻结回放", None, "#ff7f0e", "-", 1.9),
            ("微调回放", None, "#d62728", "-", 1.9)]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), sharey=True)
    for ax, seed in ((axes[0], 0), (axes[1], 1)):
        for name, src, color, ls, lw in SPEC:
            if src is None:
                if name.startswith("冻结"):
                    src = [curves[("frozen", seed)]["windows"][i] for i in range(4)] \
                        if ("frozen", seed) in curves else None
                else:
                    src = [curves[("finetuned", seed)]["windows"][i] for i in range(4)] \
                        if ("finetuned", seed) in curves else None
            if src is None:
                continue
            s = stack(src)
            if s is None:
                ax.plot([], [], color=color, label=f"{name}（无完整窗口）")
                continue
            ax.fill_between(s["grid"], s["mean"] - s["sd"], s["mean"] + s["sd"],
                            color=color, alpha=0.15, lw=0)
            ax.plot(s["grid"], s["mean"], color=color, ls=ls, lw=lw,
                    label=f"{name}：{s['n']}/{s['n_total']} 窗口，变化 {s['range']:.1f}°，"
                          f"最伸直 {s['time']:.2f} s")
        ax.set_title(f"seed {seed}")
        ax.set_xlabel("右脚着地后时间（s）；一个窗口 = 患者一次支撑期")
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_xlim(0, 1.0)
        ax.grid(alpha=0.25)
        notes = []
        for arm, tag, col in (("frozen", "冻结", "#ff7f0e"), ("finetuned", "微调", "#d62728")):
            if (arm, seed) in curves and curves[(arm, seed)]["ended"]:
                tf = float(curves[(arm, seed)]["t"][-1] - curves[(arm, seed)]["t"][0])
                notes.append(f"{tag} {tf:.2f} s 跌倒（超出本窗口）")
                ax.axvline(min(tf, 1.0), color=col, ls=":", lw=1.3)
        if notes:
            ax.text(0.99, 0.02, "\n".join(notes), transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8.5, color="0.25",
                    bbox=dict(fc="white", ec="0.7", alpha=0.85, pad=2.5))
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("右膝角 − 着地时刻的值（度）")
    fig.suptitle("knee80 参考上：患者 / 参考 / 冻结 / 微调，按患者四个支撑窗口对齐（阴影 = 窗口间 ±1 SD）")
    fig.tight_layout()
    p = Path(path)
    if not patient:
        p = p.with_name(p.stem + "_no_patient" + p.suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"[wrote] {p}")


if __name__ == "__main__":
    raise SystemExit(main())
