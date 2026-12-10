#!/usr/bin/env python3
"""Paired frozen-policy replay: same checkpoint, same seeds, two references.

Only the reference file differs.  Both arms use the official
``checkpoint_12500``, start frame 0, stochastic sampling, seeds 0-7, full muscle
strength, no crutch, identical termination settings.

Two stance definitions are reported, because they answer different questions:

    patient windows   the four stance intervals of the C3D trial, applied to every
                      layer (same clock as the reference comparison, so the numbers
                      are directly comparable with reports/right_knee_layers.md)
    own contact       each replay's own recorded right-foot force (>20 N, gaps
                      <0.15 s merged, runs <0.10 s dropped), which is what the
                      policy actually did

For seed pairs where one arm ends early, the knee error is also compared on the
common valid window only, so a fall cannot make its RMSE look better through
truncation.

Run::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/analyze_reference_fix.py --root runs/right_knee_fix
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from playback_contact_audit import FORCE_N, MERGE_GAP_S, MIN_STANCE_S, episodes

ARMS = ("base", "placebo", "knee30", "knee80")
SEEDS = tuple(range(8))
MARKERS = {}


def stance_mask_force(force: np.ndarray, dt: float) -> np.ndarray:
    mask = np.zeros(len(force), bool)
    for a, b in episodes(force > FORCE_N, dt, MERGE_GAP_S, MIN_STANCE_S):
        mask[a : b + 1] = True
    return mask


def window_stats(knee: np.ndarray, ref_step: np.ndarray, windows, c3d_fps: float,
                 ref_frames: int, c3d_frames: int) -> dict:
    """Stance range and time-to-most-extended over the patient's stance windows.

    Selection is done on ``ref_step`` (the reference frame each control step was
    paired with), mapped from C3D seconds through the known frame ratio, so no
    time stretching is involved and a truncated episode simply yields fewer
    usable windows instead of a silently interpolated answer.
    """
    scale = ref_frames / float(c3d_frames)
    ranges, times, used, skipped = [], [], [], []
    for a, b in windows:
        fa, fb = a * c3d_fps * scale, b * c3d_fps * scale
        sel = (ref_step >= fa) & (ref_step <= fb)
        expected = max(fb - fa, 1.0)
        # A window that the episode never reached (early fall) or only clipped at
        # its edge cannot answer "when did the knee extend"; report it as skipped
        # rather than timing the trough of a 0.1 s fragment.
        if sel.sum() < 0.8 * expected:
            skipped.append([round(a, 2), round(b, 2), int(sel.sum())])
            continue
        seg = knee[sel]
        ranges.append(float(seg.max() - seg.min()))
        times.append(float(np.argmin(seg)) / c3d_fps)
        used.append([round(a, 2), round(b, 2)])
    return {"ranges": ranges, "times": times, "windows_used": used, "windows_skipped": skipped,
            "n_windows": len(ranges),
            "range_mean": float(np.mean(ranges)) if ranges else float("nan"),
            "range_sd": float(np.std(ranges)) if ranges else float("nan"),
            "time_mean": float(np.mean(times)) if times else float("nan"),
            "time_sd": float(np.std(times)) if times else float("nan")}


def own_contact_stats(knee: np.ndarray, mask: np.ndarray, fps: float) -> dict:
    """Same two numbers, but over the replay's own contact intervals."""
    c = np.asarray(mask, bool)
    hs = np.flatnonzero(~c[:-1] & c[1:]) + 1
    to = np.flatnonzero(c[:-1] & ~c[1:]) + 1
    ranges, times = [], []
    for a, b in zip(hs[:-1], hs[1:]):
        toes = to[(to > a) & (to < b)]
        if not len(toes) or (b - a) < 30:
            continue
        seg = knee[a : int(toes[0]) + 1]
        ranges.append(float(seg.max() - seg.min()))
        times.append(float(np.argmin(seg)) / fps)
    return {"ranges": ranges, "times": times, "n": len(ranges),
            "range_mean": float(np.mean(ranges)) if ranges else float("nan"),
            "range_sd": float(np.std(ranges)) if ranges else float("nan"),
            "time_mean": float(np.mean(times)) if times else float("nan")}


def load(root: Path, arm: str, seed: int) -> dict | None:
    npz = root / arm / "stochastic" / f"stochastic_seed{seed}.npz"
    js = npz.with_suffix(".json")
    if not npz.exists() or not js.exists():
        return None
    d = np.load(npz)
    meta = json.loads(js.read_text())
    return {"npz": d, "meta": meta, "path": npz}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/right_knee_fix")
    ap.add_argument("--windows_json", default="runs/right_knee_samewindow/samewindow.json")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--key", default="Stroke50/TVC03/BWA6")
    ap.add_argument("--out_dir", default="runs/right_knee_fix")
    ap.add_argument("--table", default="reports/reference_fix_perseed.csv")
    ap.add_argument("--summary", default="reports/reference_fix_summary.csv")
    ap.add_argument("--figure_dir", default="reports/figures")
    args = ap.parse_args()

    import mujoco

    from _env_builder import build_eval_bundle, env_model

    w = json.loads(Path(args.windows_json).read_text())
    windows = [tuple(x) for x in w["windows_from_patient_s"]]
    c3d_fps = 100.0
    c3d_frames = int(round(float(w["c3d_duration_s"]) * c3d_fps))

    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.key)
    model = env_model(bundle.env)
    knee_adr = int(model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_r")])
    ref_frames = int(bundle.env.th.len_trajectory(0))
    print(f"knee_angle_r qpos addr {knee_adr}  reference frames {ref_frames}  "
          f"C3D frames {c3d_frames}")

    root = Path(args.root)
    rows, curves = [], {}
    for arm in ARMS:
        for seed in SEEDS:
            r = load(root, arm, seed)
            if r is None:
                print(f"missing {arm} seed {seed}")
                continue
            d, meta = r["npz"], r["meta"]
            t = np.asarray(d["time"], float)
            dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
            knee = np.degrees(np.asarray(d["qpos"], float)[:, knee_adr])
            ref_knee = np.degrees(np.asarray(d["ref_qpos"], float)[:, knee_adr])
            force = np.asarray(d["contact_right_force"], float)
            own = stance_mask_force(force, dt)

            ref_step = np.asarray(d["ref_step"], int)
            pw = window_stats(knee, ref_step, windows, c3d_fps, ref_frames, c3d_frames)
            oc = own_contact_stats(knee, own, c3d_fps)
            curves[(arm, seed)] = {"knee": knee, "ref": ref_knee, "force": force,
                                   "own": own, "t": t, "ref_step": ref_step,
                                   "ref_frames": ref_frames}
            err = knee - ref_knee
            rows.append({
                "arm": arm,
                "seed": seed,
                "motion": meta["motion_path"],
                "checkpoint": meta["checkpoint"],
                "steps": int(len(t)),
                "duration_s": round(float(t[-1] - t[0]), 3),
                "reason": meta["reason"],
                "completed_clip": bool(meta["clip_ended"]),
                "ref_end_step": meta["ref_end_step"],
                # patient-window numbers
                "pw_windows_used": pw["n_windows"],
                "pw_range_deg": round(pw["range_mean"], 2) if pw["ranges"] else float("nan"),
                "pw_range_sd": round(pw["range_sd"], 2) if pw["ranges"] else float("nan"),
                "pw_range_per_window": [round(v, 1) for v in pw["ranges"]],
                "pw_time_s": round(pw["time_mean"], 3) if pw["times"] else float("nan"),
                "pw_time_per_window": [round(v, 2) for v in pw["times"]],
                # own-contact numbers
                "own_intervals": oc["n"],
                "own_range_deg": round(oc["range_mean"], 2),
                "own_time_s": round(oc["time_mean"], 3),
                # error and walking
                "knee_rmse_deg": round(float(np.sqrt(np.mean(err ** 2))), 2),
                "knee_rom_deg": round(float(knee.max() - knee.min()), 2),
                "knee_min_stance_own_deg": round(float(knee[own].min()), 2) if own.any() else float("nan"),
                "right_stance_fraction": round(float(own.mean()), 3),
                "right_stance_onsets": int(np.sum(~own[:-1] & own[1:])),
                "forward_distance_m": round(float(meta["forward_distance"]), 3),
                "avg_forward_speed_m_s": round(float(meta["avg_forward_speed"]), 3),
                "max_lateral_offset_m": round(float(meta["max_lateral_deviation"]), 3),
                "max_tilt_deg": round(float(max(meta["max_tilt_pelvis_deg"],
                                                meta["max_tilt_torso_deg"])), 2),
                "right_foot_slip_m": round(float(meta["foot_slip_distance"]["right"]), 3),
            })
            print(f"{arm:7s} seed {seed}: pw_range={pw['range_mean']:5.2f}"
                  f" (n={pw['n_windows']})  pw_t={pw['time_mean']:.2f}  "
                  f"own_range={oc['range_mean']:5.2f} (n={oc['n']})  "
                  f"own_t={oc['time_mean']:.2f}  dur={rows[-1]['duration_s']:.2f}s  "
                  f"{rows[-1]['reason']}")

    fields = list(rows[0].keys())
    tpath = Path(args.table)
    tpath.parent.mkdir(parents=True, exist_ok=True)
    with tpath.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)

    summary = build_summary(rows, curves)
    (Path(args.out_dir) / "fix_summary.json").write_text(json.dumps(summary, indent=2))
    cols = ["arm"] + list(summary["arms"]["base"].keys())
    with Path(args.summary).open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for arm, vals in summary["arms"].items():
            wr.writerow({"arm": arm, **vals})

    print("\n" + json.dumps(summary["headline"], indent=2))
    plot(curves, windows, Path(args.figure_dir), knee_adr)
    return 0


def build_summary(rows: list[dict], curves: dict) -> dict:
    def mean(v):
        v = [x for x in v if x == x]
        return float(np.mean(v)) if v else float("nan")

    arms = {}
    for arm in ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        arms[arm] = {
            "n_seeds": len(sub),
            "completion_rate": mean([1.0 if r["completed_clip"] else 0.0 for r in sub]),
            "pw_range_deg": mean([r["pw_range_deg"] for r in sub]),
            "pw_time_s": mean([r["pw_time_s"] for r in sub]),
            "own_range_deg": mean([r["own_range_deg"] for r in sub]),
            "own_time_s": mean([r["own_time_s"] for r in sub]),
            "knee_rmse_deg": mean([r["knee_rmse_deg"] for r in sub]),
            "knee_rom_deg": mean([r["knee_rom_deg"] for r in sub]),
            "forward_distance_m": mean([r["forward_distance_m"] for r in sub]),
            "avg_forward_speed_m_s": mean([r["avg_forward_speed_m_s"] for r in sub]),
            "duration_s": mean([r["duration_s"] for r in sub]),
            "max_lateral_offset_m": mean([r["max_lateral_offset_m"] for r in sub]),
            "max_tilt_deg": mean([r["max_tilt_deg"] for r in sub]),
            "right_stance_fraction": mean([r["right_stance_fraction"] for r in sub]),
        }

    paired = []
    for seed in SEEDS:
        a = next((r for r in rows if r["arm"] == "base" and r["seed"] == seed), None)
        b = next((r for r in rows if r["arm"] == "knee80" and r["seed"] == seed), None)
        if not a or not b:
            continue
        ca, cb = curves[("base", seed)], curves[("knee80", seed)]
        n = min(len(ca["knee"]), len(cb["knee"]))
        err_a = ca["knee"][:n] - ca["ref"][:n]
        err_b = cb["knee"][:n] - cb["ref"][:n]
        paired.append({
            "seed": seed,
            "base_pw_range": a["pw_range_deg"], "knee80_pw_range": b["pw_range_deg"],
            "d_pw_range": round(b["pw_range_deg"] - a["pw_range_deg"], 2),
            "base_pw_time": a["pw_time_s"], "knee80_pw_time": b["pw_time_s"],
            "d_pw_time": round(b["pw_time_s"] - a["pw_time_s"], 3),
            "base_duration": a["duration_s"], "knee80_duration": b["duration_s"],
            "base_reason": a["reason"], "knee80_reason": b["reason"],
            "base_rmse": a["knee_rmse_deg"], "knee80_rmse": b["knee_rmse_deg"],
            "common_steps": int(n),
            "base_rmse_common": round(float(np.sqrt(np.mean(err_a ** 2))), 2),
            "knee80_rmse_common": round(float(np.sqrt(np.mean(err_b ** 2))), 2),
        })

    early = [p for p in paired if p["base_reason"] != "clip_end" or p["knee80_reason"] != "clip_end"]
    clean = [p for p in paired if p["seed"] not in {e["seed"] for e in early}]
    clean_range_base = float(np.mean([p["base_pw_range"] for p in clean])) if clean else float("nan")
    clean_range_knee = float(np.mean([p["knee80_pw_range"] for p in clean])) if clean else float("nan")
    clean_time_base = float(np.mean([p["base_pw_time"] for p in clean])) if clean else float("nan")
    clean_time_knee = float(np.mean([p["knee80_pw_time"] for p in clean])) if clean else float("nan")
    headline = {
        "completed_pairs": [p["seed"] for p in clean],
        "completed_pair_base_range_deg": round(clean_range_base, 2),
        "completed_pair_knee80_range_deg": round(clean_range_knee, 2),
        "completed_pair_base_time_s": round(clean_time_base, 3),
        "completed_pair_knee80_time_s": round(clean_time_knee, 3),
        "completed_pair_base_dist_to_patient": round(abs(clean_range_base - 16.60), 2),
        "completed_pair_knee80_dist_to_patient": round(abs(clean_range_knee - 16.60), 2),
        "patient_pw_range_deg": 16.60,
        "patient_pw_time_s": 0.47,
        # means over ALL seeds, including the six that fall: kept for completeness,
        # not for interpretation -- a fall's truncated stance window is not a gait.
        "all_seed_base_pw_range_deg": arms["base"]["pw_range_deg"],
        "all_seed_knee80_pw_range_deg": arms["knee80"]["pw_range_deg"],
        "all_seed_base_pw_time_s": arms["base"]["pw_time_s"],
        "all_seed_knee80_pw_time_s": arms["knee80"]["pw_time_s"],
        "base_completion": arms["base"]["completion_rate"],
        "knee80_completion": arms["knee80"]["completion_rate"],
        "base_forward_m": arms["base"]["forward_distance_m"],
        "knee80_forward_m": arms["knee80"]["forward_distance_m"],
        "n_early_terminations": len(early),
        "early_seeds": [p["seed"] for p in early],
    }
    return {"arms": arms, "paired": paired, "paired_completed": clean, "headline": headline}


def plot(curves: dict, windows, fig_dir: Path, knee_adr: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {"base": "#1f77b4", "placebo": "#9467bd",
              "knee30": "#2ca02c", "knee80": "#d62728"}

    # ---- seed 0: reference vs both replays, patient windows shaded ----
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                           gridspec_kw={"height_ratios": [2.1, 1.0]})
    for arm in ARMS:
        c = curves[(arm, 0)]
        tt = c["t"] - c["t"][0]
        name = {"base": "旧参考 BWA6", "placebo": "安慰剂（只换上肢）",
                "knee30": "新参考 knee30", "knee80": "新参考 knee80"}[arm]
        # Each arm has its OWN reference now, so the target has to be drawn per arm;
        # a single black curve would suggest a shared target that does not exist.
        ax[0].plot(tt, c["ref"], color=colors[arm], lw=1.0, ls="--", alpha=0.85,
                   label=f"{name} 的参考")
        ax[0].plot(tt, c["knee"], color=colors[arm], lw=1.7, label=f"{name} 的回放")
    for a, b in windows:
        ax[0].axvspan(a, b, color="0.9", zorder=0)
    ax[0].set_ylabel("右膝角（度）")
    ax[0].set_title("同一冻结策略、同一检查点、seed 0：只换参考文件（虚线=各自参考，实线=回放）")
    ax[0].legend(fontsize=9)
    ax[0].grid(alpha=0.25)
    for arm in ARMS:
        c = curves[(arm, 0)]
        ax[1].plot(c["t"] - c["t"][0], c["force"], color=colors[arm], lw=1.2,
                   label=f"{arm} 右足竖直力")
    ax[1].axhline(FORCE_N, color="k", ls=":", lw=1.0)
    ax[1].set_ylabel("右足力（N）")
    ax[1].set_xlabel("时间（s）")
    ax[1].legend(fontsize=9)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    p1 = fig_dir / "reference_fix_seed0.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    # ---- per-seed stance range / timing / episode length ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    seeds = sorted({s for (a, s) in curves})
    fell = {}
    for arm in ARMS:
        for s in seeds:
            if (arm, s) not in curves:
                continue
            meta = json.loads((Path("runs/right_knee_fix") / arm / "stochastic"
                               / f"stochastic_seed{s}.json").read_text())
            fell[(arm, s)] = meta["reason"] != "clip_end"
    for arm in ARMS:
        xs = [s for s in seeds if (arm, s) in curves]
        rr, tt, dd = [], [], []
        for s in xs:
            c = curves[(arm, s)]
            r, t = _pw(c["knee"], c["ref_step"], c["ref_frames"])
            rr.append(r)
            tt.append(t)
            dd.append(float(c["t"][-1] - c["t"][0]))
        for ax, vals in ((axes[0], rr), (axes[1], tt), (axes[2], dd)):
            done = [v for v, s in zip(vals, xs) if not fell[(arm, s)]]
            bad = [v for v, s in zip(vals, xs) if fell[(arm, s)]]
            xs_done = [s for s in xs if not fell[(arm, s)]]
            xs_bad = [s for s in xs if fell[(arm, s)]]
            ax.plot(xs_done, done, "o-", color=colors[arm], label=arm)
            ax.plot(xs_bad, bad, "x", color=colors[arm], ms=9,
                    label=f"{arm}（跌倒回合）" if bad else None)
    axes[0].axhline(16.60, color="k", ls="--", lw=1.2, label="患者 16.6°")
    axes[0].set_ylabel("右膝承重期变化（度）")
    axes[0].set_title("承重期膝变化")
    axes[1].axhline(0.47, color="k", ls="--", lw=1.2, label="患者 0.47 s")
    axes[1].set_ylabel("最伸直时刻（s，着地后）")
    axes[1].set_title("最伸直时刻")
    axes[2].set_ylabel("回合长度（s）")
    axes[2].set_title("走完时长")
    for a in axes:
        a.set_xlabel("seed")
        a.legend(fontsize=8)
        a.grid(alpha=0.25)
    fig.suptitle("逐种子：实心=走完片段，×=中途跌倒（× 的承重期数值只覆盖第一个窗口，不可比）")
    fig.tight_layout()
    p2 = fig_dir / "reference_fix_perseed.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    print(f"[wrote] {p1} and {p2}")


WINDOWS_JSON = Path("runs/right_knee_samewindow/samewindow.json")


def patient_windows() -> tuple[list[tuple[float, float]], float]:
    w = json.loads(WINDOWS_JSON.read_text())
    return [tuple(x) for x in w["windows_from_patient_s"]], float(w["c3d_duration_s"])


def _pw(knee: np.ndarray, ref_step: np.ndarray, ref_frames: int) -> tuple[float, float]:
    win, dur = patient_windows()
    st = window_stats(knee, ref_step, win, 100.0, ref_frames, int(round(dur * 100.0)))
    return st["range_mean"], st["time_mean"]


if __name__ == "__main__":
    raise SystemExit(main())
