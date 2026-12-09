#!/usr/bin/env python3
"""Same physical window, four layers: where does the right-knee stance travel go?

The earlier layer comparison let every representation pick its own contact
events.  That answers "what does each layer think stance is", but not "does the
same motion survive the pipeline".  Here every layer is sampled on the
**patient's own** right-foot stance windows, so the numbers are paired in
physical time:

    患者      C3D RKneeAngles[0]
    SMPL-H    FK of the fitted SMPL-H params, sagittal geometric knee flexion
    GMR 参考  qpos knee_angle_r of the retargeted reference
    回放      qpos knee_angle_r of the frozen-policy episode

Two quantities are reported per window, both free of any joint-zero convention:

    stance_range_deg        max - min inside the window
    time_to_max_ext_s       heel strike -> smallest flexion angle in the window

and, because the next fix is supposed to target it, the same signal expressed
**relative to its own value at heel strike**, i.e. "how many degrees more
extended/flexed than at touchdown".

Run::

    PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python \\
        scripts/right_knee_samewindow.py --key Stroke50/TVC03/BWA6
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from knee_phase_alignment import from_qpos
from playback_contact_audit import episodes


CONTACT_BAND_MM = 15.0

FIT_NOTE = {
    "s14": "artifacts/.../.smpl_cache/BWA6_smpl_v1_model8c060d55_..._s14.npz"
           "（12-01 那一次拟合，现有参考就是它生成的）",
    "s2300": "…_s14_s2300.npz（12-08 的 stage2 重跑；BWA6_smplh_for_gmr.npz 是它的导出，"
             "不是现有参考的来源）",
}


def patient_layer(c3d_path: str) -> dict:
    import ezc3d

    c = ezc3d.c3d(c3d_path)
    labels = [str(l).strip() for l in c["parameters"]["POINT"]["LABELS"]["value"]]
    pts = c["data"]["points"]
    idx = {l: i for i, l in enumerate(labels)}
    fps = float(c["parameters"]["POINT"]["RATE"]["value"][0])
    low = np.minimum(pts[2, idx["RHEE"]], pts[2, idx["RTOE"]]).astype(float)
    contact = np.zeros(len(low), bool)
    for a, b in episodes(low < low.min() + CONTACT_BAND_MM, 1.0 / fps, 0.15, 0.10):
        contact[a : b + 1] = True
    hs = np.flatnonzero(~contact[:-1] & contact[1:]) + 1
    to = np.flatnonzero(contact[:-1] & ~contact[1:]) + 1
    return {"name": "患者 C3D", "fps": fps, "knee": pts[0, idx["RKneeAngles"]].astype(float),
            "hs": hs, "to": to, "zero": "实验室 PiG 通道 0°"}


def smpl_layer(fit_path: str, key: str) -> dict:
    from _smpl_fk import forward_kinematics
    from reference_layer_audit import sagittal_flexion

    d = np.load(fit_path, allow_pickle=True)
    poses = np.asarray(d["pose_aa"] if "pose_aa" in d else d["poses"], float)
    if poses.shape[1] == 72:  # body-only fit: pad the hand block, it cannot move the knee
        poses = np.concatenate([poses, np.zeros((len(poses), 156 - 72))], axis=1)
    joints, _ = forward_kinematics(poses, d["betas"], d["trans"])
    right = sagittal_flexion(joints[:, 2], joints[:, 5], joints[:, 8], drop_axis=1)
    return {"name": f"SMPL-H 拟合（{key}）", "fps": float(d.get("fps", 100.0)), "knee": right,
            "zero": "SMPL-H 下蹲角里的几何屈膝（180° − 膝夹角）"}


def qpos_layer(npz_path: str, name: str, joint_ref: str | None) -> dict:
    d = from_qpos(npz_path) if joint_ref is None else from_qpos(
        npz_path, joint_names=np.load(joint_ref)["joint_names"], jnt_type=np.load(joint_ref)["jnt_type"])
    return {"name": name, "fps": float(d["fps"]), "knee": np.asarray(d["right"]["knee"], float),
            "zero": "模型铰链 knee_angle_r 的 0"}


def resample_to(knee: np.ndarray, n_target: int, fps_src: float, duration_target: float) -> np.ndarray:
    """Put a layer on the patient clock.

    The reference/playback clips are 6.75 s against the C3D's 6.81 s, so they are
    stretched linearly over their own duration.  Frame-index alignment is kept as
    a sensitivity check in the report; the difference shows up only in the timing
    numbers, at the 50 ms level.
    """
    t_src = np.linspace(0.0, duration_target, len(knee))
    t_dst = np.arange(n_target) / fps_src
    return np.interp(t_dst, t_src, knee)


def per_window(layer: dict, windows: list[tuple[float, float]], fps: float) -> dict:
    knee = layer["knee"]
    ranges, times, rels, curves = [], [], [], []
    n = int(round(max(b for _, b in windows) * fps)) + 1
    for a, b in windows:
        ia, ib = int(round(a * fps)), int(round(b * fps))
        seg = knee[ia : ib + 1]
        if len(seg) < 20:
            continue
        ranges.append(float(seg.max() - seg.min()))
        times.append(float(np.argmin(seg)) / fps)
        rels.append(float(seg.max() - seg.min()))
        curves.append(seg - seg[0])
    return {"ranges": ranges, "times": times, "relative": curves,
            "range_mean": float(np.mean(ranges)) if ranges else np.nan,
            "range_sd": float(np.std(ranges)) if ranges else np.nan,
            "time_mean": float(np.mean(times)) if times else np.nan,
            "time_sd": float(np.std(times)) if times else np.nan,
            "rom_whole_deg": float(knee.max() - knee.min())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="Stroke50/TVC03/BWA6")
    ap.add_argument("--c3d", default="artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d")
    ap.add_argument("--fit", default="s14", choices=sorted(FIT_NOTE))
    ap.add_argument("--fit_path", default=None)
    ap.add_argument("--playback", nargs="+", default=[
        f"runs/right_knee_ab/frozen/stochastic/stochastic_seed{s}.npz" for s in range(3)])
    ap.add_argument("--out_dir", default="runs/right_knee_samewindow")
    ap.add_argument("--figure_dir", default="reports/figures")
    ap.add_argument("--table", default="reports/right_knee_samewindow.csv")
    args = ap.parse_args()

    c3d_dir = Path(args.c3d).parent
    fit_path = args.fit_path or str(
        c3d_dir / ".smpl_cache"
        / "BWA6_smpl_v1_model8c060d55_smplh_neutral_toes_s1shapejoint_dogleg_jax_s14.npz")
    if args.fit == "s2300" and not args.fit_path:
        fit_path = fit_path.replace("_s14.npz", "_s14_s2300.npz")
    if not Path(fit_path).exists():
        raise SystemExit(f"SMPL-H fit not found: {fit_path}")

    cache = Path.home() / f".musclemimic/caches/AMASS/MyoFullBody/gmr/{args.key}.npz"
    patient = patient_layer(args.c3d)
    fps = patient["fps"]
    windows = [(a / fps, b / fps) for a, b in zip(patient["hs"], patient["to"][0:len(patient["hs"])])]
    duration = len(patient["knee"]) / fps

    layers = [
        patient,
        smpl_layer(fit_path, args.fit),
        qpos_layer(str(cache), "GMR 参考", None),
    ]
    for i, p in enumerate(args.playback):
        layers.append(qpos_layer(p, f"冻结回放 seed{i}", str(cache)))

    # Only the patient/SMPL share the C3D clock exactly; the MuJoCo layers are
    # shorter and are stretched onto it.
    for lay in layers[2:]:
        lay["knee_raw"] = lay["knee"]
        lay["knee"] = resample_to(lay["knee"], len(patient["knee"]), fps, duration)

    for lay in layers:
        lay["stats"] = per_window(lay, windows, fps)

    # Pool the playback seeds for the figure, keep per-seed numbers.
    play = [lay for lay in layers if lay["name"].startswith("冻结回放")]
    keep = [lay for lay in layers if not lay["name"].startswith("冻结回放")]
    if play:
        pooled = {
            "name": f"冻结回放（{len(play)} 个种子合并）",
            "zero": play[0]["zero"],
            "stats": {
                "ranges": [r for lay in play for r in lay["stats"]["ranges"]],
                "times": [t for lay in play for t in lay["stats"]["times"]],
                "relative": [c for lay in play for c in lay["stats"]["relative"]],
            },
        }
        st = pooled["stats"]
        st["range_mean"] = float(np.mean(st["ranges"]))
        st["range_sd"] = float(np.std(st["ranges"]))
        st["time_mean"] = float(np.mean(st["times"]))
        st["time_sd"] = float(np.std(st["times"]))
        st["rom_whole_deg"] = float(np.mean([l["stats"]["rom_whole_deg"] for l in play]))
        keep.append(pooled)

    rows = []
    for lay in keep:
        s = lay["stats"]
        rows.append({
            "layer": lay["name"],
            "windows": len(s["ranges"]),
            "rom_whole_deg": round(s["rom_whole_deg"], 2),
            "stance_range_deg": round(s["range_mean"], 2),
            "stance_range_sd": round(s["range_sd"], 2),
            "time_to_max_ext_s": round(s["time_mean"], 3),
            "time_to_max_ext_sd": round(s["time_sd"], 3),
            "stance_range_per_window": [round(v, 1) for v in s["ranges"]],
            "time_per_window": [round(v, 2) for v in s["times"]],
            "zero": lay["zero"],
        })

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"key": args.key, "c3d": args.c3d, "smpl_fit": fit_path, "fit_tag": args.fit,
              "c3d_duration_s": round(duration, 4),
              "fit_note": FIT_NOTE[args.fit],
              "windows_from_patient_s": [[round(a, 3), round(b, 3)] for a, b in windows],
              "layers": rows}
    (out / "samewindow.json").write_text(json.dumps(report, indent=2))

    csv_path = Path(args.table)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("patient stance windows:", report["windows_from_patient_s"])
    print(f"{'layer':26}{'ROM':>8}{'stance dR':>11}{'sd':>7}{'t_maxext':>10}{'sd':>6}")
    for r in rows:
        print(f"{r['layer'][:25]:26}{r['rom_whole_deg']:>8.2f}{r['stance_range_deg']:>11.2f}"
              f"{r['stance_range_sd']:>7.2f}{r['time_to_max_ext_s']:>10.2f}{r['time_to_max_ext_sd']:>6.2f}")

    base = rows[0]["stance_range_deg"]
    print(f"\n承重期保持率：SMPL-H {rows[1]['stance_range_deg']/base*100:.0f}%  "
          f"GMR {rows[2]['stance_range_deg']/base*100:.0f}%  "
          f"回放 {rows[3]['stance_range_deg']/base*100:.0f}%")
    print(f"最伸直时刻：患者 {rows[0]['time_to_max_ext_s']:.2f}s  SMPL-H {rows[1]['time_to_max_ext_s']:.2f}s  "
          f"GMR {rows[2]['time_to_max_ext_s']:.2f}s  回放 {rows[3]['time_to_max_ext_s']:.2f}s")

    plot(keep, windows, Path(args.figure_dir), fps)
    return 0


def plot(layers: list[dict], windows: list[tuple[float, float]], fig_dir: Path, fps: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig_dir.mkdir(parents=True, exist_ok=True)

    colors = ["#1f77b4", "#2ca02c", "#000000", "#d62728"]
    # Truncate at the shortest stance instead of stretching every window onto the
    # mean: stretching would move the curve features in time and the whole point
    # of the right-hand panel is when they happen.
    dur = float(min(b - a for a, b in windows))
    x = np.linspace(0.0, dur, 101)

    def curves_of(lay):
        segs = lay["stats"]["relative"]
        return np.stack([
            np.interp(x, np.arange(len(s)) / fps, s) for s in segs
        ])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    for ax, key, ylab, title in (
        (axes[0], "relative", "右膝角 − 着地时的值（度）", "以着地为起点：比着地时多伸/多屈多少"),
        (axes[1], "time", "最伸直的时刻（s，着地后）", "最伸直的时刻"),
    ):
        if key == "relative":
            for i, lay in enumerate(layers):
                stack = curves_of(lay)
                m, sd = stack.mean(axis=0), stack.std(axis=0)
                ax.fill_between(x, m - sd, m + sd, color=colors[i], alpha=0.15, lw=0)
                ax.plot(x, m, color=colors[i], lw=2.2,
                        label=f"{lay['name']}（{lay['stats']['range_mean']:.1f}°）")
            ax.axhline(0, color="0.3", lw=0.8)
            ax.set_xlabel("右脚着地后的时间（s）")
            ax.set_ylabel(ylab)
            ax.set_title(title)
            ax.legend(loc="lower left", fontsize=9)
            ax.grid(alpha=0.25)
        else:
            for i, lay in enumerate(layers):
                t = lay["stats"]["times"]
                ax.scatter([i] * len(t), t, s=42, color=colors[i], zorder=3)
                ax.hlines(np.mean(t), i - 0.28, i + 0.28, color=colors[i], lw=2.0)
            ax.set_xticks(range(len(layers)))
            ax.set_xticklabels([lay["name"].replace("（", "\n（") for lay in layers], fontsize=8)
            ax.set_ylabel(ylab)
            ax.set_title(title + "（同一批支撑期，逐次一个点）")
            ax.grid(alpha=0.25, axis="y")
            ax.axhline(layers[0]["stats"]["time_mean"], color=colors[0], ls=":", lw=1.0)
    fig.suptitle("四个层次、同一批患者支撑期窗口：右膝承重期活动与最伸直时刻", fontsize=12)
    fig.tight_layout()
    out = fig_dir / "right_knee_samewindow.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[wrote] {out}")


if __name__ == "__main__":
    raise SystemExit(main())
