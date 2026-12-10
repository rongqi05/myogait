#!/usr/bin/env python3
"""Does the foot leave the reference first, or the body?

One experiment, no training.  For each genuine swing step of the same frozen
policy on both references, take the window 200 ms before touchdown to 150 ms
after it and decompose the tracking error into

  * the **swing foot** (calcaneus) versus where the reference puts it, and
  * the **whole-body COM** versus where the reference puts it,

both projected on the axes of the reference's *initial* heading (forward = +x,
left = +y; both references are canonicalised to heading 0, origin at start), so
a rotating body does not smear into the lateral component.  The question the
data has to answer is which of the two starts moving away earlier.

Two bookkeeping fixes matter for this:

1. ``all_landings`` in ``analyze_step_transfer.py`` counts *contact events*.
   A foot that unloads for 2 substeps and touches again is one step, not two.
   Here a swing step requires the foot to have been below 5 N for >= 90 ms and
   to have lifted >= 20 mm since then; everything else is a re-contact and is
   reported separately, never pooled.
2. The reference is a kinematic trajectory with no measured load, so its own
   "touchdown" is not identified; instead each replay substep carries the
   reference frame it was trained against (``ref_step``), and the reference
   geometry is indexed with it.  The approximation is one 10 ms reference frame
   per window, i.e. a few millimetres at walking speed.

The same swing-window decomposition is drawn for the two GMR references alone,
around the patient's four right-foot stance onsets, which needs no touchdown
definition at all.

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/analyze_foot_vs_com.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

TOUCH_N = 5.0
MIN_OFF_S = 0.090
MIN_LIFT_M = 0.020
W_PRE, W_POST = 0.20, 0.15
GRID_DT = 0.002
COLOR = {"BWA6": "#1f77b4", "knee80": "#d62728"}
REF_PATH = {"BWA6": "Stroke50/TVC03/BWA6", "knee80": "Stroke50/TVC03/BWA6_knee80"}


def load(root: Path, name: str, seed: int) -> dict:
    d = np.load(Path(root) / f"{name}_seed{seed}.npz")
    return {k: d[k] for k in d.files if k != "intervals_json"}


def ref_geometry(name: str, checkpoint: str, cache_dir: Path) -> dict:
    """COM and calcaneus positions of one reference trajectory (kinematic)."""
    out = cache_dir / f"refgeom_{name}.npz"
    if out.exists():
        d = np.load(out)
        return {k: d[k] for k in d.files}
    import mujoco

    from _env_builder import build_eval_bundle, env_model

    bundle = build_eval_bundle(checkpoint_path=checkpoint, motion_path=REF_PATH[name])
    model = env_model(bundle.env)
    data = mujoco.MjData(model)
    bl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_l")
    br = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_r")
    ref = np.load(Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr" /
                  f"{REF_PATH[name]}.npz")
    qpos = np.asarray(ref["qpos"], float)
    com, fl, fr, zl = [], [], [], []
    for q in qpos:
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        com.append(np.asarray(data.subtree_com[1], float).copy())
        fl.append(np.asarray(data.xpos[bl], float).copy())
        fr.append(np.asarray(data.xpos[br], float).copy())
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, com=np.array(com), foot_left=np.array(fl),
                        foot_right=np.array(fr),
                        t=np.arange(len(qpos)) * 0.01)
    return {"com": np.array(com), "foot_left": np.array(fl),
            "foot_right": np.array(fr), "t": np.arange(len(qpos)) * 0.01}


def swing_steps(rec):
    """Genuine swing steps: >=90 ms unloaded and >=20 mm of clearance."""
    t = rec["t"]
    dt = float(rec["dt_phys"])
    out = []
    for side in ("left", "right"):
        fn = np.asarray(rec[f"fn_{side[0]}"], float)
        z = np.asarray(rec[f"foot_{side}"], float)[:, 2]
        up = np.flatnonzero((fn[:-1] <= TOUCH_N) & (fn[1:] > TOUCH_N)) + 1
        for i in up:
            j = i
            while j > 0 and fn[j - 1] <= TOUCH_N:
                j -= 1
            off = (i - j) * dt
            lift = float(z[j : i + 1].max() - z[i])
            out.append({"i_td": int(i), "side": side, "t": float(t[i]),
                        "off_s": float(off), "lift_m": lift,
                        "genuine": bool(off >= MIN_OFF_S and lift >= MIN_LIFT_M)})
        # re-contacts: everything else on that foot
    out.sort(key=lambda r: r["t"])
    return out


def window(rec, refgeo, step):
    """Aligned tracking errors of the swing foot and of the COM."""
    t = rec["t"]
    dt = float(rec["dt_phys"])
    i0 = int(step["i_td"] - round(W_PRE / dt))
    i1 = int(step["i_td"] + round(W_POST / dt))
    if i0 < 0 or i1 >= len(t):
        return None
    side = step["side"]
    sel = slice(i0, i1 + 1)
    rs = np.clip(np.asarray(rec["ref_step"][sel], int), 0, len(refgeo["t"]) - 1)
    foot = np.asarray(rec[f"foot_{side}"][sel], float)
    rfoot = np.asarray(refgeo[f"foot_{side}"], float)[rs]
    com = np.asarray(rec["com"][sel], float)
    rcom = np.asarray(refgeo["com"], float)[rs]
    # errors on the reference's initial-heading axes (forward +x, left +y)
    e_foot = foot[:, :2] - rfoot[:, :2]
    e_com = com[:, :2] - rcom[:, :2]
    # the limb's own path: foot relative to the body, so the body's drift is not
    # counted as "the foot moved"
    e_rel = (foot[:, :2] - com[:, :2]) - (rfoot[:, :2] - rcom[:, :2])
    # change of each error since the start of the window
    d_foot = e_foot - e_foot[0]
    d_com = e_com - e_com[0]
    d_rel = e_rel - e_rel[0]
    trel = t[sel] - float(t[step["i_td"]])
    return {"t_rel": trel, "d_foot_fa": d_foot[:, 0], "d_foot_lat": d_foot[:, 1],
            "d_rel_fa": d_rel[:, 0], "d_rel_lat": d_rel[:, 1],
            "d_com_fa": d_com[:, 0], "d_com_lat": d_com[:, 1],
            "com_lat_vel": np.gradient(com[:, 1], dt),
            "foot_z": foot[:, 2],
            "fn_swing": np.asarray(rec[f"fn_{side[0]}"][sel], float),
            "fn_other": np.asarray(
                rec["fn_r" if side == "left" else "fn_l"][sel], float),
            "step": step}


def first_cross(trel, series, th):
    idx = np.flatnonzero(np.abs(series) > th)
    return float(trel[idx[0]]) if len(idx) else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_root", default="runs/foot_slip_diag_base")
    ap.add_argument("--knee_root", default="runs/foot_slip_diag")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--cache_dir", default="runs")
    ap.add_argument("--table", default="reports/foot_vs_com_steps.csv")
    ap.add_argument("--figure_dir", default="reports/figures")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--t_max", type=float, default=2.3)
    args = ap.parse_args()

    geo = {name: ref_geometry(name, args.checkpoint, Path(args.cache_dir))
           for name in ("BWA6", "knee80")}

    rows, curves = [], {"BWA6": [], "knee80": []}
    counts = {"BWA6": {}, "knee80": {}}
    for seed in args.seeds:
        for name, root in (("BWA6", args.base_root), ("knee80", args.knee_root)):
            rec = load(Path(root), "frozen", seed)
            steps = [s for s in swing_steps(rec) if s["t"] <= args.t_max]
            counts[name][seed] = {"events": len(steps),
                                  "genuine": sum(1 for s in steps if s["genuine"])}
            for s in steps:
                s["seed"] = seed
                if not s["genuine"]:
                    rows.append({"seed": seed, "arm": name, "t": round(s["t"], 3),
                                 "side": s["side"], "off_s": round(s["off_s"], 3),
                                 "lift_mm": round(s["lift_m"] * 1000, 1),
                                 "genuine": False})
                    continue
                w = window(rec, geo[name], s)
                if w is None:
                    continue
                curves[name].append(w)
                row = {"seed": seed, "arm": name, "t": round(s["t"], 3),
                       "side": s["side"], "off_s": round(s["off_s"], 3),
                       "lift_mm": round(s["lift_m"] * 1000, 1), "genuine": True}
                for th in (0.02, 0.03, 0.05):
                    tag = f"{th*100:.0f}cm"
                    row[f"t_foot_lat_{tag}"] = round(first_cross(w["t_rel"], w["d_foot_lat"], th), 3)
                    row[f"t_foot_fa_{tag}"] = round(first_cross(w["t_rel"], w["d_foot_fa"], th), 3)
                    row[f"t_rel_lat_{tag}"] = round(first_cross(w["t_rel"], w["d_rel_lat"], th), 3)
                    row[f"t_rel_fa_{tag}"] = round(first_cross(w["t_rel"], w["d_rel_fa"], th), 3)
                    row[f"t_com_lat_{tag}"] = round(first_cross(w["t_rel"], w["d_com_lat"], th), 3)
                    row[f"t_com_fa_{tag}"] = round(first_cross(w["t_rel"], w["d_com_fa"], th), 3)
                row["com_lat_vel_at_td"] = round(float(
                    w["com_lat_vel"][len(w["t_rel"]) // 2 - int(round(W_PRE / GRID_DT))]), 3)
                row["d_foot_lat_at_td"] = round(float(w["d_foot_lat"][
                    int(round(W_PRE / GRID_DT))]), 3)
                row["d_com_lat_at_td"] = round(float(w["d_com_lat"][
                    int(round(W_PRE / GRID_DT))]), 3)
                rows.append(row)

    tpath = Path(args.table)
    tpath.parent.mkdir(parents=True, exist_ok=True)
    head = ["seed", "arm", "t", "side", "off_s", "lift_mm", "genuine"]
    keys = head + sorted({k for r in rows for k in r} - set(head))
    with tpath.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"[wrote] {tpath}")

    print("\n接触事件 vs 真实步（0–2.3 s）")
    print(f"{'seed':>4} {'BWA6 事件/步':>14} {'knee80 事件/步':>16}")
    for seed in args.seeds:
        b, k = counts["BWA6"][seed], counts["knee80"][seed]
        print(f"{seed:>4} {b['events']:>8d}/{b['genuine']:<5d} {k['events']:>10d}/{k['genuine']:<5d}")
    tb = sum(v["events"] for v in counts["BWA6"].values())
    tk = sum(v["events"] for v in counts["knee80"].values())
    gb = sum(v["genuine"] for v in counts["BWA6"].values())
    gk = sum(v["genuine"] for v in counts["knee80"].values())
    print(f"{'合计':>4} {tb:>8d}/{gb:<5d} {tk:>10d}/{gk:<5d}")

    print("\n偏差起点（相对着地，秒；负=着地前）。阈值 3 cm；foot_rel = 相对身体的足端路径")
    print(f"{'arm':>7} {'n':>3} {'foot_lat':>9} {'rel_lat':>8} {'com_lat':>8} "
          f"{'limb先':>7} {'body先':>7}")
    for name in ("BWA6", "knee80"):
        sub = [r for r in rows if r.get("genuine") and r["arm"] == name]
        if not sub:
            continue

        def med(k):
            vals = [r[k] for r in sub if isinstance(r.get(k), float) and np.isfinite(r[k])]
            return float(np.median(vals)) if vals else float("nan")

        limb_first = sum(1 for r in sub
                         if np.isfinite(r["t_rel_lat_3cm"]) and np.isfinite(r["t_com_lat_3cm"])
                         and r["t_rel_lat_3cm"] < r["t_com_lat_3cm"])
        body_first = sum(1 for r in sub
                         if np.isfinite(r["t_rel_lat_3cm"]) and np.isfinite(r["t_com_lat_3cm"])
                         and r["t_com_lat_3cm"] < r["t_rel_lat_3cm"])
        print(f"{name:>7} {len(sub):3d} {med('t_foot_lat_3cm'):9.3f} {med('t_rel_lat_3cm'):8.3f} "
              f"{med('t_com_lat_3cm'):8.3f} {limb_first:7d} {body_first:7d}")

    print("\n相对自身参考的偏移（集合均值，m）。limb=足相对身体，body=质心")
    print(f"{'arm':>7} {'量':>5} {'-0.10s':>8} {'0.00s':>7} {'+0.15s':>8}")
    for name in ("BWA6", "knee80"):
        if not curves[name]:
            continue
        for key, tag in (("d_rel_lat", "limb横"), ("d_rel_fa", "limb前"),
                         ("d_com_lat", "body横"), ("d_com_fa", "body前")):
            g, m, sd, n = ensemble(curves[name], key)
            pick = [float(np.interp(x, g, m)) for x in (-0.10, 0.0, 0.15)]
            print(f"{name:>7} {tag:>5} {pick[0]:8.3f} {pick[1]:7.3f} {pick[2]:8.3f}")

    dmax = np.max(np.abs(geo["knee80"]["foot_right"] - geo["BWA6"]["foot_right"]))
    dmaxc = np.max(np.abs(geo["knee80"]["com"] - geo["BWA6"]["com"]))
    print(f"\n两条参考之间的最大差：右脚 {dmax*1000:.1f} mm，质心 {dmaxc*1000:.1f} mm")

    plot_ensemble(Path(args.figure_dir), curves)
    plot_reference(Path(args.figure_dir), geo)
    plot_seeds_grid(Path(args.figure_dir), curves, (1, 2, 3, 4, 6, 7))
    return 0


def ensemble(curves, key):
    grid = np.arange(-W_PRE, W_POST + 1e-9, GRID_DT)
    rows = []
    for w in curves:
        rows.append(np.interp(grid, w["t_rel"], w[key]))
    m = np.array(rows)
    return grid, m.mean(axis=0), m.std(axis=0), len(rows)


def plot_ensemble(figdir: Path, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 0.85]})
    for name in ("BWA6", "knee80"):
        if not curves[name]:
            continue
        c = COLOR[name]
        g, m, s, n = ensemble(curves[name], "d_rel_lat")
        axes[0].plot(g, m, color=c, lw=2.0, label=f"{name} 相对身体（n={n}）")
        axes[0].fill_between(g, m - s, m + s, color=c, alpha=0.15, lw=0)
        g, m, s, _ = ensemble(curves[name], "d_rel_fa")
        axes[0].plot(g, m, color=c, lw=1.2, ls="--")
        g, m, s, n = ensemble(curves[name], "d_com_lat")
        axes[1].plot(g, m, color=c, lw=2.0, label=f"{name} 横向（n={n}）")
        axes[1].fill_between(g, m - s, m + s, color=c, alpha=0.15, lw=0)
        g, m, s, _ = ensemble(curves[name], "d_com_fa")
        axes[1].plot(g, m, color=c, lw=1.2, ls="--")
        g, m, s, _ = ensemble(curves[name], "fn_swing")
        axes[2].plot(g, m, color=c, lw=1.6)
        g, m, s, _ = ensemble(curves[name], "fn_other")
        axes[2].plot(g, m, color=c, lw=1.1, ls=":")
    for ax in axes[:2]:
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axvline(0, color="0.3", lw=1.0, ls="--")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("摆动脚（相对身体）对参考的偏移 (m)\n实线=横向 虚线=前后")
    axes[1].set_ylabel("全身质心相对自身参考的偏移 (m)\n实线=横向 虚线=前后")
    axes[2].set_ylabel("同一步内两脚竖直力 (N)\n粗=摆动脚 细=支撑脚")
    axes[2].set_xlabel("相对着地的时间 (s)；竖虚线=着地")
    axes[0].legend(fontsize=9, loc="upper left")
    axes[1].legend(fontsize=9, loc="upper left")
    axes[0].set_title("真实摆动步（每步各自对齐着地）：先偏的是「脚相对身体」，还是「身体」？")
    fig.tight_layout()
    out = figdir / "foot_vs_com_ensemble.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[wrote] {out}")


def plot_reference(figdir: Path, geo):
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    w = json.loads(Path("runs/right_knee_samewindow/samewindow.json").read_text())
    windows = [tuple(x) for x in w["windows_from_patient_s"]]
    c3d_frames = int(round(float(w["c3d_duration_s"]) * 100.0))
    ref_frames = len(geo["BWA6"]["t"])
    scale = ref_frames / float(c3d_frames)

    fig, axes = plt.subplots(2, len(windows), figsize=(3.6 * len(windows), 6.4), sharex=True)
    for j, (a, b) in enumerate(windows):
        fa = a * scale                                  # reference frame of onset
        rel = np.arange(-int(round(0.25 / 0.01)), int(round(0.15 / 0.01)) + 1)
        idx = np.clip(int(round(fa)) + rel, 0, ref_frames - 1)
        tt = rel * 0.01
        for name in ("BWA6", "knee80"):
            g = geo[name]
            c = COLOR[name]
            com = g["com"][idx][:, :2] - g["com"][idx][0, :2]
            fr = g["foot_right"][idx][:, :2] - g["foot_right"][idx][0, :2]
            axes[0, j].plot(tt, fr[:, 1], color=c, lw=1.8)
            axes[0, j].plot(tt, fr[:, 0], color=c, lw=1.1, ls="--")
            axes[1, j].plot(tt, com[:, 1], color=c, lw=1.8)
            axes[1, j].plot(tt, com[:, 0], color=c, lw=1.1, ls="--")
        for ax in axes[:, j]:
            ax.axvline(0, color="0.4", ls="--", lw=0.9)
            ax.axhline(0, color="0.5", lw=0.7)
            ax.grid(alpha=0.2)
        axes[0, j].set_title(f"患者第 {j+1} 个支撑窗口起点 {a:.2f}s", fontsize=9.5)
    axes[0, 0].set_ylabel("参考的右脚位移 (m)\n实线=横向 虚线=前后")
    axes[1, 0].set_ylabel("参考的质心位移 (m)\n实线=横向 虚线=前后")
    for ax in axes[1]:
        ax.set_xlabel("相对窗口起点 (s)")
    fig.suptitle("两条 GMR 参考（运动学，无受力）：患者着地时刻附近的连续轨迹，蓝=BWA6 红=knee80")
    fig.tight_layout()
    out = figdir / "foot_vs_com_reference.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[wrote] {out}")


def plot_seeds_grid(figdir: Path, curves, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), sharex=True, sharey=True)
    for ax, seed in zip(axes.ravel(), seeds):
        for arm in ("BWA6", "knee80"):
            sub = [w for w in curves[arm] if w["step"].get("seed") == seed]
            for w in sub:
                ax.plot(w["t_rel"], w["d_rel_lat"], color=COLOR[arm], lw=0.9, alpha=0.5)
                ax.plot(w["t_rel"], w["d_com_lat"], color=COLOR[arm], lw=0.9, ls="--", alpha=0.5)
        ax.axvline(0, color="0.35", ls="--", lw=0.9)
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set_title(f"seed {seed}（每根线=一次真实摆动步）", fontsize=9.5)
        ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("实线：足（相对身体）\n虚线：质心\n横向偏移 (m)")
    for ax in axes[1]:
        ax.set_xlabel("相对着地的时间 (s)")
    fig.suptitle("六个配对种子：摆动期内「脚相对身体」与「身体」各自对参考的横向偏移"
                 "（蓝=BWA6 红=knee80）")
    fig.tight_layout()
    out = figdir / "foot_vs_com_seeds.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[wrote] {out}")


if __name__ == "__main__":
    raise SystemExit(main())
