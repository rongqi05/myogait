#!/usr/bin/env python3
"""One seed, two references: what happens at the step where balance is lost.

The same frozen policy walks the whole clip on ``BWA6`` and falls at ~2 s on
``BWA6_knee80`` (seeds 1, 2, 3, 4, 6, 7).  Both replays of a seed share a clock
and a start frame, so the same hand-over can be looked at twice.

Three quantities, all rebuilt at 2 ms by ``scripts/foot_slip_diagnostic.py``:

1. both feet's vertical force, with the incoming foot's touchdown and the
   outgoing foot's release, i.e. how much weight the new foot already carries
   when the old one lets go;
2. the whole-body COM relative to the loaded foot, laterally, with its drift
   rate (a COM already coming back reads differently from one still going out);
3. the incoming foot's landing offset from the COM at the real touchdown.

A "hand-over" is defined as a **sustained switch of the load share** (the foot
carrying more than half of the vertical force changes and stays that way for at
least 50 ms).  That is well defined even though these contacts chatter: with the
repository's 0.15 s stance merging most episodes collapse into one or two phases
and the hand-over disappears.  The touchdown is the last raw 5 N up-crossing of
the incoming foot before that switch; the release is the first 25 ms-smoothed dip
below 20 N of the outgoing foot after it.

The COM/support-foot offset is discontinuous when the support foot changes, so
the series is cut (NaN) at each switch instead of being smoothed across it, and
drift rates are only taken inside one hand-over window.

The GMR reference is a kinematic trajectory: its COM and foot positions can be
computed, but it carries no measured load.  A COM that briefly passes outside
the support foot in the reference does not by itself prove the reference is
infeasible; the evidence used here is the same difference repeating at the same
contact events in the same seed.

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/analyze_step_transfer.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

FORCE_N = 20.0
TOUCH_N = 5.0
PAIR_SEEDS = (1, 2, 3, 4, 6, 7)
CONTROL_SEEDS = (0, 5)
T_WINDOW = 2.3
COLOR = {"BWA6": "#1f77b4", "knee80": "#d62728"}


def load(root: Path, name: str, seed: int) -> dict:
    d = np.load(Path(root) / f"{name}_seed{seed}.npz")
    return {k: d[k] for k in d.files if k != "intervals_json"}


def sm(x, dt, win=0.025):
    k = max(1, int(round(win / dt)))
    return np.convolve(x, np.ones(k) / k, mode="same")


def runs(mask, dt, min_s=0.05):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    out, start, prev = [], idx[0], idx[0]
    for k in idx[1:]:
        if k != prev + 1:
            out.append([start, prev])
            start = k
        prev = k
    out.append([start, prev])
    return [(a, b) for a, b in out if (b - a + 1) * dt >= min_s]


def handovers(rec):
    """Sustained switches of which foot carries more than half the load."""
    t = rec["t"]
    dt = float(rec["dt_phys"])
    fl, fr = np.asarray(rec["fn_l"], float), np.asarray(rec["fn_r"], float)
    fls, frs = sm(fl, dt), sm(fr, dt)
    who = np.where(fls > frs, "left", "right")
    labels = np.array([""] * len(t), dtype=object)
    for a, b in runs(fls + frs > 50.0, dt, 0.02):
        for side in ("left", "right"):
            for s_, e_ in runs(who[a : b + 1] == side, dt, 0.05):
                labels[a + s_ : a + e_ + 1] = side
    out, seen = [], set()
    for i in range(1, len(t)):
        if not (labels[i] and labels[i - 1]) or labels[i] == labels[i - 1]:
            continue
        side = labels[i]
        fn_in = fl if side == "left" else fr
        fn_out_s = frs if side == "left" else fls
        j = i
        while j > 0 and fn_in[j] > TOUCH_N:
            j -= 1
        i_td = j + 1
        if fn_in[i_td] <= TOUCH_N:
            i_td = i
        hi = min(i + int(round(0.8 / dt)), len(t))
        rel = np.flatnonzero(fn_out_s[i_td:hi] < FORCE_N)
        i_un = i_td + int(rel[0]) if len(rel) else i
        rec_ = {"in_foot": side, "out_foot": "right" if side == "left" else "left",
                "t_switch": float(t[i]), "i_td": int(i_td), "i_un": int(i_un)}
        key = (rec_["i_td"], rec_["i_un"], rec_["in_foot"])
        if key not in seen:
            seen.add(key)
            out.append(rec_)
    return out


def landing(rec, side: str, i: int) -> dict:
    """Foot minus COM at a substep, in the pelvis heading frame."""
    yaw = np.radians(float(rec["yaw_pelvis"][i]))
    fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    lat = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    rel = np.asarray(rec[f"foot_{side}"][i], float) - np.asarray(rec["com"][i], float)
    sign = 1.0 if side == "left" else -1.0      # outward-positive
    return {"lat": float(rel @ lat), "fa": float(rel @ fwd),
            "out": sign * float(rel @ lat)}


FIX_W = 0.15          # every step is read over the same window
CATCH_N = 300.0       # "the new foot has caught the weight"


def metrics(rec, land: dict) -> dict:
    """One genuine touchdown: what the two feet do in the following 0.35 s."""
    t = rec["t"]
    dt = float(rec["dt_phys"])
    side = land["side"]
    other = "right" if side == "left" else "left"
    i_td = land["i"]
    fn_in = np.asarray(rec[f"fn_{side[0]}"], float)
    fn_out = np.asarray(rec[f"fn_{other[0]}"], float)
    fo_s = sm(fn_out, dt)
    n = len(t)
    i_fix = min(i_td + int(round(FIX_W / dt)), n - 1)
    i_050 = min(i_td + int(round(0.05 / dt)), n - 1)
    i_150 = i_fix
    hi = min(i_td + int(round(0.35 / dt)), n)
    rel = np.flatnonzero(fo_s[i_td:hi] < FORCE_N)
    i_un = i_td + int(rel[0]) if len(rel) else -1
    catch = np.flatnonzero(fn_in[i_td:hi] >= CATCH_N)
    i_catch = i_td + int(catch[0]) if len(catch) else -1
    yaw = np.radians(np.asarray(rec["yaw_pelvis"][i_td : i_fix + 1], float))
    lat = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=1)
    vec = (np.asarray(rec["com"][i_td : i_fix + 1], float)
           - np.asarray(rec[f"foot_{side}"][i_td : i_fix + 1], float))
    sign = 1.0 if side == "left" else -1.0
    off = np.einsum("ij,ij->i", vec, lat) * sign
    tt = t[i_td : i_fix + 1] - t[i_td]
    return {
        "side": side,
        "t_touch": float(t[i_td]),
        "fn_other_at_touch_n": float(fn_out[i_td]),
        "fn_in_at_050ms_n": float(fn_in[i_050]),
        "fn_in_at_150ms_n": float(fn_in[i_150]),
        "share_in_at_050ms": float(fn_in[i_050] / max(fn_in[i_050] + fn_out[i_050], 1e-9)),
        "share_in_at_150ms": float(fn_in[i_150] / max(fn_in[i_150] + fn_out[i_150], 1e-9)),
        "t_catch_s": float(t[i_catch] - t[i_td]) if i_catch > 0 else float("nan"),
        "t_release_out_s": float(t[i_un] - t[i_td]) if i_un > 0 else float("nan"),
        "fn_in_at_release_n": float(fn_in[i_un]) if i_un > 0 else float("nan"),
        "released_before_catch": bool(i_un > 0 and (i_catch < 0 or i_un < i_catch)),
        "total_force_min_150ms_n": float((fn_in[i_td : i_fix + 1] + fn_out[i_td : i_fix + 1]).min()),
        "com_out_at_touch_m": float(off[0]),
        "com_out_at_150ms_m": float(off[-1]),
        "com_out_drift_m_s": float(np.polyfit(tt, off, 1)[0]) if len(tt) > 3 else float("nan"),
        "land_lat_m": land["lat"], "land_out_m": land["out"], "land_fa_m": land["fa"],
    }


def all_landings(rec):
    """Every real touchdown, for the landing-offset panel."""
    t = rec["t"]
    dt = float(rec["dt_phys"])
    out = []
    for side in ("left", "right"):
        fn = np.asarray(rec[f"fn_{side[0]}"], float)
        up = np.flatnonzero((fn[:-1] <= TOUCH_N) & (fn[1:] > TOUCH_N)) + 1
        last, keep = -1e9, []
        for i in up:
            if (i - last) * dt > 0.08:
                keep.append(i)
                last = i
        for i in keep:
            if t[i] <= T_WINDOW:
                out.append({"side": side, "i": int(i), "t": float(t[i]),
                            **landing(rec, side, i)})
    out.sort(key=lambda r: r["t"])
    return out


def support_series(rec):
    """COM lateral offset from the loaded foot, cut at every support switch."""
    fl, fr = np.asarray(rec["fn_l"], float), np.asarray(rec["fn_r"], float)
    dt = float(rec["dt_phys"])
    side = np.empty(len(fl), dtype=object)
    cur = "left" if fl[0] >= fr[0] else "right"
    for i in range(len(fl)):
        if max(fl[i], fr[i]) > FORCE_N:
            cur = "left" if fl[i] > fr[i] else "right"
        side[i] = cur
    outer = np.where(side == "left", 1.0, -1.0)
    foot = np.where(side == "left", rec["foot_left"][:, 1], rec["foot_right"][:, 1])
    off = (rec["com"][:, 1] - foot) * outer
    vel = np.full(len(off), np.nan)
    start = 0
    for i in range(1, len(side) + 1):
        if i == len(side) or side[i] != side[i - 1]:
            if i - start > 3:
                vel[start:i] = np.gradient(off[start:i], dt)
            start = i
    vel = sm(np.nan_to_num(vel), dt, 0.02)
    return {"side": side, "off": off, "vel": vel}


def cut(series, side):
    out = series.copy()
    out[side != np.roll(side, 1)] = np.nan
    return out


def reference_landings(ref_npz: Path, motion_path: str, checkpoint: str):
    """Where the *reference* puts its foot, relative to its own COM (kinematic).

    The reference has no measured load, so a "landing" is the moment the lower
    foot switches to the other side (with 20 mm of separation, so noise in the
    authored foot heights does not create steps).  This says nothing about
    weight transfer; it only answers whether the posterior landing seen in the
    replay is already in the target motion.
    """
    import mujoco

    from _env_builder import build_eval_bundle, env_model

    bundle = build_eval_bundle(checkpoint_path=checkpoint, motion_path=motion_path)
    model = env_model(bundle.env)
    data = mujoco.MjData(model)
    b_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_l")
    b_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_r")
    ref = np.load(ref_npz)
    qpos = np.asarray(ref["qpos"], float)
    out = []
    lower_prev = None
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        zl = float(data.xpos[b_l][2])
        zr = float(data.xpos[b_r][2])
        lower = "left" if zl < zr else "right"
        if abs(zl - zr) < 0.020:
            continue
        if lower_prev is not None and lower != lower_prev:
            side = lower
            com = np.asarray(data.subtree_com[1], float)
            foot = np.asarray(data.xpos[b_l if side == "left" else b_r], float)
            # heading from the pelvis (root body 1) x-axis
            xmat = np.asarray(data.xmat[1], float).reshape(3, 3)
            fwd = xmat[:, 0] / max(np.linalg.norm(xmat[:, 0]), 1e-9)
            lat = np.array([-fwd[1], fwd[0], 0.0])
            rel = foot - com
            sign = 1.0 if side == "left" else -1.0
            out.append({"side": side, "frame": int(i), "fa": float(rel @ fwd),
                        "out": sign * float(rel @ lat)})
        lower_prev = lower
    return out


def lateral_excursion(com, yaw_deg, fl, fr, t, t_max=T_WINDOW):
    """Peak lateral distance of the COM from the midpoint of the two feet.

    Frame-free with respect to touchdowns and independent of which foot carried
    load: it only says how far sideways the body travels inside its own base of
    support.  For the reference it is a kinematic quantity -- the authored
    motion's own COM/foot geometry -- not a balance measurement.
    """
    sel = t <= t_max
    yaw = np.radians(np.asarray(yaw_deg, float)[sel])
    lat = np.stack([-np.sin(yaw), np.cos(yaw)], axis=1)
    mid = 0.5 * (np.asarray(fl, float)[sel][:, :2] + np.asarray(fr, float)[sel][:, :2])
    rel = np.asarray(com, float)[sel][:, :2] - mid
    off = np.einsum("ij,ij->i", rel, lat)
    return {"peak_m": float(np.abs(off).max()), "end_m": float(off[-1])}


def reference_geometry(ref_npz: Path, motion_path: str, checkpoint: str):
    import mujoco

    from _env_builder import build_eval_bundle, env_model

    bundle = build_eval_bundle(checkpoint_path=checkpoint, motion_path=motion_path)
    model = env_model(bundle.env)
    data = mujoco.MjData(model)
    b_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_l")
    b_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_r")
    ref = np.load(ref_npz)
    qpos = np.asarray(ref["qpos"], float)
    com, fl, fr, yaw = [], [], [], []
    for q in qpos:
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        com.append(np.asarray(data.subtree_com[1], float).copy())
        fl.append(np.asarray(data.xpos[b_l], float).copy())
        fr.append(np.asarray(data.xpos[b_r], float).copy())
        xmat = np.asarray(data.xmat[1], float).reshape(3, 3)
        yaw.append(np.degrees(np.arctan2(xmat[1, 0], xmat[0, 0])))
    t = np.arange(len(qpos)) * 0.01
    return np.array(com), np.array(yaw), np.array(fl), np.array(fr), t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_root", default="runs/foot_slip_diag_base")
    ap.add_argument("--knee_root", default="runs/foot_slip_diag")
    ap.add_argument("--table", default="reports/step_transfer.csv")
    ap.add_argument("--summary", default="reports/step_transfer_summary.csv")
    ap.add_argument("--figure_dir", default="reports/figures")
    ap.add_argument("--ref_npz", default=str(Path.home() / ".musclemimic/caches/AMASS/"
                                             "MyoFullBody/gmr/Stroke50/TVC03/BWA6_knee80.npz"))
    ap.add_argument("--motion_path", default="Stroke50/TVC03/BWA6_knee80")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    args = ap.parse_args()

    seeds = list(PAIR_SEEDS + CONTROL_SEEDS)
    rows, crit, cache = [], [], {}
    for seed in seeds:
        recs = {"BWA6": load(Path(args.base_root), "frozen", seed),
                "knee80": load(Path(args.knee_root), "frozen", seed)}
        cache[seed] = recs
        hos = {}
        for name, rec in recs.items():
            hs = [metrics(rec, L) for L in all_landings(rec)]
            hos[name] = hs
            for k, r in enumerate(hs):
                rows.append({"seed": seed, "arm": name, "idx": k,
                             "t_end_s": round(float(rec["t"][-1]), 2), **r})
        t_end = float(recs["knee80"]["t"][-1])
        cand = [r for r in hos["knee80"] if r["t_touch"] <= t_end + 0.05]
        if not cand:
            continue
        c_knee = cand[-1]
        c_base = (min(hos["BWA6"], key=lambda r: abs(r["t_touch"] - c_knee["t_touch"]))
                  if hos["BWA6"] else None)
        for name, c in (("BWA6", c_base), ("knee80", c_knee)):
            crit.append({"seed": seed, "arm": name, "found": c is not None, **(c or {})})

    for path, data in ((Path(args.table), rows), (Path(args.summary), crit)):
        path.parent.mkdir(parents=True, exist_ok=True)
        head = ["seed", "arm", "idx", "found"]
        keys = head + sorted({k for r in data for k in r} - set(head))
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(data)
        print(f"[wrote] {path}")

    print(f"\n{'seed':>4} {'arm':>7} {'side':>5} {'touch':>6} {'fn_oth@td':>9} "
          f"{'sh@50':>6} {'rel':>5} {'fn_in@rel':>9} {'tot_min':>8} {'com→150':>8} "
          f"{'drift':>7} {'land_out':>8}")
    for r in crit:
        if not r["found"]:
            print(f"{r['seed']:>4} {r['arm']:>7}  (no touchdown)")
            continue
        rel_ = r["t_release_out_s"]
        print(f"{r['seed']:>4} {r['arm']:>7} {r['side']:>5} {r['t_touch']:6.2f} "
              f"{r['fn_other_at_touch_n']:9.0f} {r['share_in_at_050ms']:6.2f} "
              f"{rel_:5.2f} {r['fn_in_at_release_n']:9.0f} "
              f"{r['total_force_min_150ms_n']:8.0f} {r['com_out_at_150ms_m']:+8.3f} "
              f"{r['com_out_drift_m_s']:+7.2f} {r['land_out_m']:+8.3f}")

    print("\n跌倒前（t_touch < 1.7 s）每个真实落地的中位数：")
    print(f"{'arm':>7} {'n':>3} {'sh@50':>6} {'sh@150':>7} {'rel_s':>6} {'fn_in@rel':>9} "
          f"{'early_rel':>9} {'tot_min':>8} {'drift':>7} {'land_out':>9}")
    for arm in ("BWA6", "knee80"):
        sub = [r for r in rows if r["arm"] == arm and r["t_touch"] < 1.7]
        if not sub:
            continue

        def med(k):
            vals = [r[k] for r in sub if r[k] is not None and np.isfinite(r[k])]
            return float(np.median(vals)) if vals else float("nan")

        early = sum(1 for r in sub if r["released_before_catch"])
        print(f"{arm:>7} {len(sub):3d} {med('share_in_at_050ms'):6.2f} "
              f"{med('share_in_at_150ms'):7.2f} {med('t_release_out_s'):6.2f} "
              f"{med('fn_in_at_release_n'):9.0f} {early:6d}/{len(sub):<2d} "
              f"{med('total_force_min_150ms_n'):8.0f} {med('com_out_drift_m_s'):+7.2f} "
              f"{med('land_out_m'):+9.3f}")

    print("\n分时段：每个真实落地的中位数（前后正=落在质心前方）")
    print(f"{'窗口':>12} {'arm':>7} {'n':>3} {'land_fa':>8} {'land_out':>9} {'落后于质心':>10} "
          f"{'share@50':>9} {'总支撑力min':>11}")
    for lo, hi in ((0.0, 0.8), (0.8, 1.7)):
        for arm in ("BWA6", "knee80"):
            sub = [r for r in rows if r["arm"] == arm and lo <= r["t_touch"] < hi]
            if not sub:
                continue
            behind = sum(1 for r in sub if r["land_fa_m"] < 0)
            print(f"{f'{lo:.1f}-{hi:.1f}s':>12} {arm:>7} {len(sub):3d} "
                  f"{np.median([r['land_fa_m'] for r in sub]):+8.3f} "
                  f"{np.median([r['land_out_m'] for r in sub]):+9.3f} "
                  f"{behind:6d}/{len(sub):<3d} "
                  f"{np.median([r['share_in_at_050ms'] for r in sub]):9.2f} "
                  f"{np.median([r['total_force_min_150ms_n'] for r in sub]):11.0f}")

    # per-seed medians of the pre-fall landings, the table the report quotes
    per = []
    for seed in seeds:
        row = {"seed": seed}
        for arm in ("BWA6", "knee80"):
            sub = [r for r in rows if r["seed"] == seed and r["arm"] == arm and r["t_touch"] < 1.7]
            if not sub:
                continue
            for k in ("land_fa_m", "land_out_m", "share_in_at_050ms", "share_in_at_150ms",
                      "t_release_out_s", "fn_in_at_release_n", "total_force_min_150ms_n",
                      "com_out_drift_m_s"):
                vals = [r[k] for r in sub if r[k] is not None and np.isfinite(r[k])]
                row[f"{k}_{arm}"] = round(float(np.median(vals)), 3) if vals else "NA"
            row[f"n_landings_{arm}"] = len(sub)
            row[f"behind_com_pct_{arm}"] = round(
                100.0 * sum(1 for r in sub if r["land_fa_m"] < 0) / len(sub), 0)
        per.append(row)
    ppath = Path(args.table).with_name("step_transfer_perseed.csv")
    with ppath.open("w", newline="") as fh:
        keys = sorted({k for r in per for k in r}, key=lambda k: (k != "seed", k))
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(per)
    print(f"[wrote] {ppath}")

    # Kept as a negative result: the reference's feet hover within ~15 mm of the
    # floor for most of the clip, so "the lower foot switched" locates only a
    # handful of instants and cannot be used as a touchdown detector.
    rl = reference_landings(Path(args.ref_npz), args.motion_path, args.checkpoint)
    if rl:
        fa = np.array([x["fa"] for x in rl])
        print(f"\n参考用'较低的脚换边'只能找到 {len(rl)} 次落地（6.76 s 内应有 20 次以上），"
              f"前后中位 {np.median(fa):+.3f} m —— 不可作为着地判据，仅记录")

    print("\n质心相对两足中点的横向偏移峰值（0–2.3 s，与着地判据无关）")
    rcom, ryaw, rfl, rfr, rt = reference_geometry(
        Path(args.ref_npz), args.motion_path, args.checkpoint)
    e = lateral_excursion(rcom, ryaw, rfl, rfr, rt)
    print(f"  参考（运动学）      peak {e['peak_m']:.3f} m  end {e['end_m']:+.3f} m")
    for arm in ("BWA6", "knee80"):
        pk = [lateral_excursion(cache[seed][arm]["com"], cache[seed][arm]["yaw_pelvis"],
                                cache[seed][arm]["foot_left"], cache[seed][arm]["foot_right"],
                                cache[seed][arm]["t"]) for seed in cache]
        print(f"  {arm:>6}（种子中位） peak {np.median([x['peak_m'] for x in pk]):.3f} m  "
              f"end {np.median([x['end_m'] for x in pk]):+.3f} m")

    plot_seeds(Path(args.figure_dir), cache, crit, (1, 2))
    plot_grid(Path(args.figure_dir), cache, crit, PAIR_SEEDS)
    return 0


def plot_seeds(figdir: Path, cache, crit, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    for seed in seeds:
        fig, axes = plt.subplots(3, 1, figsize=(12.5, 10.5),
                                 gridspec_kw={"height_ratios": [1.2, 1.0, 0.85]})
        notes = []
        for name, rec in cache[seed].items():
            c = COLOR[name]
            t = rec["t"]
            sup = support_series(rec)
            axes[0].plot(t, sm(rec["fn_l"], float(rec["dt_phys"]), 0.02), color=c, lw=1.4, ls="-")
            axes[0].plot(t, sm(rec["fn_r"], float(rec["dt_phys"]), 0.02), color=c, lw=1.4, ls=":")
            axes[1].plot(t, cut(sup["off"], sup["side"]), color=c, lw=1.8)
            axes[1].plot(t, cut(sup["vel"], sup["side"]), color=c, lw=0.9, alpha=0.55)
            lands = all_landings(rec)
            if lands:
                tl = np.array([L["t"] for L in lands])
                fa = np.array([L["fa"] for L in lands])
                ou = np.array([L["out"] for L in lands])
                for y, ls, mk in ((fa, "-", "o"), (ou, "--", "s")):
                    axes[2].plot(tl, y, ls=ls, marker=mk, ms=4.5 if mk == "o" else 3.5,
                                 color=c, lw=1.1, mfc="none" if name == "BWA6" else c,
                                 mec=c, alpha=0.9)
            for r in [x for x in crit if x["seed"] == seed and x["arm"] == name and x["found"]]:
                for ax in axes:
                    ax.axvline(r["t_touch"], color=c, ls="--", lw=1.0, alpha=0.75)
                    if np.isfinite(r["t_release_out_s"]):
                        ax.axvline(r["t_touch"] + r["t_release_out_s"], color=c, ls=":",
                                   lw=1.2, alpha=0.75)
                if np.isfinite(r["t_catch_s"]):        # starts carrying the body
                    axes[0].axvline(r["t_touch"] + r["t_catch_s"], color=c, ls="-.",
                                    lw=1.1, alpha=0.8)
                catch = (f"到 300 N 用时 {r['t_catch_s']:.2f}s"
                         if np.isfinite(r["t_catch_s"]) else "始终未到 300 N")
                notes.append(
                    f"{'BWA6' if name == 'BWA6' else 'knee80'} 最后落地 t={r['t_touch']:.2f}s："
                    f"{catch}，触地 50ms 后本脚 "
                    f"{100*r['share_in_at_050ms']:.0f}%，"
                    f"落点 前后 {r['land_fa_m']:+.2f} / 外侧 {r['land_out_m']:+.2f} m")
        if notes:
            axes[0].text(0.012, 0.04, "\n".join(notes), transform=axes[0].transAxes,
                         fontsize=8.5, va="bottom", color="0.15",
                         bbox=dict(fc="white", ec="0.6", alpha=0.9, pad=3))
        axes[0].set_ylim(0, 2750)
        axes[0].set_ylabel("足底竖直力 (N)\n实线=左足 点线=右足")
        axes[0].legend(["BWA6 左足", "BWA6 右足", "knee80 左足", "knee80 右足"],
                       fontsize=8, loc="upper right", ncol=2)
        axes[0].set_title(f"seed {seed}：同一种子、同一冻结策略，只换参考"
                          f"（虚线=新脚着地，点线=旧脚卸载）")
        axes[1].set_ylabel("质心相对承重足的外侧偏移 (m)\n粗=位置 细=速度 (m/s)")
        axes[1].axhline(0, color="0.5", lw=0.8)
        axes[1].axhline(0.10, color="0.75", lw=0.8, ls="--")
        axes[2].set_ylabel("落点相对质心 (m)\n实线圆=前后 虚线方=外侧\n空心=BWA6 实心=knee80")
        axes[2].axhline(0, color="0.5", lw=0.8)
        for ax in axes:
            ax.set_xlim(0, T_WINDOW)
            ax.grid(alpha=0.2)
        axes[2].set_xlabel("仿真时间 (s)")
        fig.tight_layout()
        out = figdir / f"step_transfer_seed{seed}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[wrote] {out}")


def plot_grid(figdir: Path, cache, crit, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ncol = (len(seeds) + 1) // 2
    fig, axes = plt.subplots(2, ncol, figsize=(3.6 * ncol, 6.4), sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for ax, seed in zip(axes.ravel(), seeds):
        for name, rec in cache[seed].items():
            sup = support_series(rec)
            ax.plot(rec["t"], cut(sup["off"], sup["side"]), color=COLOR[name], lw=1.4)
            for r in [x for x in crit if x["seed"] == seed and x["arm"] == name and x["found"]]:
                ax.axvline(r["t_touch"], color=COLOR[name], ls="--", lw=0.8, alpha=0.6)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axhline(0.10, color="0.75", lw=0.8, ls="--")
        ax.set_title(f"seed {seed}", fontsize=10)
        ax.set_xlim(0, T_WINDOW)
        ax.grid(alpha=0.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("质心相对承重足外侧偏移 (m)")
    for ax in axes[-1]:
        ax.set_xlabel("仿真时间 (s)")
    fig.suptitle("六个种子：质心相对承重足的横向偏移（蓝=BWA6 走完，红=knee80 跌倒）")
    fig.tight_layout()
    out = figdir / "step_transfer_grid.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[wrote] {out}")


if __name__ == "__main__":
    raise SystemExit(main())
