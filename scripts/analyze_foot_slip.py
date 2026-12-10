#!/usr/bin/env python3
"""Paired comparison of the foot-slip diagnosis: frozen vs finetuned.

Consumes ``runs/foot_slip_diag/{arm}_seed{seed}.npz`` (written by
``scripts/foot_slip_diagnostic.py``) and answers three questions per seed:

1. over the *common* surviving window, how much did each loaded foot slide?
2. did the sliding start before or after the body began to turn / drift?
3. did the foot pivot in place instead of translating?

It also writes the per-seed paired CSV and the two synchronised figures
(seed 0 and seed 1).

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/analyze_foot_slip.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FORCE_N = 20.0
SEEDS = tuple(range(8))
ARMS = ("frozen", "finetuned")
COLOR = {"frozen": "#1f77b4", "finetuned": "#d62728"}
LABEL = {"frozen": "冻结", "finetuned": "微调"}
FALL_S = {0: 6.75, 1: 2.10, 2: 2.08, 3: 1.94, 4: 2.26, 5: 6.75, 6: 1.86, 7: 2.05}


def load(root: Path, arm: str, seed: int) -> dict:
    d = np.load(root / f"{arm}_seed{seed}.npz")
    out = {k: d[k] for k in d.files if k != "intervals_json"}
    out["intervals"] = json.loads(str(d["intervals_json"]))
    return out


def window_slip(rec, side, t0, t1):
    """∫v_slip dt over [t0, t1] and the loaded time in that window."""
    t = rec["t"]
    sel = (t >= t0) & (t <= t1)
    dt = float(rec["dt_phys"])
    fn = rec[f"fn_{side[0]}"][sel]
    v = rec[f"v_{side[0]}"][sel]
    loaded = fn > FORCE_N
    return {
        "slip_cm": float(v[loaded].sum() * dt * 100.0),
        "loaded_s": float(loaded.sum() * dt),
        "v_med_cm_s": float(np.median(v[loaded]) * 100.0) if loaded.any() else 0.0,
        "v_p95_cm_s": float(np.percentile(v[loaded], 95) * 100.0) if loaded.any() else 0.0,
    }


def window_pivot(rec, side, t0, t1):
    """How much the loaded foot rotated about the vertical while loaded."""
    t = rec["t"]
    sel = (t >= t0) & (t <= t1)
    dt = float(rec["dt_phys"])
    fn = rec[f"fn_{side[0]}"][sel]
    yaw = rec[f"yaw_foot_{side}"][sel]
    loaded = fn > FORCE_N
    dyaw = np.diff(yaw, prepend=yaw[0])
    return {
        "pivot_deg": float(np.abs(dyaw[loaded]).sum()),
        "net_deg": float(yaw[-1] - yaw[0]) if len(yaw) else 0.0,
        "load_runs": int(np.sum(loaded[1:] & ~loaded[:-1]) + (1 if loaded[:1].any() else 0)),
        "loaded_s": float(loaded.sum() * dt),
    }


def first_stance_after(rec, side, t_min=0.3):
    """First stance interval that starts after the initial double support."""
    for iv in rec["intervals"][side]:
        if iv["t0"] >= t_min:
            return iv
    return None


def sustained_onset(t, x, thresh, hold_s):
    """First time where x stays above thresh for hold_s (2 ms grid)."""
    n = int(round(hold_s / (t[1] - t[0])))
    above = x > thresh
    if len(above) < n:
        return None
    c = np.convolve(above.astype(int), np.ones(n, int), mode="valid")
    idx = np.flatnonzero(c == n)
    return float(t[idx[0]]) if len(idx) else None


def yaw_rate(t, yaw_deg):
    w = max(1, int(round(0.05 / (t[1] - t[0]))))     # 50 ms window
    y = np.convolve(yaw_deg, np.ones(w) / w, mode="same")
    return np.gradient(y, t)


def ordering(rec):
    t = rec["t"]
    dt = float(rec["dt_phys"])
    slip = np.maximum(rec["v_l"], rec["v_r"]) * 100.0
    loaded = np.maximum(rec["fn_l"], rec["fn_r"]) > FORCE_N
    slip = np.where(loaded, slip, 0.0)
    rate = np.abs(yaw_rate(t, rec["yaw_pelvis"]))
    root = rec["root"]
    lat = root[:, 1] - root[0, 1]
    fwd = root[:, 0] - root[0, 0]
    return {
        "slip_onset_s": sustained_onset(t, slip, 15.0, 0.05),
        "yaw_onset_s": sustained_onset(t, rate, 60.0, 0.05),
        "lateral_01_s": sustained_onset(t, np.abs(lat), 0.10, 0.05),
        "lateral_02_s": sustained_onset(t, np.abs(lat), 0.20, 0.05),
        "slip_peak_cm_s": float(slip.max()) if len(slip) else 0.0,
        "yaw_rate_peak_dps": float(rate.max()) if len(rate) else 0.0,
        "net_lateral_m": float(lat[-1]),
        "net_forward_m": float(fwd[-1]),
    }


def slip_modes(rec, side, t0, t1):
    """Split the accumulated slip by speed: impact transient / skating / creep.

    A touchdown impact enters this metric as a very short, very fast tangential
    excursion of the contact points.  Lumping that together with slow skating
    would make "slippery" mean two different things at once.
    """
    t = rec["t"]
    sel = (t >= t0) & (t <= t1)
    dt = float(rec["dt_phys"])
    fn = rec[f"fn_{side[0]}"][sel]
    v = rec[f"v_{side[0]}"][sel] * 100.0
    ld = fn > FORCE_N
    v = v[ld]
    out = {}
    for tag, m in (("impact", v > 50.0), ("skate", (v > 5.0) & (v <= 50.0)),
                   ("creep", v <= 5.0)):
        out[f"slip_{tag}_cm"] = float(v[m].sum() * dt)
    out["load_events"] = int(np.sum(ld[1:] & ~ld[:-1]) + (1 if ld[:1].any() else 0))
    out["loaded_s"] = float(ld.sum() * dt)
    out["mean_run_s"] = out["loaded_s"] / out["load_events"] if out["load_events"] else 0.0
    return out


def arm_divergence(recs):
    """When does the finetuned arm first differ from the frozen one?

    The point of this is to order the symptoms: the position/heading difference
    and the accumulated-slip difference are compared on the same clock, so the
    earlier one is the better candidate for a cause.
    """
    t_end = min(float(recs[a]["t"][-1]) for a in ARMS)
    t = np.arange(0.02, t_end, 0.002)
    lat = {a: np.interp(t, recs[a]["t"], recs[a]["root"][:, 1] - recs[a]["root"][0, 1])
           for a in ARMS}
    yaw = {a: np.interp(t, recs[a]["t"], recs[a]["yaw_pelvis"]) for a in ARMS}
    slip = {}
    for side in ("left", "right"):
        cum = {}
        for a in ARMS:
            r = recs[a]
            v = np.where(r[f"fn_{side[0]}"] > FORCE_N, r[f"v_{side[0]}"], 0.0) * 100.0
            cum[a] = np.interp(t, r["t"], np.cumsum(v) * float(r["dt_phys"]))
        slip[side] = {a: cum[a] for a in ARMS}

    def first(t_axis, x):
        idx = np.flatnonzero(x)
        return float(t_axis[idx[0]]) if len(idx) else None

    out = {
        "t_end_s": round(t_end, 2),
        "d_lat_end_m": round(float(lat["finetuned"][-1] - lat["frozen"][-1]), 3),
        "sep_lat_s": first(t, np.abs(lat["finetuned"] - lat["frozen"]) > 0.05),
        "sep_yaw_s": first(t, np.abs(yaw["finetuned"] - yaw["frozen"]) > 5.0),
    }
    for side in ("left", "right"):
        out[f"sep_slip_{side}_s"] = first(
            t, np.abs(slip[side]["finetuned"] - slip[side]["frozen"]) > 5.0)
    return out


def build_rows(root: Path):
    rows = []
    for seed in SEEDS:
        recs = {arm: load(root, arm, seed) for arm in ARMS}
        t_common = min(float(recs[a]["t"][-1]) for a in ARMS)
        for arm in ARMS:
            rec = recs[arm]
            for side in ("left", "right"):
                w = window_slip(rec, side, 0.0, t_common)
                w_early = window_slip(rec, side, 0.0, min(1.3, t_common))
                w_late = window_slip(rec, side, 1.3, t_common)
                p_all = window_pivot(rec, side, 0.0, t_common)
                p_early = window_pivot(rec, side, 0.0, min(1.3, t_common))
                p_late = window_pivot(rec, side, 1.3, t_common)
                fs = first_stance_after(rec, side)
                rows.append({
                    "seed": seed, "arm": arm, "side": side,
                    "t_common_s": round(t_common, 3),
                    "slip_cm_common": round(w["slip_cm"], 2),
                    "loaded_s_common": round(w["loaded_s"], 3),
                    "slip_rate_cm_s": round(w["slip_cm"] / w["loaded_s"], 2)
                    if w["loaded_s"] > 0 else float("nan"),
                    "v_med_cm_s": round(w["v_med_cm_s"], 2),
                    "v_p95_cm_s": round(w["v_p95_cm_s"], 1),
                    "slip_cm_0_1p3": round(w_early["slip_cm"], 2),
                    "slip_cm_1p3_end": round(w_late["slip_cm"], 2),
                    "pivot_deg_common": round(p_all["pivot_deg"], 1),
                    "pivot_deg_0_1p3": round(p_early["pivot_deg"], 1),
                    "pivot_deg_1p3_end": round(p_late["pivot_deg"], 1),
                    "pivot_net_deg": round(p_all["net_deg"], 1),
                    "load_runs_common": p_all["load_runs"],
                    "load_runs_0_1p3": p_early["load_runs"],
                    "stance1_t0": round(fs["t0"], 2) if fs else float("nan"),
                    "stance1_dur_s": round(fs["dur_s"], 2) if fs else float("nan"),
                    "stance1_slip_cm": round(fs["slip_cm"], 2) if fs else float("nan"),
                    "stance1_slip_rate_cm_s": round(fs["slip_mean_cm_s"], 2)
                    if fs else float("nan"),
                    "stance1_foot_yaw_deg": round(fs["foot_yaw_deg"], 1) if fs else float("nan"),
                    "stance1_pelvis_yaw_deg": round(fs["pelvis_yaw_deg"], 1) if fs else float("nan"),
                    "stance1_land_lat_m": round(fs["land_lateral_m"], 3) if fs else float("nan"),
                })
    return rows


def plot(seed: int, root: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    recs = {arm: load(root, arm, seed) for arm in ARMS}
    fig, axes = plt.subplots(4, 1, figsize=(13.5, 11.0), sharex=True,
                             gridspec_kw={"height_ratios": [1.0, 1.0, 0.9, 0.9]})

    for arm in ARMS:
        rec = recs[arm]
        t = rec["t"]
        c = COLOR[arm]
        axes[0].plot(t, rec["fn_l"], color=c, lw=1.3, ls="-", label=f"{LABEL[arm]} 左足")
        axes[0].plot(t, rec["fn_r"], color=c, lw=1.3, ls=":", label=f"{LABEL[arm]} 右足")
        # 20 ms moving average: the 2 ms trace is dominated by impact spikes
        w = 10
        k = np.ones(w) / w
        for side, ls in (("left", "-"), ("right", ":")):
            v = rec[f"v_{side[0]}"] * 100.0
            v = np.where(rec[f"fn_{side[0]}"] > FORCE_N, v, np.nan)
            filled = np.where(np.isnan(v), 0.0, v)
            sm = np.convolve(filled, k, mode="same")
            sm = np.where(np.isnan(v) | ~np.isfinite(v), np.nan, sm)
            axes[1].plot(t, np.where(rec[f"fn_{side[0]}"] > FORCE_N, sm, np.nan),
                         color=c, lw=1.2, ls=ls)
        yaw_p = rec["yaw_pelvis"] - rec["yaw_pelvis"][0]
        axes[2].plot(t, yaw_p, color=c, lw=2.2)
        for side, ls in (("left", "-"), ("right", ":")):
            y = rec[f"yaw_foot_{side}"] - rec[f"yaw_foot_{side}"][0]
            axes[2].plot(t, np.where(rec[f"fn_{side[0]}"] > FORCE_N, y, np.nan),
                         color=c, lw=1.0, ls=ls, alpha=0.8)
        lat = rec["root"][:, 1] - rec["root"][0, 1]
        axes[3].plot(t, lat, color=c, lw=1.6)
        for iv in rec["intervals"]["left"]:
            if not iv["truncated"]:
                axes[1].axvspan(iv["t0"], iv["t1"], color=c, alpha=0.06, lw=0)

    for ax in axes[:3]:
        ax.axhline(0, color="0.6", lw=0.7)
    axes[0].set_ylabel("足底竖直力 (N)")
    axes[0].legend(fontsize=8, ncol=4, loc="upper right")
    axes[1].set_ylabel("承重脚滑速 (cm/s，20 ms 平滑)")
    axes[1].set_yscale("symlog", linthresh=5)
    axes[2].set_ylabel("相对起始的航向角 (deg)\n粗=骨盆 细=承重脚")
    axes[3].set_ylabel("横向位移 (m)")
    axes[3].set_xlabel("仿真时间 (s)；实线=左足，点线=右足；阴影=左足完整承重期")
    for arm in ARMS:
        t_end = float(recs[arm]["t"][-1])
        for ax in axes:
            ax.axvline(t_end, color=COLOR[arm], ls="--", lw=1.0, alpha=0.7)
    axes[0].set_title(f"seed {seed}：冻结（蓝）对微调（红），虚线=该臂结束时刻 "
                      f"（{recs['frozen']['t'][-1]:.2f} s / {recs['finetuned']['t'][-1]:.2f} s）")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[wrote] {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/foot_slip_diag")
    ap.add_argument("--table", default="reports/foot_slip_paired.csv")
    ap.add_argument("--figure_dir", default="reports/figures")
    args = ap.parse_args()
    root = Path(args.root)

    rows = build_rows(root)
    tpath = Path(args.table)
    tpath.parent.mkdir(parents=True, exist_ok=True)
    with tpath.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[wrote] {tpath}")

    modes = []
    for seed in SEEDS:
        recs = {arm: load(root, arm, seed) for arm in ARMS}
        t_common = min(float(recs[a]["t"][-1]) for a in ARMS)
        for arm in ARMS:
            for side in ("left", "right"):
                m = slip_modes(recs[arm], side, 0.0, t_common)
                modes.append({"seed": seed, "arm": arm, "side": side,
                              "t_window_s": round(t_common, 3),
                              **{k: round(v, 2) for k, v in m.items()}})
    mpath = Path(args.table).with_name("foot_slip_modes.csv")
    with mpath.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(modes[0]))
        w.writeheader()
        w.writerows(modes)
    print(f"[wrote] {mpath}")

    div = {}
    print()
    print(f"{'seed':>4} {'sep_lat':>8} {'sep_yaw':>8} {'sep_slipL':>10} {'sep_slipR':>10} {'d_lat_end':>10}")
    for seed in SEEDS:
        recs = {arm: load(root, arm, seed) for arm in ARMS}
        d = arm_divergence(recs)
        div[f"seed{seed}"] = d

        def fmt(v):
            return f"{v:8.2f}" if isinstance(v, float) else "       -"

        print(f"{seed:>4} {fmt(d['sep_lat_s'])} {fmt(d['sep_yaw_s'])} "
              f"{fmt(d['sep_slip_left_s'])} {fmt(d['sep_slip_right_s'])} "
              f"{d['d_lat_end_m']:10.2f}")
    (Path(args.figure_dir).parent / "foot_slip_diag_separation.json").write_text(
        json.dumps(div, indent=1, ensure_ascii=False))

    orders = {}
    print(f"{'seed':>4} {'arm':>9} {'slip_onset':>10} {'yaw_onset':>10} "
          f"{'lat0.1':>7} {'lat0.2':>7} {'lat_end':>8} {'fwd_end':>8}")
    for seed in SEEDS:
        for arm in ARMS:
            o = ordering(load(root, arm, seed))
            orders[f"{arm}_seed{seed}"] = o

            def fmt(v):
                return f"{v:8.2f}" if isinstance(v, float) else "      - "

            print(f"{seed:>4} {LABEL[arm]:>9} {fmt(o['slip_onset_s'])} {fmt(o['yaw_onset_s'])} "
                  f"{fmt(o['lateral_01_s'])} {fmt(o['lateral_02_s'])} "
                  f"{o['net_lateral_m']:8.2f} {o['net_forward_m']:8.2f}")
    (Path(args.figure_dir).parent / "foot_slip_diag_order.json").write_text(
        json.dumps(orders, indent=1, ensure_ascii=False))

    for seed in (0, 1):
        plot(seed, root, Path(args.figure_dir) / f"foot_slip_seed{seed}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
