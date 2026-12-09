#!/usr/bin/env python3
"""Right-knee stance-phase comparison across patient / GMR reference / playback.

One trial (TVC03/BWA6), three representations of the same walking, each cut with
its **own** right-foot heel-strike and toe-off events:

    patient     C3D RKneeAngles[0]        contact: min(RHEE,RTOE) height band
    reference   GMR qpos knee_angle_r     contact: foot horizontal speed + merge
    playback    frozen-policy qpos        contact: recorded foot force > 20 N

Two views of the same data are written:

    raw         absolute angles; each layer's own zero and per-cycle mean marked,
                because the lab channel and the model hinge do not share a zero
    detrended   every cycle minus its own mean, so only the waveform is compared

and one table: right-knee ROM, how much the knee extends inside stance, and when
the most-extended instant happens.

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \
        scripts/right_knee_stance_layers.py --key Stroke50/TVC03/BWA6 \
        --c3d artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d \
        --playback runs/right_knee_ab/frozen/stochastic/stochastic_seed{0,1,2}.npz
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from knee_phase_alignment import STANCE_SPEED_M_S, from_qpos
from playback_contact_audit import FORCE_N, MERGE_GAP_S, MIN_STANCE_S, episodes

CONTACT_BAND_M = 0.015      # marker / site height band above the trial minimum
CYCLE_MIN_S, CYCLE_MAX_S = 0.8, 2.5
N_GRID = 101


# ---------------------------------------------------------------------------
# loaders: every layer keeps its own contact signal, and says which one it used
# ---------------------------------------------------------------------------
def load_patient(c3d_path: str) -> dict:
    import ezc3d

    c = ezc3d.c3d(c3d_path)
    labels = [str(l).strip() for l in c["parameters"]["POINT"]["LABELS"]["value"]]
    pts = c["data"]["points"]
    idx = {l: i for i, l in enumerate(labels)}
    fps = float(c["parameters"]["POINT"]["RATE"]["value"][0])

    low = np.minimum(pts[2, idx["RHEE"]], pts[2, idx["RTOE"]]).astype(float)
    height_mask = low < low.min() + CONTACT_BAND_M * 1000.0
    # cross-check only: the speed rule needs the same merge as the MuJoCo layers
    heel_xy = pts[:2, idx["RHEE"]].T / 1000.0
    speed = np.linalg.norm(np.gradient(heel_xy, axis=0), axis=1) * fps
    speed_mask = np.convolve(speed, np.ones(5) / 5, mode="same") < STANCE_SPEED_M_S

    return {
        "name": "patient",
        "right_grounded_fraction": round(float(np.mean(height_mask)), 3),
        "label": "患者 C3D",
        "fps": fps,
        "knee": pts[0, idx["RKneeAngles"]].astype(float),
        "contact": _merge(height_mask, fps),
        "_alt_contact": _merge(speed_mask, fps),
        "contact_rule": f"min(RHEE,RTOE) height < min + {CONTACT_BAND_M*1000:.0f} mm",
        "zero_note": "实验室 PiG 膝关节通道，0° 是该模型的屈伸零位（负值=过伸）",
    }


def load_qpos_layer(npz_path: str, name: str, label: str, joint_ref: str | None) -> dict:
    if joint_ref is None:
        d = from_qpos(npz_path)
    else:
        ref = np.load(joint_ref)
        d = from_qpos(npz_path, joint_names=ref["joint_names"], jnt_type=ref["jnt_type"])

    fps = float(d["fps"])
    force_key_present = False
    npz = np.load(npz_path)
    if "contact_right_force" in npz:
        force_key_present = True
        loaded = np.asarray(npz["contact_right_force"], float) > FORCE_N
        contact = _merge(loaded, fps)
        rule = f"记录的足地接触力 > {FORCE_N:.0f} N（间隔 < {MERGE_GAP_S} s 合并，短于 {MIN_STANCE_S} s 丢弃）"
    else:
        heel_xy = d["right"]["foot_xy"]
        speed = np.linalg.norm(np.gradient(heel_xy, axis=0), axis=1) * fps
        contact = _merge(np.convolve(speed, np.ones(5) / 5, mode="same") < STANCE_SPEED_M_S, fps)
        rule = f"足端水平速度 < {STANCE_SPEED_M_S} m/s（同样的合并规则）"

    # cross-check only: does a pure height band agree with the rule actually used?
    low = d["right"]["foot_heights"].min(axis=1)
    height_contact = _merge(low < low.min() + CONTACT_BAND_M, fps)

    # How often is *any* foot within the contact band of the ground? The floor is
    # taken as the 2 % percentile of the lowest foot site, which is robust to a
    # single scrape frame. A reference that was not ground-offset can sit well
    # below 1 here, which means "stance" there is kinematic, not loaded.
    all_feet = d["site_heights"].min(axis=1)
    floor = float(np.percentile(all_feet, 2))
    grounded = float(np.mean(all_feet < floor + CONTACT_BAND_M))
    right_grounded = float(np.mean(low < floor + CONTACT_BAND_M))
    clearance = float(np.median(all_feet) - floor)

    return {
        "name": name,
        "label": label,
        "fps": fps,
        "knee": d["right"]["knee"],
        "contact": contact,
        "_alt_contact": height_contact,
        "contact_rule": rule,
        "zero_note": "模型铰链 knee_angle_r，0 是该铰链的零位（不等于解剖完全伸直）",
        "_has_force": force_key_present,
        "grounded_fraction": round(grounded, 3),
        "right_grounded_fraction": round(right_grounded, 3),
        "median_lowest_foot_clearance_m": round(clearance, 4),
    }


def _merge(mask: np.ndarray, fps: float) -> np.ndarray:
    out = np.zeros(len(mask), bool)
    for a, b in episodes(np.asarray(mask, bool), 1.0 / fps, MERGE_GAP_S, MIN_STANCE_S):
        out[a : b + 1] = True
    return out


# ---------------------------------------------------------------------------
# cycle decomposition
# ---------------------------------------------------------------------------
def cycles_of(trace: dict) -> list[dict]:
    c = np.asarray(trace["contact"], bool)
    fps, knee = trace["fps"], np.asarray(trace["knee"], float)
    hs = np.flatnonzero(~c[:-1] & c[1:]) + 1
    to = np.flatnonzero(c[:-1] & ~c[1:]) + 1
    out = []
    for a, b in zip(hs[:-1], hs[1:]):
        if not (CYCLE_MIN_S <= (b - a) / fps <= CYCLE_MAX_S):
            continue
        toes = to[(to > a) & (to < b)]
        if not len(toes):
            continue
        toe = int(toes[0])
        seg = knee[a:b]
        stance_frac = (toe - a) / (b - a)
        stance_seg = knee[a:toe]
        u_grid = np.linspace(0.0, 1.0, N_GRID)
        out.append({
            "hs_s": a / fps,
            "toe_off_s": toe / fps,
            "cycle_s": (b - a) / fps,
            "stance_s": (toe - a) / fps,
            "stance_frac": float(stance_frac),
            "cycle_mean_deg": float(seg.mean()),
            "rom_cycle_deg": float(seg.max() - seg.min()),
            "stance_range_deg": float(stance_seg.max() - stance_seg.min()),
            # "most extended" = smallest flexion angle inside stance
            "stance_min_deg": float(stance_seg.min()),
            "stance_min_at_s": float(np.argmin(stance_seg) / fps),
            "stance_min_at_frac": float(np.argmin(stance_seg) / max(toe - a - 1, 1)),
            "waveform": np.interp(u_grid, np.linspace(0, 1, b - a), seg),
            "stance_frac_of_cycle": float(stance_frac),
        })
    return out


def summarise(trace: dict, cycles: list[dict]) -> dict:
    knee = np.asarray(trace["knee"], float)
    w = np.stack([c["waveform"] for c in cycles]) if cycles else None
    detrended = np.stack([c["waveform"] - c["cycle_mean_deg"] for c in cycles]) if cycles else None
    rng = lambda key: (float(np.mean([c[key] for c in cycles])),
                       float(np.std([c[key] for c in cycles], ddof=0))) if cycles else (np.nan, np.nan)
    stance_range, stance_range_sd = rng("stance_range_deg")
    min_frac, min_frac_sd = rng("stance_min_at_frac")
    min_s, min_s_sd = rng("stance_min_at_s")
    return {
        "label": trace["label"],
        "contact_rule": trace["contact_rule"],
        "zero_note": trace["zero_note"],
        "grounded_fraction": trace.get("grounded_fraction"),
        "right_grounded_fraction": trace.get("right_grounded_fraction"),
        "median_lowest_foot_clearance_m": trace.get("median_lowest_foot_clearance_m"),
        "fps": trace["fps"],
        "frames": int(len(knee)),
        "knee_min_deg": float(knee.min()),
        "knee_max_deg": float(knee.max()),
        "rom_full_deg": float(knee.max() - knee.min()),
        "knee_mean_deg": float(knee.mean()),
        "n_cycles": len(cycles),
        "cycle_s_mean": float(np.mean([c["cycle_s"] for c in cycles])) if cycles else np.nan,
        "stance_s_mean": float(np.mean([c["stance_s"] for c in cycles])) if cycles else np.nan,
        "stance_frac_mean": float(np.mean([c["stance_frac"] for c in cycles])) if cycles else np.nan,
        "stance_range_deg_mean": stance_range,
        "stance_range_deg_sd": stance_range_sd,
        "stance_range_per_cycle": [round(c["stance_range_deg"], 2) for c in cycles],
        "stance_min_phase_frac_mean": min_frac,
        "stance_min_phase_frac_sd": min_frac_sd,
        "stance_min_after_hs_s_mean": min_s,
        "stance_min_after_hs_s_sd": min_s_sd,
        "heel_strikes_s": [round(c["hs_s"], 3) for c in cycles],
        "toe_offs_s": [round(c["toe_off_s"], 3) for c in cycles],
        "waveform_mean": w.mean(axis=0).tolist() if w is not None else None,
        "waveform_sd": w.std(axis=0).tolist() if w is not None else None,
        "waveform_min": w.min(axis=0).tolist() if w is not None else None,
        "waveform_max": w.max(axis=0).tolist() if w is not None else None,
        "detrended_mean": detrended.mean(axis=0).tolist() if detrended is not None else None,
        "detrended_sd": detrended.std(axis=0).tolist() if detrended is not None else None,
        "detrended_min": detrended.min(axis=0).tolist() if detrended is not None else None,
        "detrended_max": detrended.max(axis=0).tolist() if detrended is not None else None,
    }


def contact_agreement(a: np.ndarray, b: np.ndarray) -> float:
    """Frame-wise agreement of two contact masks (1.0 = identical)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n = min(len(a), len(b))
    return float(np.mean(a[:n] == b[:n]))


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="Stroke50/TVC03/BWA6")
    ap.add_argument("--c3d", default="artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d")
    ap.add_argument("--playback", nargs="+", default=[
        f"runs/right_knee_ab/frozen/stochastic/stochastic_seed{s}.npz" for s in range(3)])
    ap.add_argument("--out_dir", default="runs/right_knee_layers")
    ap.add_argument("--figure_dir", default="reports/figures")
    ap.add_argument("--table", default="reports/right_knee_layers.csv")
    args = ap.parse_args()

    cache = Path.home() / f".musclemimic/caches/AMASS/MyoFullBody/gmr/{args.key}.npz"
    if not cache.exists():
        raise SystemExit(f"retargeted reference not found: {cache}")

    traces = [load_patient(args.c3d),
              load_qpos_layer(str(cache), "reference", "GMR 参考", None)]
    for i, p in enumerate(args.playback):
        traces.append(load_qpos_layer(p, f"playback{i}", f"冻结回放 seed{i}", str(cache)))

    # Pool the playback seeds into one layer for the figure, keep per-seed numbers.
    layers, per_seed, wave_stacks = [], [], []
    play, play_cycles = [], []
    for t in traces:
        cyc = cycles_of(t)
        s = summarise(t, cyc)
        s["contact_agreement_with_alt_rule"] = round(
            contact_agreement(t["contact"], t["_alt_contact"]), 3)
        stack = np.stack([c["waveform"] - c["cycle_mean_deg"] for c in cyc]) if cyc else None
        if t["name"].startswith("playback"):
            per_seed.append(s)
            play.append(t)
            play_cycles.extend(cyc)
        else:
            layers.append(s)
            wave_stacks.append(stack)

    if play:
        synthetic = dict(play[0])
        synthetic["knee"] = np.concatenate([np.asarray(t["knee"], float) for t in play])
        pooled = summarise(synthetic, play_cycles)
        pooled["label"] = f"冻结回放（{len(play)} 个种子合并）"
        pooled["contact_rule"] = play[0]["contact_rule"]
        pooled["contact_agreement_with_alt_rule"] = round(
            float(np.mean([contact_agreement(t["contact"], t["_alt_contact"]) for t in play])), 3)
        pooled["per_seed"] = [
            {"seed": int(Path(p).stem.split("seed")[-1]),
             "rom_full_deg": ps["rom_full_deg"],
             "stance_range_deg_mean": ps["stance_range_deg_mean"],
             "stance_min_after_hs_s_mean": ps["stance_min_after_hs_s_mean"]}
            for p, ps in zip(args.playback, per_seed)
        ]
        layers.append(pooled)
        wave_stacks.append(np.stack([c["waveform"] - c["cycle_mean_deg"] for c in play_cycles]))

    # The three layers do not agree on how long stance lasts (each rule reads a
    # different signal), so the event-locked excursion above is not directly
    # comparable. Cross-check: the same excursion over the part of the cycle that
    # *every* layer calls stance, i.e. up to the smallest measured stance fraction.
    # Waveform agreement with the patient, allowing a phase shift: the clinical
    # question is "same shape?" not "same clock?", and the three layers do not
    # even agree on when stance ends.
    ref_wave = np.asarray(layers[0]["detrended_mean"], float)
    for s in layers[1:]:
        w = np.asarray(s["detrended_mean"], float)
        best = (-2.0, 0)
        for lag in range(-(N_GRID // 2), N_GRID // 2):
            r = float(np.corrcoef(ref_wave, np.roll(w, lag))[0, 1])
            if r > best[0]:
                best = (r, lag)
        s["waveform_corr_vs_patient"] = round(best[0], 3)
        s["waveform_best_lag_frac"] = round(best[1] / float(N_GRID - 1), 3)

    common = float(min(s["stance_frac_mean"] for s in layers))
    u = np.linspace(0.0, 1.0, N_GRID)
    inside = u <= common
    for s, stack in zip(layers, wave_stacks):
        per = stack[:, inside]
        s["common_stance_frac"] = round(common, 3)
        s["common_stance_range_deg"] = round(float(np.mean(per.max(axis=1) - per.min(axis=1))), 2)

    report = {"key": args.key, "c3d": args.c3d, "playback": args.playback,
              "contact_band_m": CONTACT_BAND_M, "layers": layers,
              "per_seed_playback": per_seed, "playback_seeds": args.playback}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "layers.json").write_text(json.dumps(report, indent=2))

    # table
    rows = []
    for s in layers:
        rows.append({
            "layer": s["label"],
            "cycles": s["n_cycles"],
            "rom_full_deg": round(s["rom_full_deg"], 2),
            "stance_range_deg": round(s["stance_range_deg_mean"], 2),
            "stance_range_sd": round(s["stance_range_deg_sd"], 2),
            "most_extended_at_s_after_hs": round(s["stance_min_after_hs_s_mean"], 3),
            "most_extended_at_frac_of_stance": round(s["stance_min_phase_frac_mean"], 3),
            "stance_s": round(s["stance_s_mean"], 3),
            "cycle_s": round(s["cycle_s_mean"], 3),
            "stance_fraction": round(s["stance_frac_mean"], 3),
            "common_stance_range_deg": s.get("common_stance_range_deg"),
            "waveform_corr_vs_patient": s.get("waveform_corr_vs_patient"),
            "waveform_best_lag_frac": s.get("waveform_best_lag_frac"),
            "grounded_fraction": s.get("grounded_fraction"),
            "right_grounded_fraction": s.get("right_grounded_fraction"),
            "median_lowest_foot_clearance_m": s.get("median_lowest_foot_clearance_m"),
            "knee_mean_deg": round(s["knee_mean_deg"], 2),
            "contact_rule": s["contact_rule"],
        })
    csv_path = Path(args.table)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'layer':24}{'cycles':>7}{'ROM':>8}{'stance dR':>10}{'common dR':>10}"
          f"{'min@':>7}{'frac':>7}{'agree':>7}")
    for s in layers:
        print(f"{s['label'][:23]:24}{s['n_cycles']:>7}{s['rom_full_deg']:>8.2f}"
              f"{s['stance_range_deg_mean']:>10.2f}{s['common_stance_range_deg']:>10.2f}"
              f"{s['stance_min_after_hs_s_mean']:>7.2f}"
              f"{s['stance_min_phase_frac_mean']:>7.2f}{s['contact_agreement_with_alt_rule']:>7.2f}")
    print(f"[wrote] {csv_path} and {out/'layers.json'}")

    plot_layers(layers, Path(args.figure_dir))
    return 0


def plot_layers(layers: list[dict], fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # The axis labels are Chinese; DejaVu has no CJK glyphs and silently draws
    # boxes, so pick a CJK-capable family when the system has one.
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = ["#1f77b4", "#000000", "#d62728"]
    u = np.linspace(0, 1, N_GRID)
    patient_stance = layers[0]["stance_frac_mean"]

    def stack(s, key):
        mean = np.asarray(s[key])
        sd = np.asarray(s[key.replace("_mean", "_sd")])
        return mean, mean - sd, mean + sd

    def draw(ax, key, ylabel, title, raw=False):
        for i, s in enumerate(layers):
            mean, lo, hi = stack(s, key)
            # ±1 SD across the individual cycles: tight enough to read the mean,
            # wide enough to show that one cycle is not the whole story.
            ax.fill_between(u, lo, hi, color=colors[i], alpha=0.16, lw=0)
            lab = f"{s['label']}（{s['n_cycles']} 周期" + (
                f"，周期均值 {s['knee_mean_deg']:.1f}°）" if raw else "）")
            ax.plot(u, mean, color=colors[i], lw=2.2, label=lab)
            if raw:
                ax.axhline(s["knee_mean_deg"], color=colors[i], lw=0.9, ls=":", alpha=0.9)
        ax.axvspan(0, patient_stance, color="0.92", zorder=0)
        for i, s in enumerate(layers):
            ax.axvline(s["stance_frac_mean"], color=colors[i], lw=1.1, ls="--", alpha=0.9)
        ax.set_xlim(0, 1)
        ax.set_xlabel("右足着地后的周期相位（0 = 着地，1 = 下一次着地）")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)

    common_note = ("阴影 = 各层周期的 ±1 SD；灰底 = 患者的支撑期；三层各自的离地时刻用同色虚线标出")

    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    draw(ax, "waveform_mean", "右膝角（度，原始）",
         "原始角度：竖直间距混入了零位差，不能当成屈膝差", raw=True)
    ax.legend(loc="upper left", fontsize=9)
    fig.text(0.015, 0.015,
             f"零位：患者 = 实验室 PiG 模型 0°（本段实测 {layers[0]['knee_min_deg']:.1f}…{layers[0]['knee_max_deg']:.1f}°）；"
             f"参考/回放 = 模型铰链 knee_angle_r 的 0（不等于解剖完全伸直）。\n"
             f"周期均值相差 {layers[1]['knee_mean_deg'] - layers[0]['knee_mean_deg']:.0f}°，"
             f"这是零位差与真实屈膝差的混合，本数据无法分离，所以绝对角不能相减。" + common_note,
             fontsize=8.5, color="0.25")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    p1 = fig_dir / "right_knee_layers_raw.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    draw(ax, "detrended_mean", "右膝角 − 各自周期均值（度）",
         "去掉零位后只比波形：同一段 TVC03/BWA6 的右脚周期")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.legend(loc="upper left", fontsize=9)
    rows = "\n".join(
        f"{s['label']}：承重期内动 {s['stance_range_deg_mean']:.1f}°（公共窗口 {s['common_stance_range_deg']:.1f}°），"
        f"最伸直在着地后 {s['stance_min_after_hs_s_mean']:.2f} s = 支撑期的 {s['stance_min_phase_frac_mean']*100:.0f}%"
        for s in layers)
    fig.text(0.015, 0.015, rows + "\n" + common_note, fontsize=8.5, color="0.25")
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    p2 = fig_dir / "right_knee_layers_detrended.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    print(f"[wrote] {p1} and {p2}")


if __name__ == "__main__":
    raise SystemExit(main())
