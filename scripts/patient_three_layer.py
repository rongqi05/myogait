#!/usr/bin/env python3
"""Three-layer check of one imported StrokePiG trial.

The point of this script is to keep the three representations of the same
patient step apart, because a deviation can appear at three very different
places and they mean completely different things:

  Layer 1  raw C3D          Vicon PiG knee-angle channel + the published
                            normalised Excel curve of the same subject.
  Layer 2  retargeted ref   the SMPL-H / MyoFullBody reference produced by the
                            C3D fit (``~/.musclemimic/caches/C3D``), i.e. what
                            the policy is asked to imitate.
  Layer 3  MuJoCo playback   the frozen policy stepping the same model; the
                            knee angle actually reached, next to the reference
                            angle of the same control step.

If the paretic knee-flexion signature is already lost at layer 2, the problem
is marker mapping / retargeting. If it survives layer 2 but not layer 3, the
problem is the policy.

    python scripts/patient_three_layer.py --gait_cycle runs/patient_import/TVC03_BWA6_gait_cycle.npz \
        --key Stroke50/TVC03/BWA6 --eval_npz runs/patient_import/Stroke50/TVC03/BWA6/stochastic_seed0.npz \
        --out runs/patient_import/Stroke50/TVC03/BWA6/three_layer.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

C3D_CACHE = Path.home() / ".musclemimic/caches/C3D/MyoFullBody/gmr"
SIDES = ("l", "r")


def joint_address_map(joint_names, jnt_type) -> dict[str, int]:
    """qpos address of every joint, from the joint order stored in the cache."""
    adr, out = 0, {}
    for name, jtype in zip(joint_names, jnt_type):
        out[str(name)] = adr
        adr += {0: 7, 3: 1, 2: 1}.get(int(jtype), 1)
    return out


def knee_deg(qpos: np.ndarray, adr: dict[str, int], side: str) -> np.ndarray:
    return np.degrees(np.asarray(qpos)[:, adr[f"knee_angle_{side}"]])


def ankle_heights(qpos, joint_names, jnt_type, site_xpos, site_names) -> np.ndarray:
    """World z of both ankles for the retargeted reference.

    Converted-C3D trajectories do not always carry the cached ``*_mimic`` site
    positions (they are empty for the C3D/GMR path), so fall back to forward
    kinematics on the stock MyoFullBody XML: the reference qpos is mapped onto
    the full model by joint name, finger joints left at zero.
    """
    names = [str(s) for s in np.atleast_1d(site_names)] if np.size(site_names) else []
    if site_xpos is not None and np.size(site_xpos) and names:
        i = {n: k for k, n in enumerate(names)}
        return np.stack([site_xpos[:, i["left_ankle_mimic"], 2],
                         site_xpos[:, i["right_ankle_mimic"], 2]], axis=1)

    import mujoco
    import musclemimic_models

    xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    src = joint_address_map(joint_names, jnt_type)
    # The stock XML exposes the foot contact sites, not the env's *_mimic ones.
    left = model.site("l_foot_touch").id
    right = model.site("r_foot_touch").id
    out = np.zeros((qpos.shape[0], 2))
    for t, row in enumerate(np.asarray(qpos)):
        data.qpos[:] = 0.0
        for name, a in src.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            width = {0: 7, 3: 1, 2: 1}.get(int(model.jnt_type[jid]), 1)
            data.qpos[model.jnt_qposadr[jid]:model.jnt_qposadr[jid] + width] = row[a:a + width]
        mujoco.mj_kinematics(model, data)
        out[t] = (data.site_xpos[left][2], data.site_xpos[right][2])
    return out


def heel_strike_frames(z: np.ndarray, frac: float = 0.15) -> np.ndarray:
    """Frame indices where an ankle reaches its lowest point and stays low."""
    zs = np.convolve(np.asarray(z, float), np.ones(5) / 5.0, mode="same")
    thr = zs.min() + frac * (zs.max() - zs.min())
    contact = zs <= thr
    idx = np.flatnonzero(contact[1:] & ~contact[:-1]) + 1
    return idx[1:] if len(idx) and idx[0] == 0 else idx


def cycle_normalise(sig: np.ndarray, i0: int, i1: int, n: int = 101) -> np.ndarray:
    x = np.linspace(0.0, 1.0, max(i1 - i0, 2), endpoint=False)
    return np.interp(np.linspace(0.0, 1.0, n), x, sig[i0:i1])


def resample101(y: np.ndarray) -> np.ndarray:
    return np.interp(np.linspace(0, 1, 101), np.linspace(0, 1, len(y)), y)


def shape_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float) - np.mean(a)
    b = np.asarray(b, float) - np.mean(b)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / d) if d > 0 else float("nan")


def stats(y: np.ndarray) -> dict:
    y = np.asarray(y, float)
    return {"min_deg": round(float(y.min()), 2), "max_deg": round(float(y.max()), 2),
            "rom_deg": round(float(y.max() - y.min()), 2)}


def extension_minima(knee: np.ndarray, fps: float) -> np.ndarray:
    """Frames of maximum knee extension: a phase-free stand-in for mid-stance.

    Heel-strike detection needs foot trajectories, which the C3D PiG channels do
    not expose at all and the converted C3D cache stores only for the AMASS
    path.  The most-extended frame of every step is a reliable substitute and it
    is computed identically on layers 1 and 2, which is what the cycle
    comparison needs.
    """
    from scipy.signal import find_peaks

    idx, _ = find_peaks(-np.asarray(knee, float), distance=int(0.5 * fps), prominence=3.0)
    return idx


def mean_cycle(sig: np.ndarray, events: np.ndarray) -> tuple[np.ndarray | None, list[float]]:
    """Mean cycle between consecutive events, keeping only cycles with a full swing.

    ``extension_minima`` can fire twice inside one stride (small local dips), and
    a cut landing inside a swing yields a cycle with a fraction of the real range.
    Such truncated cycles are dropped: they are shorter than half the median
    range, which a real partial stride never is.
    """
    cycles = [cycle_normalise(sig, int(a), int(b)) for a, b in zip(events[:-1], events[1:])
              if b - a > 3]
    if not cycles:
        return None, []
    roms = np.array([float(c.max() - c.min()) for c in cycles])
    keep = roms >= 0.5 * float(np.median(roms))
    cycles = [c for c, k in zip(cycles, keep) if k]
    if not cycles:
        return None, []
    return np.mean(cycles, axis=0), [round(float(c.max() - c.min()), 2) for c in cycles]


def read_c3d_knee(path: str) -> tuple[dict, float]:
    import ezc3d

    c = ezc3d.c3d(str(path))
    pts = c["data"]["points"]
    labels = [l.strip() for l in c["parameters"]["POINT"]["LABELS"]["value"]]
    rate = float(c["parameters"]["POINT"]["RATE"]["value"][0])
    return {l: pts[0, i].copy() for i, l in enumerate(labels)}, rate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait_cycle", required=True, help="npz from patient_gait_reference.py")
    ap.add_argument("--key", required=True, help="cache key, e.g. Stroke50/TVC03/BWA6")
    ap.add_argument("--eval_npz", help="npz from eval_walk.py for layer 3")
    ap.add_argument("--out", help="figure path (.png)")
    ap.add_argument("--json", help="report path (.json)")
    args = ap.parse_args()

    gc = np.load(args.gait_cycle, allow_pickle=True)
    rep: dict = {"key": args.key, "layers": {}}

    # ---- layer 1: raw C3D + published Excel curve -------------------------
    paretic = "L"
    side_json = Path(args.gait_cycle).with_suffix(".json")
    meta = json.loads(side_json.read_text()) if side_json.exists() else {}
    paretic = meta.get("paretic_side_from_c3d", "L")
    ps = paretic.lower()
    excel_p = gc["excel_paretic_knee"]
    excel_n = gc["excel_noparetic_knee"]
    c3d_cycle = gc[f"c3d_{paretic}_KneeAngles"]

    c3d_raw, c3d_fps = read_c3d_knee(meta.get("trial", "")) if meta.get("trial") else ({}, 100.0)
    c3d_full = c3d_raw.get(f"{paretic}KneeAngles")
    l1 = {
        "paretic_side": paretic,
        "source": meta.get("trial"),
        "fps": c3d_fps,
        "c3d_paretic_cycle": stats(c3d_cycle),
        "excel_paretic_knee": stats(excel_p),
        "excel_nonparetic_knee": stats(excel_n),
        "corr_c3dcycle_vs_excel_paretic": round(shape_corr(c3d_cycle, excel_p), 4),
        "corr_c3dcycle_vs_excel_nonparetic": round(shape_corr(c3d_cycle, excel_n), 4),
    }
    if c3d_full is not None:
        ev1 = extension_minima(c3d_full, c3d_fps)
        cyc1, rom1 = mean_cycle(c3d_full, ev1)
        l1.update({
            "c3d_paretic_full": stats(c3d_full),
            "c3d_paretic_full_duration_s": round(len(c3d_full) / c3d_fps, 3),
            "c3d_extension_frames": ev1.tolist(),
            "c3d_cycle_rom_deg": rom1,
        })
        if c3d_full is not None and f"{'R' if paretic == 'L' else 'L'}KneeAngles" in c3d_raw:
            other = c3d_raw[f"{'R' if paretic == 'L' else 'L'}KneeAngles"]
            l1["c3d_nonparetic_full"] = stats(other)
            l1["c3d_asymmetry_rom_ratio"] = round(
                float(c3d_full.max() - c3d_full.min()) / max(float(other.max() - other.min()), 1e-6), 3)
        rep["_cycles"] = {"l1": cyc1}
    rep["layers"]["1_c3d"] = l1

    # ---- layer 2: retargeted MyoFullBody reference ------------------------
    ref_path = C3D_CACHE / f"{args.key}.npz"
    if not ref_path.exists():
        raise SystemExit(f"missing retargeted reference: {ref_path}")
    ref = np.load(ref_path, allow_pickle=True)
    adr = joint_address_map(ref["joint_names"], ref["jnt_type"])
    fps = float(ref["frequency"])
    l2 = {}
    for s in SIDES:
        sig = knee_deg(ref["qpos"], adr, s)
        ev = extension_minima(sig, fps)
        cyc, rom = mean_cycle(sig, ev)
        entry = {"knee": stats(sig), "extension_frames": ev.tolist(),
                 "duration_s": round(len(sig) / fps, 3), "n_cycles": len(rom),
                 "cycle_rom_deg": rom}
        if cyc is not None:
            entry["mean_cycle"] = cyc
        l2[s] = entry
    rep["layers"]["2_retargeted"] = {
        "path": str(ref_path), "fps": fps, "frames": int(ref["qpos"].shape[0]),
        "left": {k: v for k, v in l2["l"].items() if k != "mean_cycle"},
        "right": {k: v for k, v in l2["r"].items() if k != "mean_cycle"},
    }
    l2k = l2[ps]["knee"]
    l2o = l2["r" if ps == "l" else "l"]["knee"]
    rep["layers"]["2_retargeted"]["asymmetry_rom_ratio"] = round(
        l2k["rom_deg"] / max(l2o["rom_deg"], 1e-6), 3)
    if "mean_cycle" in l2[ps] and rep.get("_cycles", {}).get("l1") is not None:
        rep["layers"]["2_retargeted"]["corr_cycle_vs_c3d_paretic"] = round(
            shape_corr(l2[ps]["mean_cycle"], rep["_cycles"]["l1"]), 4)
        rep["layers"]["2_retargeted"]["corr_cycle_vs_c3d_paretic_cyclecut"] = round(
            shape_corr(l2[ps]["mean_cycle"], c3d_cycle), 4)
        rep["_cycles"]["l2"] = l2[ps]["mean_cycle"]

    # ---- layer 3: frozen-policy playback ----------------------------------
    playback = None
    if args.eval_npz and Path(args.eval_npz).exists():
        ev = np.load(args.eval_npz, allow_pickle=True)
        ref_knee = knee_deg(ev["ref_qpos"], adr, ps)
        act_knee = knee_deg(ev["qpos"], adr, ps)
        err = act_knee - ref_knee
        rep["layers"]["3_playback"] = {
            "path": args.eval_npz,
            "steps": int(ev["qpos"].shape[0]),
            "time_s": round(float(ev["time"][-1] - ev["time"][0]), 3),
            "reference_knee": stats(ref_knee),
            "actual_knee": stats(act_knee),
            "rmse_deg": round(float(np.sqrt(np.mean(err ** 2))), 2),
            "max_abs_err_deg": round(float(np.max(np.abs(err))), 2),
            "corr_ref_vs_actual": round(shape_corr(ref_knee, act_knee), 4),
        }
        playback = (ev["time"] - ev["time"][0], ref_knee, act_knee)

    # ---- verdict ---------------------------------------------------------
    l1_rom = rep["layers"]["1_c3d"]["c3d_paretic_cycle"]["rom_deg"]
    side_key = "left" if ps == "l" else "right"
    l2_knee = rep["layers"]["2_retargeted"].get(side_key, {}).get("knee")
    l2_rom = l2_knee["rom_deg"] if l2_knee else float("nan")
    rep["verdict"] = {
        "paretic_knee_rom_c3d_deg": l1_rom,
        "paretic_knee_rom_retargeted_deg": l2_rom,
        "rom_retained_fraction": round(l2_rom / l1_rom, 3) if l1_rom else None,
        "asymmetry_rom_ratio_c3d": rep["layers"]["1_c3d"].get("c3d_asymmetry_rom_ratio"),
        "asymmetry_rom_ratio_retargeted": rep["layers"]["2_retargeted"].get("asymmetry_rom_ratio"),
        "corr_cycle_c3d_vs_retargeted": rep["layers"]["2_retargeted"].get(
            "corr_cycle_vs_c3d_paretic"),
    }
    if playback is not None:
        p3 = rep["layers"]["3_playback"]
        l3_rom = p3["actual_knee"]["rom_deg"]
        rep["verdict"]["paretic_knee_rom_playback_deg"] = l3_rom
        rep["verdict"]["rom_retained_after_policy"] = round(l3_rom / l2_rom, 3) if l2_rom else None

    cycles = rep.get("_cycles", {}) or {}
    rep.pop("_cycles", None)
    rep["layers"]["2_retargeted"].pop("paretic_cycle", None)
    print(json.dumps(rep["layers"]["1_c3d"], indent=2))
    print(json.dumps({k: v for k, v in rep["layers"]["2_retargeted"].items()
                      if k not in ("left", "right")}, indent=2))
    print(json.dumps(rep["verdict"], indent=2))

    out_json = Path(args.json) if args.json else Path(args.gait_cycle).with_name(
        Path(args.gait_cycle).stem + "_three_layer.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    clean = json.loads(json.dumps(rep, default=float))
    out_json.write_text(json.dumps(clean, indent=2))
    print(f"[wrote] {out_json}")

    if args.out:
        render(rep, gc, l2, ps, playback, Path(args.out), args.key, cycles)
    return 0


def render(rep, gc, l2, ps, playback, out: Path, key: str, cycles) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    phase = np.linspace(0, 100, 101)

    ax = axes[0]
    ax.plot(phase, gc["excel_paretic_knee"], lw=2.4, color="tab:red", label="Excel 患侧")
    ax.plot(phase, gc["excel_noparetic_knee"], lw=1.6, ls="--", color="tab:blue", label="Excel 健侧")
    ax.plot(phase, gc[f"c3d_{ps.upper()}_KneeAngles"], lw=1.2, color="k", alpha=.45,
            label=f"C3D {ps.upper()} 单步")
    if cycles.get("l1") is not None:
        ax.plot(phase, cycles["l1"], lw=2.0, ls=":", color="k", label=f"C3D {ps.upper()} 平均")
    ax.set_title("① 原始 C3D / Excel")
    ax.set_xlabel("步态周期 %"); ax.set_ylabel("膝屈角 (deg)"); ax.legend(fontsize=8); ax.grid(alpha=.3)

    ax = axes[1]
    if "mean_cycle" in l2[ps]:
        ax.plot(phase, l2[ps]["mean_cycle"], lw=2.4, color="tab:green", label="MyoFullBody 参考")
    for s, c in (("l", "tab:red"), ("r", "tab:blue")):
        if "mean_cycle" in l2[s]:
            ax.plot(phase, l2[s]["mean_cycle"], lw=1.0, alpha=.6, color=c, label=f"侧 {s}")
    ax.set_title("② 重定向后的 MyoFullBody 参考")
    ax.set_xlabel("步态周期 %"); ax.set_ylabel("膝屈角 (deg)"); ax.legend(fontsize=8); ax.grid(alpha=.3)

    ax = axes[2]
    if playback is not None:
        t, rk, ak = playback
        ax.plot(t, rk, lw=1.6, color="tab:green", label="参考")
        ax.plot(t, ak, lw=1.6, color="tab:orange", label="MuJoCo 实际")
        ax.set_title(f"③ 冻结策略回放 ({ps.upper()} 膝)")
        ax.set_xlabel("仿真时间 (s)")
    else:
        ax.text(.5, .5, "无回放数据", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("③ 冻结策略回放")
    ax.set_ylabel("膝屈角 (deg)"); ax.legend(fontsize=8); ax.grid(alpha=.3)

    fig.suptitle(f"{key}  三层一致性检查", fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"[wrote] {out}")


if __name__ == "__main__":
    raise SystemExit(main())
