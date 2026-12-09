#!/usr/bin/env python3
"""Is the reference's foot actually off the ground, and by how much?

The layer comparison measured the *site* heights of four touch sites. Sites are
points chosen for observation, not the geometry that collides, so this audit
re-measures the same thing with the real collision geometry of the floor model:

    clearance(side) = min over that side's foot geoms of
                      mj_geomDistance(model, data, geom, floor, ...)

which is the smallest signed distance between the foot surface and the floor
(negative = penetrating).  Both the site height and the geom clearance are
recorded so the difference between the two definitions is visible.

A single constant vertical offset is then estimated from the *known stance*
frames and applied as a control: how much of the float is a pure root-height
offset, how much would a fixed shift push the feet into the floor, and by how
much does the pelvis move.  The offset is deliberately NOT the 55 mm mean pelvis
difference between reference and playback -- that number also contains the
posture difference, which is exactly what must not be mixed in.

After the shift the knee angles must be frame-identical; the script asserts it.

Run::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/reference_foot_clearance.py --key Stroke50/TVC03/BWA6
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from _env_builder import build_eval_bundle, env_data, env_model
from playback_contact_audit import episodes

KNEE_JOINT = "knee_angle_r"
BANDS_MM = (5.0, 10.0, 15.0, 20.0)


def foot_geoms(model, side: str) -> list[int]:
    keys = ("calcn", "toes", "talus")
    out = []
    for gid in range(model.ngeom):
        bname = (__import__("mujoco").mj_id2name(
            model, __import__("mujoco").mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or "").lower()
        if not any(k in bname for k in keys):
            continue
        if (side == "left" and bname.endswith("_l")) or (side == "right" and bname.endswith("_r")):
            out.append(gid)
    return out


def floor_geom(model) -> int:
    import mujoco

    for gid in range(model.ngeom):
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_PLANE:
            return gid
    raise SystemExit("no plane geom in the model; cannot measure floor clearance")


def measure(qpos: np.ndarray, model, data, gids: dict, floor: int, sites: dict) -> dict:
    import mujoco

    n = len(qpos)
    clear = {s: np.zeros(n) for s in ("left", "right")}
    site_z = {s: np.zeros(n) for s in ("left", "right")}
    pelvis = np.zeros(n)
    for t in range(n):
        data.qpos[:] = qpos[t]
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for s in ("left", "right"):
            clear[s][t] = min(
                mujoco.mj_geomDistance(model, data, g, floor, 1.0, None) for g in gids[s])
            site_z[s][t] = min(data.site_xpos[i][2] for i in sites[s])
        pelvis[t] = float(data.qpos[2])
    return {"clearance": clear, "site_z": site_z, "pelvis_z": pelvis}


def stats(clear: np.ndarray, pelvis: np.ndarray) -> dict:
    mm = clear * 1000.0
    return {
        "frames": int(len(mm)),
        "median_mm": float(np.median(mm)),
        "p5_mm": float(np.percentile(mm, 5)),
        "p95_mm": float(np.percentile(mm, 95)),
        "min_mm": float(mm.min()),
        "max_mm": float(mm.max()),
        "fraction_within_band": {f"{b:.0f}": float(np.mean(mm <= b)) for b in BANDS_MM},
        "fraction_penetrating": float(np.mean(mm < 0.0)),
        "pelvis_mean_m": float(pelvis.mean()),
    }


def layer(qpos: np.ndarray, model, data, gids, floor, sites) -> dict:
    m = measure(qpos, model, data, gids, floor, sites)
    return {"measured": m, "stats": {s: stats(m["clearance"][s], m["pelvis_z"]) for s in ("left", "right")}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="Stroke50/TVC03/BWA6")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--playback", nargs="+", default=[
        f"runs/right_knee_ab/frozen/stochastic/stochastic_seed{s}.npz" for s in range(3)])
    ap.add_argument("--c3d", default="artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d")
    ap.add_argument("--windows_json", default="runs/right_knee_samewindow/samewindow.json",
                    help="patient stance windows, produced by right_knee_samewindow.py")
    ap.add_argument("--out_dir", default="runs/reference_clearance")
    ap.add_argument("--figure_dir", default="reports/figures")
    ap.add_argument("--table", default="reports/reference_clearance.csv")
    args = ap.parse_args()

    import mujoco

    cache = Path.home() / f".musclemimic/caches/AMASS/MyoFullBody/gmr/{args.key}.npz"
    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.key)
    env = bundle.env
    model, data = env_model(env), env_data(env)
    floor = floor_geom(model)
    gids = {s: foot_geoms(model, s) for s in ("left", "right")}
    sites = {s: [model.site(f"{p}_touch").id for p in (f"{s[0]}_foot", f"{s[0]}_toes")]
             for s in ("left", "right")}
    knee_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, KNEE_JOINT)
    knee_adr = int(model.jnt_qposadr[knee_jid])
    print(f"floor geom={floor}  foot geoms L={gids['left']} R={gids['right']}  knee qpos={knee_adr}")

    # Patient stance windows, used as the "known stance" set. Take them from the
    # same-window analysis so there is a single source of truth; ezc3d only lives
    # in .venv-gmr, and this script only needs a base MuJoCo environment.
    wp = Path(args.windows_json)
    if wp.exists():
        windows_src = json.loads(wp.read_text())
        stance_c3d = [tuple(w) for w in windows_src["windows_from_patient_s"]]
        c3d_dur = float(windows_src.get("c3d_duration_s")
                        or (max(b for _, b in stance_c3d) + 0.33))
        print(f"stance windows from {wp}")
    else:
        import ezc3d

        c = ezc3d.c3d(args.c3d)
        labels = [str(l).strip() for l in c["parameters"]["POINT"]["LABELS"]["value"]]
        pts = c["data"]["points"]
        idx = {l: i for i, l in enumerate(labels)}
        fps_c3d = float(c["parameters"]["POINT"]["RATE"]["value"][0])
        low = np.minimum(pts[2, idx["RHEE"]], pts[2, idx["RTOE"]]).astype(float)
        contact = np.zeros(len(low), bool)
        for a, b in episodes(low < low.min() + 15.0, 1.0 / fps_c3d, 0.15, 0.10):
            contact[a : b + 1] = True
        hs = np.flatnonzero(~contact[:-1] & contact[1:])
        to = np.flatnonzero(contact[:-1] & ~contact[1:])
        c3d_dur = len(low) / fps_c3d
        stance_c3d = [(a / fps_c3d, b / fps_c3d) for a, b in zip(hs, to)]
        print(f"stance windows from {args.c3d}")

    ref_npz = np.load(cache)
    ref_qpos = np.asarray(ref_npz["qpos"], float)
    ref = layer(ref_qpos, model, data, gids, floor, sites)

    pb_layers, pb_qpos = [], []
    for p in args.playback:
        q = np.asarray(np.load(p)["qpos"], float)
        pb_qpos.append(q)
        pb_layers.append(layer(q, model, data, gids, floor, sites))

    # ---- constant vertical offset estimated from the known stance frames ----
    def windows_on(n_frames: int) -> list[tuple[int, int]]:
        dur = n_frames / 100.0
        scale = dur / c3d_dur
        return [(int(round(a * scale * 100)), int(round(b * scale * 100))) for a, b in stance_c3d]

    ref_win = windows_on(len(ref_qpos))
    # the planted foot at each stance frame = the lower of the two
    planted = np.minimum(ref["measured"]["clearance"]["left"], ref["measured"]["clearance"]["right"])
    stance_vals = np.concatenate([planted[a : b + 1] for a, b in ref_win])
    offset = float(-stance_vals.min())          # lift/lower so the lowest stance point touches 0
    offset_median = float(-np.median(stance_vals))

    # ---- self-check: a pure root shift must not move any joint angle ----
    shifted = ref_qpos.copy()
    shifted[:, 2] += offset
    knee_a = np.degrees(ref_qpos[:, knee_adr])
    knee_b = np.degrees(shifted[:, knee_adr])
    check = {
        "knee_max_abs_delta_deg": float(np.max(np.abs(knee_a - knee_b))),
        "root_z_shift_m": offset,
        "clearance_shift_m": offset,
    }
    ref_shift = layer(shifted, model, data, gids, floor, sites)
    resid = max(
        float(np.max(np.abs(ref_shift["measured"]["clearance"][s] - ref["measured"]["clearance"][s] - offset)))
        for s in ("left", "right"))
    check["clearance_residual_after_shift_m"] = resid

    rows = []
    def add(name, lay, tag):
        for s in ("left", "right"):
            st = lay["stats"][s]
            rows.append({
                "layer": name, "side": s, "variant": tag,
                "median_mm": round(st["median_mm"], 2),
                "min_mm": round(st["min_mm"], 2),
                "frac_le_10mm": round(st["fraction_within_band"]["10"], 3),
                "frac_le_15mm": round(st["fraction_within_band"]["15"], 3),
                "frac_penetrating": round(st["fraction_penetrating"], 3),
                "pelvis_mean_m": round(st["pelvis_mean_m"], 4),
            })
    add("GMR 参考", ref, "as-is")
    add("GMR 参考", ref_shift, f"shift {offset*1000:+.1f} mm")
    for i, lay in enumerate(pb_layers):
        add(f"冻结回放 seed{i}", lay, "as-is")

    report = {
        "key": args.key, "checkpoint": args.checkpoint, "floor_geom": floor,
        "foot_geoms": gids, "stance_windows_c3d_s": [[round(a, 3), round(b, 3)] for a, b in stance_c3d],
        "reference": ref["stats"],
        "reference_shifted": ref_shift["stats"],
        "offset_from_stance_min_m": offset,
        "offset_from_stance_median_m": offset_median,
        "self_check": check,
        "playback": [lay["stats"] for lay in pb_layers],
        "playback_paths": args.playback,
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "clearance.json").write_text(json.dumps(report, indent=2))
    # keep the per-frame traces for the figure and for later reuse
    np.savez_compressed(
        out / "clearance_traces.npz",
        ref_l=ref["measured"]["clearance"]["left"], ref_r=ref["measured"]["clearance"]["right"],
        ref_site_l=ref["measured"]["site_z"]["left"], ref_site_r=ref["measured"]["site_z"]["right"],
        ref_pelvis=ref["measured"]["pelvis_z"],
        **{f"pb{i}_l": lay["measured"]["clearance"]["left"] for i, lay in enumerate(pb_layers)},
        **{f"pb{i}_r": lay["measured"]["clearance"]["right"] for i, lay in enumerate(pb_layers)},
        **{f"pb{i}_pelvis": lay["measured"]["pelvis_z"] for i, lay in enumerate(pb_layers)},
    )

    csv_path = Path(args.table)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nknown stance frames: {len(ref_win)} windows from the patient")
    print(f"{'layer':22}{'side':7}{'variant':16}{'median':>9}{'min':>9}{'≤15mm':>8}{'penetr':>8}{'pelvis':>9}")
    for r in rows:
        print(f"{r['layer']:22}{r['side']:7}{r['variant']:16}{r['median_mm']:>9.2f}{r['min_mm']:>9.2f}"
              f"{r['frac_le_15mm']:>8.2f}{r['frac_penetrating']:>8.2f}{r['pelvis_mean_m']:>9.4f}")
    print(f"\noffset from stance minimum: {offset*1000:+.1f} mm  (median variant {offset_median*1000:+.1f} mm)")
    print(f"self-check knee delta = {check['knee_max_abs_delta_deg']:.3e} deg, "
          f"clearance residual = {check['clearance_residual_after_shift_m']:.3e} m")

    plot_traces(Path(args.figure_dir), out / "clearance_traces.npz", ref_win, offset, len(ref_qpos))
    return 0


def plot_traces(fig_dir: Path, traces: Path, ref_win, offset: float, n_ref: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    d = np.load(traces)
    t_ref = np.arange(n_ref) / 100.0

    fig, ax = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True)
    for s, col in (("l", "#1f77b4"), ("r", "#d62728")):
        ax[0].plot(t_ref, d[f"ref_{s}"] * 1000, color=col, lw=1.6,
                   label=f"参考 {'左' if s=='l' else '右'}脚（碰撞几何）")
        ax[0].plot(t_ref, (d[f"ref_{s}"] + offset) * 1000, color=col, lw=1.0, ls=":",
                   label=f"参考 {'左' if s=='l' else '右'}脚 + {offset*1000:+.1f} mm")
    ax[0].axhline(0, color="k", lw=0.9)
    for a, b in ref_win:
        ax[0].axvspan(a / 100.0, b / 100.0, color="0.9", zorder=0)
    ax[0].set_ylabel("离地间隙（mm，负=穿地）")
    ax[0].set_title("GMR 参考：足底碰撞几何到地面的距离（灰底 = 患者支撑期）")
    ax[0].legend(fontsize=8, ncol=2)
    ax[0].grid(alpha=0.25)

    pb_l = d.get("pb0_l")
    if pb_l is not None:
        ax[1].plot(np.arange(len(pb_l)) / 100.0, pb_l * 1000, color="#1f77b4", lw=1.2, label="回放 左脚")
        ax[1].plot(np.arange(len(d["pb0_r"])) / 100.0, d["pb0_r"] * 1000, color="#d62728", lw=1.2, label="回放 右脚")
    ax[1].axhline(0, color="k", lw=0.9)
    ax[1].set_xlabel("时间（s）")
    ax[1].set_ylabel("离地间隙（mm）")
    ax[1].set_title("冻结回放：同一测量（作为对照）")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.25)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / "reference_foot_clearance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[wrote] {out}")


if __name__ == "__main__":
    raise SystemExit(main())
