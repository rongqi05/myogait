#!/usr/bin/env python3
"""Where in the gait cycle does the patient/ reference knee difference live?

A single ROM number cannot say whether an asymmetry is a stance or a swing
phenomenon, and those imply different muscle demands and different training
targets.  This splits each knee-flexion trace into stance and swing using real
foot-contact events and compares the three representations of the same trial:

    患者      PiG knee channels + HEE/TOE marker contact     (layer 1)
    参考      retargeted MyoFullBody qpos + foot-site contact (layer 2)
    冻结回放  achieved qpos of the frozen policy + foot-site contact (layer 3)

Contact is defined identically for the two MuJoCo traces (lowest foot site
within 15 % of its own height range) and identically for the C3D (lowest of the
heel and toe markers), so the phase split is not biased by method.

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \
        scripts/knee_phase_alignment.py --c3d .../TVC03/BWA6.c3d \
        --key Stroke50/TVC03/BWA6 --eval_npz runs/.../stochastic_seed0.npz \
        --out runs/side_force/TVC03_phase.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


STANCE_SPEED_M_S = 0.15


def contact_from_speed(xy: np.ndarray, fps: float,
                       v_thresh: float = STANCE_SPEED_M_S) -> np.ndarray:
    """A foot is in stance while its contact point barely moves horizontally.

    Height thresholds were unusable here: TVC03's paretic foot lifts only 48 mm
    (peak 67 mm) against 61 mm on the other side, so any fixed or relative height
    band either calls the shuffling foot permanently planted (94 % "stance") or
    never planted at all. Horizontal speed is scale-free -- a planted foot slides
    at centimetres per second, a swinging one at ~1 m/s -- and it is computed the
    same way for the C3D markers and for both MuJoCo traces. The C3D carries no
    ground-reaction channel to use instead (all NaN).
    """
    xy = np.asarray(xy, float)
    v = np.linalg.norm(np.gradient(xy, axis=0), axis=1) * fps
    vs = np.convolve(v, np.ones(5) / 5.0, mode="same")
    return vs < v_thresh


def contact_edges(contact: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Onset (heel strike) and offset (toe off) frame indices."""
    c = np.asarray(contact, bool)
    hs = np.flatnonzero(~c[:-1] & c[1:]) + 1
    to = np.flatnonzero(c[:-1] & ~c[1:]) + 1
    return hs, to


def phase_stats(knee: np.ndarray, contact: np.ndarray) -> dict:
    c = np.asarray(contact, bool)
    if c.sum() < 5 or (~c).sum() < 5:
        return {}
    return {
        "stance_mean_deg": round(float(knee[c].mean()), 2),
        "swing_mean_deg": round(float(knee[~c].mean()), 2),
        "stance_rom_deg": round(float(knee[c].max() - knee[c].min()), 2),
        "swing_rom_deg": round(float(knee[~c].max() - knee[~c].min()), 2),
        "peak_flex_deg": round(float(knee.max()), 2),
        "min_flex_deg": round(float(knee.min()), 2),
        "stance_fraction": round(float(c.mean()), 3),
    }


def cycle_average(knee: np.ndarray, hs: np.ndarray, n: int = 101) -> np.ndarray | None:
    cycles = [np.interp(np.linspace(0, 1, n), np.linspace(0, 1, b - a), knee[a:b])
              for a, b in zip(hs[:-1], hs[1:]) if 10 < b - a < 400]
    return np.mean(cycles, axis=0) if cycles else None


def from_markers(c3d_path: str) -> dict:
    import ezc3d

    c = ezc3d.c3d(c3d_path)
    labels = [l.strip() for l in c["parameters"]["POINT"]["LABELS"]["value"]]
    pts = c["data"]["points"]                    # (4, channels, frames)
    # Positions are millimetres and the exported kinematic channels are already
    # in degrees, but they share the same array: scale heights at the point of
    # use instead of scaling the whole block, or the angles shrink by 1000.
    fps = float(c["parameters"]["POINT"]["RATE"]["value"][0])
    idx = {l: i for i, l in enumerate(labels)}
    out = {"fps": fps, "frames": int(pts.shape[2]), "source": "patient C3D"}
    for side, suf in (("left", "L"), ("right", "R")):
        xy = pts[:2, idx[f"{suf}HEE"]].T / 1000.0
        out[side] = {"knee": pts[0, idx[f"{suf}KneeAngles"]].astype(float),
                     "contact": contact_from_speed(xy, fps)}
        out[side]["foot_xy"] = xy
    return out


def from_qpos(npz_path: str, joint_names=None, jnt_type=None) -> dict:
    """Knee angles and foot-site contact from a MyoFullBody qpos array."""
    import mujoco
    import musclemimic_models

    d = np.load(npz_path, allow_pickle=True)
    npz = d
    qpos = np.asarray(d["qpos"], float)
    if joint_names is None:
        joint_names = [str(x) for x in d["joint_names"]]
        jnt_type = d["jnt_type"]
    fps = float(d["frequency"]) if "frequency" in d else 100.0

    adr, a = {}, 0
    for name, jt in zip(joint_names, jnt_type):
        adr[str(name)] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(jt), 1)

    xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    sites = {s: model.site(f"{s}_touch").id for s in ("l_foot", "r_foot", "l_toes", "r_toes")}
    heights = np.zeros((len(qpos), 4))
    footxy = np.zeros((len(qpos), 2, 2))
    for t, row in enumerate(qpos):
        data.qpos[:] = 0.0
        for name, src in adr.items():
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            w = {0: 7, 3: 1, 2: 1}.get(int(model.jnt_type[jid]), 1)
            at = model.jnt_qposadr[jid]
            data.qpos[at:at + w] = row[src:src + w]
        mujoco.mj_kinematics(model, data)
        heights[t] = [data.site_xpos[sites[k]][2]
                      for k in ("l_foot", "r_foot", "l_toes", "r_toes")]
        footxy[t, 0] = data.site_xpos[sites["l_foot"]][:2]
        footxy[t, 1] = data.site_xpos[sites["r_foot"]][:2]
    out = {"fps": fps, "frames": int(len(qpos)), "source": str(npz_path),
           # Raw contact-point heights so callers can define contact from geometry
           # instead of from speed, the same way the C3D markers are treated.
           "site_heights": heights,
           "site_order": ("l_foot", "r_foot", "l_toes", "r_toes")}
    for k, side in enumerate(("left", "right")):
        suf = "l" if side == "left" else "r"
        out[side] = {"knee": np.degrees(qpos[:, adr[f"knee_angle_{suf}"]]),
                     "foot_xy": footxy[:, k],
                     "foot_heights": np.stack([heights[:, k], heights[:, k + 2]], axis=1)}
        # An eval episode records the simulation's own foot contact force.  Use it
        # when present: a foot in the playback is still moving while it carries
        # load (it rotates about the planted toe), so the speed rule cuts one real
        # stance into pieces and halves the apparent gait cycle.  See
        # scripts/playback_contact_audit.py.
        fkey = f"contact_{side}_force"
        if fkey in npz:
            from playback_contact_audit import episodes
            loaded = np.asarray(npz[fkey], float) > 20.0
            mask = np.zeros(len(loaded), bool)
            for a, b in episodes(loaded, 1.0 / fps, 0.15, 0.10):
                mask[a:b + 1] = True
            out[side]["contact"] = mask
            out[side]["contact_rule"] = "simulated foot contact force > 20 N, gaps < 0.15 s merged"
        else:
            out[side]["contact"] = contact_from_speed(footxy[:, k], fps)
            out[side]["contact_rule"] = "foot horizontal speed < 0.15 m/s"
    return out


def describe(tag: str, src: dict) -> dict:
    rep = {"source": tag, "fps": src["fps"], "frames": src["frames"], "sides": {}}
    for side in ("left", "right"):
        knee, contact = src[side]["knee"], src[side]["contact"]
        hs, to = contact_edges(contact)
        st = phase_stats(knee, contact)
        cyc = cycle_average(knee, hs)
        rep["sides"][side] = {
            **st,
            "contact_rule": src[side].get("contact_rule", "n/a"),
            "heel_strikes": hs.tolist(),
            "toe_offs": to.tolist(),
            "n_cycles": int(len(hs) - 1),
            "cycle": (cyc.tolist() if cyc is not None else None),
        }
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3d", required=True)
    ap.add_argument("--key", required=True, help="cache key of the retargeted reference")
    ap.add_argument("--eval_npz", default=None, help="frozen-policy episode for layer 3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure", default=None)
    args = ap.parse_args()

    cache = Path.home() / f".musclemimic/caches/AMASS/MyoFullBody/gmr/{args.key}.npz"
    patient = describe("患者 C3D", from_markers(args.c3d))
    reference = describe("重定向参考", from_qpos(str(cache)))

    layers = {"patient": patient, "reference": reference}
    if args.eval_npz:
        ev = np.load(args.eval_npz)
        tmp = Path(args.out).with_suffix(".achieved.npz")
        extra = {}
        for side in ("left", "right"):
            key = f"contact_{side}_force"
            if key in ev:
                extra[key] = ev[key]
        np.savez(tmp, qpos=ev["qpos"], frequency=100.0,
                 joint_names=np.load(cache)["joint_names"],
                 jnt_type=np.load(cache)["jnt_type"], **extra)
        layers["achieved"] = describe("冻结回放", from_qpos(str(tmp)))
        tmp.unlink()

    report = {"key": args.key, "c3d": args.c3d, "eval_npz": args.eval_npz, "layers": layers}

    # ---- stance/swing asymmetry per layer ---------------------------------
    print(f"{'layer':10}{'phase':8}{'L deg':>9}{'R deg':>9}{'L-R':>8}{'ratio':>7}")
    report["asymmetry"] = {}
    for name, lay in layers.items():
        row = {}
        for phase in ("stance_mean_deg", "swing_mean_deg"):
            l = lay["sides"]["left"].get(phase)
            r = lay["sides"]["right"].get(phase)
            if l is None or r is None:
                continue
            row[phase] = {"left": l, "right": r, "diff": round(l - r, 2),
                          "ratio": round(l / r, 3) if r else None}
            print(f"{name:10}{phase.split('_')[0]:8}{l:>9.2f}{r:>9.2f}{l-r:>8.2f}"
                  f"{(l/r if r else float('nan')):>7.3f}")
        report["asymmetry"][name] = row

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"[wrote] {out}")

    if args.figure:
        plot(report, Path(args.figure))
    return 0


def plot(report: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    layers = [("patient", "① 患者 C3D"), ("reference", "② 重定向参考"), ("achieved", "③ 冻结回放")]
    layers = [(k, lbl) for k, lbl in layers if k in report["layers"]]
    fig, axes = plt.subplots(2, len(layers), figsize=(4.4 * len(layers), 6.4))
    axes = np.atleast_2d(axes)
    phase = np.linspace(0, 100, 101)
    for j, (k, lbl) in enumerate(layers):
        lay = report["layers"][k]
        ax = axes[0, j]
        for side, color in (("left", "tab:red"), ("right", "tab:blue")):
            cyc = lay["sides"][side]["cycle"]
            if cyc:
                ax.plot(phase, cyc, color=color, lw=2,
                        label=f"{'患侧' if side=='left' else '健侧'} {side}")
        st = lay["sides"]["left"].get("stance_fraction", 0)
        ax.axvspan(0, st * 100, color="grey", alpha=0.12)
        ax.set_title(f"{lbl}\n膝屈曲（灰=患侧支撑期, {st:.0%}）", fontsize=9)
        ax.set_xlabel("步态周期 %")
        ax.set_ylabel("膝屈曲 (deg)")
        ax.legend(fontsize=7)
        ax.grid(alpha=.3)

        ax = axes[1, j]
        vals, labels = [], []
        for phase_key, plabel in (("stance_mean_deg", "支撑期"), ("swing_mean_deg", "摆动期")):
            a = report["asymmetry"].get(k, {}).get(phase_key)
            if not a:
                continue
            vals.append(a["left"] - a["right"])
            labels.append(plabel)
        bars = ax.bar(labels, vals, color=["tab:purple", "tab:green"][:len(vals)])
        ax.axhline(0, color="k", lw=0.8)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.1f}°",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
        ax.set_ylabel("患侧 − 健侧 膝角 (deg)")
        ax.set_title("各期左右差", fontsize=9)
        ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"[wrote] {out}")


if __name__ == "__main__":
    raise SystemExit(main())
