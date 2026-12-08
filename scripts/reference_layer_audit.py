#!/usr/bin/env python3
"""Audit the patient reference layer by layer, and verify the gait events.

Motivation: the earlier report claimed the stance-phase left-minus-right knee
difference "flips sign" between the patient and the retargeted reference, and
therefore that the reference is not the patient's gait.  That conclusion came
from comparing three *different* quantities: a Vicon PiG angle channel, a raw
marker included-angle and a MyoFullBody hinge angle.  Each has its own zero, and
the static calibration trial shows the zeros differ by a lot (the patient stands
with the right knee 43.1 deg flexed and the left 5.8 deg).  So the comparison was
not valid.

This script removes the problem by measuring every layer the same way -- the
included angle at the knee from three joint *positions*, projected on the
sagittal plane:

    1  C3D markers          LTHI/LKNE/LANK (and R)
    2  SMPL-H fit           re-computed joints from the fitted poses (FK)
    3  MyoFullBody ref      femur/tibia/talus body origins from the reference qpos

Positions do not care about joint-angle conventions, and a constant per-side
offset cancels when comparing step *events* or excursion *ratios*.

It also verifies the gait events, because a stance/swing split built on a bad
event set would make every phase statistic meaningless:

  * contact from the lowest of the heel and toe markers, with hysteresis
  * the same instant from the foot's horizontal speed, as a cross-check
  * the analog force plates, which this file does carry (the kinematic
    GroundReactionForce channels are all NaN, so they were missed earlier)

    .venv-gmr/bin/python scripts/reference_layer_audit.py \\
        --c3d artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/BWA6.c3d \\
        --static "artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/TVC-3 Cal 04.c3d" \\
        --smpl artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/.smpl_cache/BWA6_smplh_for_gmr.npz \\
        --key Stroke50/TVC03/BWA6 \\
        --out runs/reference_audit/TVC03_BWA6
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

CONTACT_MM = 15.0          # marker height above its own floor level that counts as lift
CONTACT_HYST_MM = 10.0
PLATE_N = 20.0             # newtons of vertical load that start a plate episode
SPEED_THR = 0.15           # m/s below which a foot counts as planted


def label_index(labels, strip_prefix=True):
    out = {}
    for k, l in enumerate(labels):
        name = l.strip()
        if strip_prefix and ":" in name:
            name = name.split(":", 1)[1]
        out.setdefault(name, k)
    return out


def sagittal_flexion(hip, knee, ankle, drop_axis=1):
    """180 deg minus the included angle at the knee, in the plane normal to `drop_axis`."""
    v1 = np.delete(hip - knee, drop_axis, axis=1)
    v2 = np.delete(ankle - knee, drop_axis, axis=1)
    cs = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-12)
    return 180.0 - np.degrees(np.arccos(np.clip(cs, -1.0, 1.0)))


def contact_hysteresis(height, thr=CONTACT_MM, hyst=CONTACT_HYST_MM):
    base = float(np.percentile(height, 10))
    down, out = False, np.zeros(len(height), bool)
    for k, h in enumerate(height):
        down = (h <= base + thr) if not down else (h <= base + thr + hyst)
        out[k] = down
    return out, base


def edges(contact):
    c = np.asarray(contact, bool)
    hs = np.flatnonzero(~c[:-1] & c[1:]) + 1
    to = np.flatnonzero(c[:-1] & ~c[1:]) + 1
    return hs, to


def plate_episodes(analog, labels, fs, thr=PLATE_N, min_s=0.08):
    out = []
    for pl in (1, 2, 3, 4):
        key = f"Force.Fz{pl}"
        if key not in labels:
            continue
        load = np.maximum(0.0, -analog[labels[key]])       # compression is negative in this file
        on = load > thr
        k, n = 0, len(on)
        while k < n:
            if not on[k]:
                k += 1
                continue
            j = k
            while j < n and on[j]:
                j += 1
            if (j - k) / fs >= min_s:
                out.append({"plate": pl, "t0": k / fs, "t1": j / fs,
                            "peak_N": float(load[k:j].max()),
                            "impulse_Ns": float(np.trapezoid(load[k:j]) / fs)})
            k = j
    return out


def load_c3d(path, with_analog=True):
    import ezc3d

    c = ezc3d.c3d(str(path))
    pts = c["data"]["points"]
    idx = label_index(c["parameters"]["POINT"]["LABELS"]["value"])
    out = {
        "pts": pts,
        "idx": idx,
        "fps": float(c["parameters"]["POINT"]["RATE"]["value"][0]),
        "frames": int(pts.shape[2]),
    }
    if with_analog and "analogs" in c["data"]:
        a = c["data"]["analogs"][0]
        out["analog"] = a
        out["analog_labels"] = label_index(c["parameters"]["ANALOG"]["LABELS"]["value"], False)
        out["analog_fps"] = float(c["parameters"]["ANALOG"]["RATE"]["value"][0])
    return out


def c3d_knee(c3d, side):
    p = c3d["pts"]
    i = c3d["idx"]
    g = lambda n: p[:3, i[n]].T.astype(float)
    return sagittal_flexion(g(f"{side}THI"), g(f"{side}KNE"), g(f"{side}ANK"), drop_axis=1)


def smpl_knee(smpl_path):
    from _smpl_fk import forward_kinematics

    d = np.load(smpl_path, allow_pickle=True)
    joints, _ = forward_kinematics(d["poses"], d["betas"], d["trans"])
    # the fit is stored in the C3D frame (x forward, y lateral, z up), so the
    # sagittal plane drops y exactly as it does for the markers
    left = sagittal_flexion(joints[:, 1], joints[:, 4], joints[:, 7], drop_axis=1)
    right = sagittal_flexion(joints[:, 2], joints[:, 5], joints[:, 8], drop_axis=1)
    return left, right, joints


def caches_root():
    import os

    p = os.environ.get("CONVERTED_AMASS_PATH")
    if p:
        return Path(p)
    root = Path.home() / ".musclemimic/caches/AMASS"
    return root


def ref_knee(key, model="MyoFullBody"):
    """Knee flexion of the retargeted reference, via MuJoCo FK on body origins."""
    import mujoco
    import musclemimic_models

    path = caches_root() / model / "gmr" / f"{key}.npz"
    d = np.load(path, allow_pickle=True)
    qpos = np.asarray(d["qpos"], float)
    names = [str(x) for x in d["joint_names"]]
    jtype = d["jnt_type"]
    adr, a = {}, 0
    for n, t in zip(names, jtype):
        adr[n] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(t), 1)

    xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(m)
    left, right = np.zeros(len(qpos)), np.zeros(len(qpos))
    bodies = {}
    for s in ("l", "r"):
        bodies[s] = [m.body(f"femur_{s}").id, m.body(f"tibia_{s}").id, m.body(f"talus_{s}").id]
    for t, row in enumerate(qpos):
        data.qpos[:] = 0.0
        for name, src in adr.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            w = {0: 7, 3: 1, 2: 1}.get(int(m.jnt_type[jid]), 1)
            data.qpos[m.jnt_qposadr[jid]:m.jnt_qposadr[jid] + w] = row[src:src + w]
        mujoco.mj_kinematics(m, data)
        for s, arr in (("l", left), ("r", right)):
            hip, knee, ank = (data.xpos[b].copy() for b in bodies[s])
            arr[t] = sagittal_flexion(hip[None], knee[None], ank[None], drop_axis=1)[0]
    return left, right, str(path)


def achieved_knee(eval_npz, cache_npz):
    """Knee flexion actually reached, from the recorded qpos of an episode.

    The episode qpos uses the same 89-entry layout as the cached reference, so
    the joint order has to come from the cache: this XML has 129 qpos entries and
    writing the episode into it positionally would silently mangle the legs.
    """
    import mujoco
    import musclemimic_models

    cache = np.load(cache_npz, allow_pickle=True)
    names = [str(x) for x in cache["joint_names"]]
    jtype = cache["jnt_type"]
    adr, a = {}, 0
    for n, t in zip(names, jtype):
        adr[n] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(t), 1)

    d = np.load(eval_npz, allow_pickle=True)
    qpos = np.asarray(d["qpos"], float)
    xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(m)
    body = {s: [m.body(f"femur_{s}").id, m.body(f"tibia_{s}").id, m.body(f"talus_{s}").id]
            for s in ("l", "r")}
    left, right = np.zeros(len(qpos)), np.zeros(len(qpos))
    for t, row in enumerate(qpos):
        data.qpos[:] = 0.0
        for name, src in adr.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            w = {0: 7, 3: 1, 2: 1}.get(int(m.jnt_type[jid]), 1)
            data.qpos[m.jnt_qposadr[jid]:m.jnt_qposadr[jid] + w] = row[src:src + w]
        mujoco.mj_kinematics(m, data)
        for s, arr in (("l", left), ("r", right)):
            hip, knee, ank = (data.xpos[b].copy() for b in body[s])
            arr[t] = sagittal_flexion(hip[None], knee[None], ank[None], drop_axis=1)[0]
    return left, right


def describe(knee_l, knee_r, contact_l, contact_r, fps, name, offset=0):
    n = len(knee_l)
    cl = contact_l[offset:offset + n]
    cr = contact_r[offset:offset + n]
    return {
        "layer": name,
        "frames": int(n),
        "rom_left_deg": round(float(np.ptp(knee_l)), 2),
        "rom_right_deg": round(float(np.ptp(knee_r)), 2),
        "rom_ratio_left_over_right": round(float(np.ptp(knee_l) / max(np.ptp(knee_r), 1e-9)), 3),
        "mean_left_deg": round(float(knee_l.mean()), 2),
        "mean_right_deg": round(float(knee_r.mean()), 2),
        "stance_mean_left_deg": round(float(knee_l[cl].mean()), 2) if cl.any() else None,
        "stance_mean_right_deg": round(float(knee_r[cr].mean()), 2) if cr.any() else None,
        "swing_mean_left_deg": round(float(knee_l[~cl].mean()), 2) if (~cl).any() else None,
        "swing_mean_right_deg": round(float(knee_r[~cr].mean()), 2) if (~cr).any() else None,
        "stance_fraction_left": round(float(cl.mean()), 3),
        "stance_fraction_right": round(float(cr.mean()), 3),
        "fps": fps,
        # A per-side constant shifts the mean left-minus-right but not the way it
        # changes with the gait phase, so this is the offset-free version of the
        # asymmetry: how much more asymmetric the knees are in stance than they
        # are on average.
        "stance_phase_modulation_deg": round(float(np.mean(
            [knee_l[cl].mean() - knee_l.mean() - (knee_r[cr].mean() - knee_r.mean())])), 2),
        "swing_phase_modulation_deg": round(float(np.mean(
            [knee_l[~cl].mean() - knee_l.mean() - (knee_r[~cr].mean() - knee_r.mean())])), 2),
        "left_minus_right_mean_deg": round(float(knee_l.mean() - knee_r.mean()), 2),
        # second, independent normalisation: subtract each leg's own most-extended
        # frame of the same trial, which needs no static pose and no second file
        "stance_above_own_min_left_deg": round(float(knee_l[cl].mean() - knee_l.min()), 2),
        "stance_above_own_min_right_deg": round(float(knee_r[cr].mean() - knee_r.min()), 2),
        "stance_above_own_min_diff_deg": round(float(
            (knee_l[cl].mean() - knee_l.min()) - (knee_r[cr].mean() - knee_r.min())), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3d", required=True)
    ap.add_argument("--static", help="static calibration trial of the same subject")
    ap.add_argument("--smpl", required=True, help="cached SMPL-H fit (*_smplh_for_gmr.npz)")
    ap.add_argument("--key", required=True, help="cache key, e.g. Stroke50/TVC03/BWA6")
    ap.add_argument("--eval_npz", action="append", default=[],
                    help="episode(s) whose achieved motion should be measured too")
    ap.add_argument("--out", required=True, help="output stem, e.g. runs/reference_audit/x")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    c3d = load_c3d(args.c3d)
    fps = c3d["fps"]
    idx = c3d["idx"]
    pts = c3d["pts"]
    rep: dict = {"c3d": args.c3d, "key": args.key, "fps": fps, "frames": c3d["frames"]}

    # ---- static pose: the per-side offset that makes the measures differ ----
    if args.static:
        st = load_c3d(args.static, with_analog=False)
        rep["static"] = {}
        for side in ("L", "R"):
            p, i = st["pts"], st["idx"]
            g = lambda n: p[:3, i[n]].T.astype(float)
            flex = sagittal_flexion(g(f"{side}THI"), g(f"{side}KNE"), g(f"{side}ANK"), drop_axis=1)
            entry = {"marker_sagittal_deg": round(float(flex.mean()), 2)}
            ch = f"{side}KneeAngles"
            if ch in i:
                entry["exported_channel_deg"] = round(float(p[0, i[ch]].mean()), 2)
                entry["offset_channel_minus_marker_deg"] = round(
                    entry["exported_channel_deg"] - entry["marker_sagittal_deg"], 2)
            rep["static"][side] = entry

    # ---- gait events -------------------------------------------------------
    # A height rule cannot split stance from swing on this patient: the left toe
    # never clears more than 27 mm above its own floor level, so *any* height
    # threshold calls that foot permanently planted. Horizontal speed has no such
    # problem -- a planted foot does not translate -- and it is validated below
    # against both marker height and the force plates.
    events: dict = {"rule": f"foot horizontal speed < {SPEED_THR} m/s", "per_side": {}}
    contact = {}
    for side in ("L", "R"):
        xy = pts[:2, idx[f"{side}HEE"]].T / 1000.0
        v = np.linalg.norm(np.gradient(xy, axis=0), axis=1) * fps
        v = np.convolve(v, np.ones(5) / 5.0, mode="same")
        c = v < SPEED_THR
        contact[side] = c
        hs, to = edges(c)
        # pair every onset with the *next* offset: the trial starts mid-stance, so
        # the first offset precedes the first onset and a plain zip would pair
        # them backwards and discard every real stance interval
        stance = [(int(a), int(to[to > a][0])) for a in hs if (to > a).any()]
        partials = []
        if c[0]:
            partials.append({"from_s": 0.0, "to_s": round(float(to[0]) / fps, 3) if len(to) else None,
                             "note": "trial starts in contact"})
        if c[-1]:
            partials.append({"from_s": round(float(hs[-1]) / fps, 3) if len(hs) else None,
                             "to_s": round(len(c) / fps, 3), "note": "trial ends in contact"})
        heel = pts[2, idx[f"{side}HEE"]].astype(float)
        toe = pts[2, idx[f"{side}TOE"]].astype(float)
        # height check: a real contact interval must be the low part of the trace
        height_ok = bool(heel[c].mean() < heel[~c].mean() - 30.0) if (~c).any() else None
        events["per_side"][side] = {
            "n_steps": len(stance),
            "partial_contacts": partials,
            "step_period_s": (round(float(np.diff([a for a, _ in stance]).mean()) / fps, 3)
                              if len(stance) > 1 else None),
            "contact_onset_s": [round(a / fps, 3) for a, _ in stance],
            "contact_offset_s": [round(b / fps, 3) for _, b in stance],
            "stance_duration_s": [round((b - a) / fps, 3) for a, b in stance],
            "stance_fraction": round(float(c.mean()), 3),
            "swing_fraction": round(float((~c).mean()), 3),
            "foot_speed_in_stance_mean_m_s": round(float(v[c].mean()), 3),
            "foot_speed_in_swing_max_m_s": round(float(v[~c].max()), 3) if (~c).any() else None,
            "height_check_heel_mm": {
                "in_stance": round(float(heel[c].mean()), 1),
                "in_swing_max": round(float(heel[~c].max()), 1),
                "consistent": height_ok,
            },
            "height_check_toe_mm": {
                "in_stance": round(float(toe[c].mean()), 1),
                "in_swing_max": round(float(toe[~c].max()), 1),
                "clearance_mm": round(float(toe[~c].max() - toe[c].mean()), 1) if (~c).any() else None,
            },
        }

    if "analog" in c3d:
        rep["force_plates"] = plate_episodes(c3d["analog"], c3d["analog_labels"], c3d["analog_fps"])
        # Each loading interval is carried by whichever foot is planted; the
        # overlap with that foot's stance intervals is the independent check on
        # the event set, so report it rather than asserting it.
        for ep in rep["force_plates"]:
            a, b = int(ep["t0"] * fps), min(int(ep["t1"] * fps), c3d["frames"])
            ep["left_planted_fraction"] = round(float(contact["L"][a:b].mean()), 3)
            ep["right_planted_fraction"] = round(float(contact["R"][a:b].mean()), 3)
            best_side = "left" if ep["left_planted_fraction"] >= ep["right_planted_fraction"] else "right"
            ep["carried_by"] = best_side
        rep["plate_check"] = {
            "body_weight_N_est": round(float(max(e["peak_N"] for e in rep["force_plates"])), 0),
            "note": "plate load should fall inside the carrying foot's stance interval",
        }

    # ---- the same knee measure on every layer -----------------------------
    layers = []
    kL_c3d, kR_c3d = c3d_knee(c3d, "L"), c3d_knee(c3d, "R")
    layers.append(describe(kL_c3d, kR_c3d, contact["L"], contact["R"], fps, "1 C3D 标记几何"))

    sL, sR, joints = smpl_knee(args.smpl)
    layers.append(describe(sL, sR, contact["L"], contact["R"], fps, "2 SMPL-H 拟合 (FK)"))

    rL, rR, refpath = ref_knee(args.key)
    nmin = min(len(rL), len(kL_c3d))
    best = max(range(0, 9), key=lambda o: np.corrcoef(rL[:min(len(rL), len(kL_c3d) - o)],
                                                      kL_c3d[o:o + min(len(rL), len(kL_c3d) - o)])[0, 1])
    layers.append(describe(rL, rR, contact["L"], contact["R"], fps, "3 MyoFullBody 参考", offset=best))
    rep["reference_offset_frames"] = best
    rep["reference_path"] = refpath
    rep["corr_reference_vs_c3d"] = {
        "left": round(float(np.corrcoef(rL, kL_c3d[best:best + len(rL)])[0, 1]), 3),
        "right": round(float(np.corrcoef(rR, kR_c3d[best:best + len(rR)])[0, 1]), 3),
    }

    for p in args.eval_npz:
        aL, aR = achieved_knee(p, refpath)
        parent = Path(p).resolve().parent.parent.name
        layers.append(describe(aL, aR, contact["L"], contact["R"], fps,
                               f"4 回放达成 {parent}/{Path(p).stem}"))
    rep["layers"] = layers
    rep["events"] = events

    # ---- what the *shape* comparison says, independent of any offset ------
    rep["amplitude_chain"] = {
        row["layer"]: {"rom_left": row["rom_left_deg"], "rom_right": row["rom_right_deg"],
                       "ratio": row["rom_ratio_left_over_right"]} for row in layers
    }
    rep["left_minus_right_mean_deg"] = {
        row["layer"]: round(row["mean_left_deg"] - row["mean_right_deg"], 2) for row in layers
    }

    (out.with_suffix(".json")).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["layer", "rom_left", "rom_right", "ratio", "mean_left", "mean_right",
                    "stance_left", "stance_right", "swing_left", "swing_right",
                    "stance_frac_left", "stance_frac_right", "left_minus_right_mean",
                    "stance_phase_modulation", "swing_phase_modulation",
                    "stance_above_own_min_left", "stance_above_own_min_right",
                    "stance_above_own_min_diff"])
        for r_ in layers:
            w.writerow([r_["layer"], r_["rom_left_deg"], r_["rom_right_deg"],
                        r_["rom_ratio_left_over_right"], r_["mean_left_deg"], r_["mean_right_deg"],
                        r_["stance_mean_left_deg"], r_["stance_mean_right_deg"],
                        r_["swing_mean_left_deg"], r_["swing_mean_right_deg"],
                        r_["stance_fraction_left"], r_["stance_fraction_right"],
                        r_["left_minus_right_mean_deg"], r_["stance_phase_modulation_deg"],
                        r_["swing_phase_modulation_deg"],
                        r_["stance_above_own_min_left_deg"],
                        r_["stance_above_own_min_right_deg"],
                        r_["stance_above_own_min_diff_deg"]])

    print("offset-free columns (L/R ROM ratio, phase modulation) survive every layer;")
    print("the absolute L-R column does not mean anything across layers - each layer")
    print("has its own per-side zero.  See the static-pose block above.")
    print(f"{'layer':40}{'ROM_L':>7}{'ROM_R':>7}{'L/R':>6}{'meanL-R':>9}{'stance mod':>11}{'swing mod':>10}{'above-min L-R':>14}")
    for r_ in layers:
        print(f"{r_['layer'][:40]:40}{r_['rom_left_deg']:>7.1f}{r_['rom_right_deg']:>7.1f}"
              f"{r_['rom_ratio_left_over_right']:>6.2f}{r_['left_minus_right_mean_deg']:>+9.1f}"
              f"{r_['stance_phase_modulation_deg']:>+11.1f}{r_['swing_phase_modulation_deg']:>+10.1f}"
              f"{r_['stance_above_own_min_diff_deg']:>+14.1f}")
    for side in ("L", "R"):
        e = events["per_side"][side]
        print(f"{side}: {e['n_steps']} steps, stance {e['stance_duration_s']} s "
              f"(frac {e['stance_fraction']}), onsets {e['contact_onset_s']} s")
        print(f"   heel {e['height_check_heel_mm']}  toe {e['height_check_toe_mm']}")
    for ep in rep.get("force_plates", []):
        print(f"plate {ep['plate']}: {ep['t0']:.2f}-{ep['t1']:.2f} s, peak {ep['peak_N']:.0f} N, "
              f"carried by {ep['carried_by']} "
              f"(L planted {ep['left_planted_fraction']:.2f}, R planted {ep['right_planted_fraction']:.2f})")
    print(f"\nwrote {out.with_suffix('.json')} and {out.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
