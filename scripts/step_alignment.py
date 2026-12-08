#!/usr/bin/env python3
"""Put every step's distance and posture side by side, for three episodes.

One experiment, three questions, all answered from data already recorded:

  1  Why does the model cover more ground?  Per same-side pair of footfalls
     (contact force decides the events): cycle period, forward distance between
     the two foot placements, and how far the pelvis travelled in between.
  2  Is the left foot dragging, sliding, or rolling over the forefoot?  Inside
     each loaded interval, compare the heel's and the toe's forward positions.
     A rolling foot keeps its front planted; a sliding foot moves both markers
     by the same amount; a dragging foot is simply not loaded.
  3  Where does the right knee lose the reference?  Split by the verified events
     and compare the reference and the playback knee in stance (extension) and
     in swing (flexion peak), including when each extremum happens.

The decision this supports: if the extra distance is longer foot placements with
little slip, look at forward-velocity and foot-placement tracking; if it happens
with the foot loaded and moving, look at foot-ground contact and the stance
action instead.

    .venv/bin/python scripts/step_alignment.py \\
        --npz runs/patient_import/Stroke50/TVC03/BWA6/stochastic/stochastic_seed0.npz \\
        --npz runs/patient_import/Stroke50/TVC03/BWA6/stochastic/stochastic_seed1.npz \\
        --npz runs/finetune_eval/TVC03_ft_lr5e-5/stochastic/stochastic_seed0.npz \\
        --key Stroke50/TVC03/BWA6 --out runs/reference_audit/step_alignment
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SITES = ("l_foot", "r_foot", "l_toes", "r_toes")     # heel / toe per side
FORCE_N = 20.0
MERGE_GAP_S = 0.15
MIN_STANCE_S = 0.10


def joint_map(names, jtype):
    adr, a = {}, 0
    for n, t in zip(names, jtype):
        adr[str(n)] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(t), 1)
    return adr


class Kinematics:
    """Foot-site and pelvis positions for a qpos sequence, on the stock model."""

    def __init__(self):
        import mujoco
        import musclemimic_models

        self.mujoco = mujoco
        xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.sites = {s: self.m.site(f"{s}_touch").id for s in SITES}
        self.pelvis = self.m.body("pelvis").id

    def run(self, qpos, adr):
        mujoco = self.mujoco
        m, d = self.m, self.d
        n = len(qpos)
        feet = np.zeros((n, 4, 3))
        pelvis = np.zeros((n, 3))
        for i, row in enumerate(qpos):
            d.qpos[:] = 0.0
            for name, src in adr.items():
                jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
                if jid < 0:
                    continue
                w = {0: 7, 3: 1, 2: 1}.get(int(m.jnt_type[jid]), 1)
                at = m.jnt_qposadr[jid]
                d.qpos[at:at + w] = row[src:src + w]
            mujoco.mj_kinematics(m, d)
            for k, s in enumerate(SITES):
                feet[i, k] = d.site_xpos[self.sites[s]]
            pelvis[i] = d.xpos[self.pelvis]
        return feet, pelvis


def merged_runs(mask, dt, gap_s=MERGE_GAP_S, min_s=MIN_STANCE_S):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs, s, prev = [], idx[0], idx[0]
    for k in idx[1:]:
        if k != prev + 1:
            runs.append([s, prev])
            s = k
        prev = k
    runs.append([s, prev])
    out = [runs[0]]
    for a, b in runs[1:]:
        if (a - out[-1][1]) * dt <= gap_s:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out if (b - a + 1) * dt >= min_s]


def height_contact(feet, side, dt):
    """Reference has no forces; use the lowest of heel and toe against its own floor."""
    k_heel, k_toe = (0, 2) if side == "left" else (1, 3)
    h = np.minimum(feet[:, k_heel, 2], feet[:, k_toe, 2])
    base = float(np.percentile(h, 10))
    down, mask = False, np.zeros(len(h), bool)
    for i, v in enumerate(h):
        down = (v <= base + 0.015) if not down else (v <= base + 0.025)
        mask[i] = down
    return merged_runs(mask, dt)


def analyse(feet, pelvis, onsets, side, dt, name):
    """Per-step distance accounting for one side."""
    kh, kt = (0, 2) if side == "left" else (1, 3)
    rows = []
    for (s0, e0), (s1, e1) in zip(onsets[:-1], onsets[1:]):
        stride = float(feet[s1, kh, 0] - feet[s0, kh, 0])
        pelvis_dx = float(pelvis[s1, 0] - pelvis[s0, 0])
        heel_dx = float(feet[e0, kh, 0] - feet[s0, kh, 0])
        toe_dx = float(feet[e0, kt, 0] - feet[s0, kt, 0])
        rows.append({
            "episode": name, "side": side,
            "onset_s": round(float(s0 * dt), 2),
            "period_s": round(float((s1 - s0) * dt), 3),
            "stride_m": round(stride, 3),
            "pelvis_travel_m": round(pelvis_dx, 3),
            "stance_s": round(float((e0 - s0 + 1) * dt), 3),
            "stance_heel_slip_m": round(heel_dx, 3),
            "stance_toe_slip_m": round(toe_dx, 3),
            "stance_slip_m": round(max(heel_dx, toe_dx, key=abs), 3),
            "slip_fraction_of_stride": round(float(max(heel_dx, toe_dx, key=abs) / stride), 3)
            if abs(stride) > 1e-6 else None,
            "stride_minus_pelvis_m": round(stride - pelvis_dx, 3),
        })
    return rows


def knee_phase(knee, ref_knee, onsets, side, dt, name):
    """Stance extension and swing peak for the playback and the reference."""
    out = []
    for k, (s0, e0) in enumerate(onsets):
        nxt = onsets[k + 1][0] if k + 1 < len(onsets) else len(knee)
        st = slice(s0, e0 + 1)
        sw = slice(e0 + 1, nxt)
        if sw.stop - sw.start < 5:
            continue
        rec = {"episode": name, "side": side, "onset_s": round(float(s0 * dt), 2)}
        for tag, series in (("playback", knee), ("reference", ref_knee)):
            if series is None:
                continue
            a = series[st]
            b = series[sw]
            rec[f"{tag}_stance_min_deg"] = round(float(a.min()), 1)
            rec[f"{tag}_stance_min_at_s"] = round(float((st.start + int(a.argmin())) * dt), 2)
            rec[f"{tag}_swing_peak_deg"] = round(float(b.max()), 1)
            rec[f"{tag}_swing_peak_at_s"] = round(float((sw.start + int(b.argmax())) * dt), 2)
        if "playback_stance_min_deg" in rec and "reference_stance_min_deg" in rec:
            rec["stance_min_error_deg"] = round(rec["playback_stance_min_deg"]
                                                - rec["reference_stance_min_deg"], 1)
            rec["swing_peak_error_deg"] = round(rec["playback_swing_peak_deg"]
                                                - rec["reference_swing_peak_deg"], 1)
            rec["swing_peak_lag_s"] = round(rec["playback_swing_peak_at_s"]
                                            - rec["reference_swing_peak_at_s"], 2)
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", action="append", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_dir", default=str(Path.home() / ".musclemimic/caches/AMASS"))
    args = ap.parse_args()

    cache = Path(args.cache_dir) / "MyoFullBody/gmr" / f"{args.key}.npz"
    ref = np.load(cache, allow_pickle=True)
    ref_adr = joint_map(ref["joint_names"], ref["jnt_type"])
    kin = Kinematics()
    ref_feet, ref_pelvis = kin.run(np.asarray(ref["qpos"], float), ref_adr)
    rL = np.degrees(np.asarray(ref["qpos"], float)[:, ref_adr["knee_angle_l"]])
    rR = np.degrees(np.asarray(ref["qpos"], float)[:, ref_adr["knee_angle_r"]])

    report = {"key": args.key, "cache": str(cache), "episodes": {}}
    steps, knees = [], []

    dt = 0.01
    ref_onsets = {"left": height_contact(ref_feet, "left", dt),
                  "right": height_contact(ref_feet, "right", dt)}
    for side, kn in (("left", rL), ("right", rR)):
        steps += analyse(ref_feet, ref_pelvis, ref_onsets[side], side, dt, "参考")
        knees += knee_phase(kn, None, ref_onsets[side], side, dt, "参考")

    for path in args.npz:
        ev = np.load(path, allow_pickle=True)
        qpos = np.asarray(ev["qpos"], float)
        t = np.asarray(ev["time"], float)
        dt_e = float(np.median(np.diff(t)))
        body = f"{Path(path).resolve().parent.parent.name}/{Path(path).stem}"
        feet, pelvis = kin.run(qpos, ref_adr)
        kL = np.degrees(qpos[:, ref_adr["knee_angle_l"]])
        kR = np.degrees(qpos[:, ref_adr["knee_angle_r"]])
        ep = {}
        onsets = {}
        for side in ("left", "right"):
            mask = np.asarray(ev[f"contact_{side}_force"], float) > FORCE_N
            onsets[side] = merged_runs(mask, dt_e)
            rows = analyse(feet, pelvis, onsets[side], side, dt_e, body)
            steps += rows
            ep[side] = rows
        off = int(np.clip(np.argmax([np.corrcoef(kL[o:o + len(rL)], rL[:len(kL) - o])[0, 1]
                                     if len(kL) - o > 50 else -2 for o in range(0, 9)]), 0, 8))
        for side, k, rk in (("left", kL, rL), ("right", kR, rR)):
            rows = knee_phase(k, np.concatenate([np.full(off, np.nan), rk])[:len(k)], onsets[side],
                              side, dt_e, body)
            knees += rows
            ep[side + "_knee"] = rows
        ep["reference_offset_frames"] = off
        ep["forward_speed_m_s"] = round(float(np.linalg.norm(np.diff(ev["root_pos"][:, :2], axis=0),
                                                             axis=1).mean() / dt_e), 3)
        report["episodes"][body] = ep

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1, ensure_ascii=False))

    step_keys = ["episode", "side", "onset_s", "period_s", "stride_m", "pelvis_travel_m",
                 "stance_s", "stance_heel_slip_m", "stance_toe_slip_m", "stance_slip_m",
                 "slip_fraction_of_stride", "stride_minus_pelvis_m"]
    with open(out.with_suffix(".steps.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=step_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(steps)

    knee_keys = ["episode", "side", "onset_s", "playback_stance_min_deg", "reference_stance_min_deg",
                 "playback_swing_peak_deg", "reference_swing_peak_deg", "stance_min_error_deg",
                 "swing_peak_error_deg", "swing_peak_lag_s"]
    with open(out.with_suffix(".knee.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=knee_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(knees)

    print(f"{'episode / side':42}{'period':>7}{'stride':>8}{'pelvis':>8}{'heel slip':>10}"
          f"{'toe slip':>9}{'slip/stride':>12}")
    for r in steps:
        sf = r["slip_fraction_of_stride"]
        print(f"{(r['episode'] + ' ' + r['side'])[:42]:42}{r['period_s']:>7.2f}{r['stride_m']:>8.3f}"
              f"{r['pelvis_travel_m']:>8.3f}{r['stance_heel_slip_m']:>10.3f}"
              f"{r['stance_toe_slip_m']:>9.3f}{(sf if sf is not None else float('nan')):>12.2f}")
    print()
    print(f"{'episode / side':30}{'stance min pb/ref':>20}{'swing peak pb/ref':>20}{'lag s':>8}")
    for r in knees:
        if "stance_min_error_deg" not in r:
            continue
        print(f"{(r['episode'] + ' ' + r['side'])[:30]:30}"
              f"{r['playback_stance_min_deg']:>9.0f} /{r['reference_stance_min_deg']:>8.0f}"
              f"{r['playback_swing_peak_deg']:>12.0f} /{r['reference_swing_peak_deg']:>6.0f}"
              f"{r['swing_peak_lag_s']:>8.2f}")
    print(f"\nwrote {out.with_suffix('.json')}, .steps.csv, .knee.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
