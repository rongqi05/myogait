#!/usr/bin/env python3
"""Decompose the right-knee "time to most extended" error into rhythm vs process.

For every right-foot stance of a replay the mismatch against the patient has two
separable pieces:

    dt_min = (t_HS_sim - t_HS_patient)                       # step-timing (rhythm) error
           + [(t_min_sim - t_HS_sim) - (t_min_patient - t_HS_patient)]   # extension-process error

The first term says the whole step happened early/late; the second says the knee
took a different time to reach its most extended point *after* touchdown.  A
policy that reproduces the patient's knee shape but walks out of phase fails on
term 1; a policy in phase but with a slow/stiff knee fails on term 2.

Alignment protocol (same as ``analyze_knee80_finetune.py``):

* patient stance onsets/durations come from the audited C3D windows
  (``runs/right_knee_samewindow/samewindow.json``), mapped onto the replay clock
  with the reference/C3D frame ratio (no time stretching);
* replay stance onsets come from the replay's own right-foot vertical force
  (> 20 N, gaps < 0.15 s merged, intervals < 0.10 s dropped);
* a patient window is only used when the replay has a matching onset within
  0.35 s, so a truncated episode reports fewer windows instead of a fake match.

Usage::

    PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python \
        scripts/knee_timing_decomposition.py --arms obs2421_200:runs/obs2421/at199 \
        arm2a_400:runs/arm2a/at399
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_reference_fix import episodes

FORCE_N = 20.0
MERGE_GAP_S = 0.15
MIN_STANCE_S = 0.10
MATCH_TOL_S = 0.35
CONTROL_DT = 0.01


def patient_windows(path: Path) -> tuple[list[list[float]], list[float]]:
    d = json.loads(path.read_text())
    windows = [list(w) for w in d["windows_from_patient_s"]]
    times = list(d["layers"][0]["time_per_window"])
    return windows, times


def sim_stance_onsets(force: np.ndarray, dt: float):
    mask = np.zeros(len(force), bool)
    segs = []
    for a, b in episodes(force > FORCE_N, dt, MERGE_GAP_S, MIN_STANCE_S):
        mask[a : b + 1] = True
        segs.append((a, b))
    return segs


def analyse_episode(npz_path: Path, windows, patient_times, scale: float) -> dict:
    d = np.load(npz_path)
    t = np.asarray(d["time"], float)
    knee = np.degrees(np.asarray(d["qpos"], float)[:, 66])
    force = np.asarray(d["contact_right_force"], float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else CONTROL_DT
    segs = sim_stance_onsets(force, dt)

    rows = []
    for (wa, wb), t_pat in zip(windows, patient_times):
        t_hs_pat = wa * scale                      # patient onset on the replay clock
        if not segs:
            continue
        onsets = np.array([t[s[0]] for s in segs])
        k = int(np.argmin(np.abs(onsets - t_hs_pat)))
        if abs(onsets[k] - t_hs_pat) > MATCH_TOL_S:
            continue
        a, b = segs[k]
        seg = knee[a : b + 1]
        if len(seg) < 30:
            continue
        t_hs_sim = float(t[a])
        t_min_sim_rel = float(np.argmin(seg)) * dt
        term1 = t_hs_sim - t_hs_pat
        term2 = t_min_sim_rel - t_pat
        rows.append({
            "window": [round(wa, 2), round(wb, 2)],
            "t_hs_patient": round(t_hs_pat, 3),
            "t_hs_sim": round(t_hs_sim, 3),
            "term1_rhythm_s": round(term1, 3),
            "t_min_patient_rel": round(float(t_pat), 3),
            "t_min_sim_rel": round(t_min_sim_rel, 3),
            "term2_process_s": round(term2, 3),
            "delta_t_min_s": round(term1 + term2, 3),
        })
    return {"windows": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="label:dir (dir contains stochastic/seed*.npz)")
    ap.add_argument("--windows_json", default="runs/right_knee_samewindow/samewindow.json")
    ap.add_argument("--out", default="runs/knee_timing_decomposition.json")
    args = ap.parse_args()

    wj = json.loads(Path(args.windows_json).read_text())
    windows = [list(w) for w in wj["windows_from_patient_s"]]
    patient_times = list(wj["layers"][0]["time_per_window"])
    c3d_frames = int(round(float(wj["c3d_duration_s"]) * 100.0))
    ref_frames = 676  # BWA6_knee80.npz
    scale = ref_frames / float(c3d_frames)

    report = {"scale_patient_to_replay": round(scale, 5),
              "patient_windows": windows, "patient_t_min_rel": patient_times, "arms": {}}
    print(f"patient->replay scale {scale:.5f}; patient t_min_rel {patient_times}")
    for spec in args.arms:
        label, d = spec.split(":", 1)
        arm_rows = []
        for seed in range(8):
            f = Path(d) / "stochastic" / f"stochastic_seed{seed}.npz"
            if not f.exists():
                continue
            meta = json.loads(f.with_suffix(".json").read_text())
            ep = analyse_episode(f, windows, patient_times, scale)
            for r in ep["windows"]:
                r["seed"] = seed
                r["reason"] = meta["reason"]
                arm_rows.append(r)
        if not arm_rows:
            print(f"{label}: no matched windows")
            continue
        t1 = np.array([abs(r["term1_rhythm_s"]) for r in arm_rows])
        t2 = np.array([abs(r["term2_process_s"]) for r in arm_rows])
        tt = np.array([abs(r["delta_t_min_s"]) for r in arm_rows])
        rep = {
            "n_windows": int(len(arm_rows)),
            "abs_term1_rhythm_mean": round(float(t1.mean()), 3),
            "abs_term1_rhythm_median": round(float(np.median(t1)), 3),
            "abs_term2_process_mean": round(float(t2.mean()), 3),
            "abs_term2_process_median": round(float(np.median(t2)), 3),
            "abs_delta_t_min_mean": round(float(tt.mean()), 3),
            "abs_delta_t_min_median": round(float(np.median(tt)), 3),
            "signed_term1_mean": round(float(np.mean([r["term1_rhythm_s"] for r in arm_rows])), 3),
            "signed_term2_mean": round(float(np.mean([r["term2_process_s"] for r in arm_rows])), 3),
            "windows": arm_rows,
        }
        report["arms"][label] = rep
        print(f"\n{label}: n={rep['n_windows']} windows")
        print(f"  |rhythm  (t_HS)      | mean {rep['abs_term1_rhythm_mean']:.3f} s "
              f"median {rep['abs_term1_rhythm_median']:.3f} s  (signed {rep['signed_term1_mean']:+.3f})")
        print(f"  |process (t_min-t_HS)| mean {rep['abs_term2_process_mean']:.3f} s "
              f"median {rep['abs_term2_process_median']:.3f} s  (signed {rep['signed_term2_mean']:+.3f})")
        print(f"  |delta t_min         | mean {rep['abs_delta_t_min_mean']:.3f} s "
              f"median {rep['abs_delta_t_min_median']:.3f} s")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print("\nwrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
