"""Split the left foot's forward travel by whether it was loaded at that frame.

The previous analysis merged brief unloadings into one long "stance" and then
reported a single slip number, which cannot say *when* the foot moved.  This
keeps every frame's raw vertical force and attributes each frame's forward
increment to one of three states:

    loaded      force > 20 N at that frame            -> sliding under load
    low         not loaded but still near the floor   -> shuffle / re-step
    airborne    not loaded and clearly off the floor  -> a real swing

Only the first bucket is a contact problem; the third is how walking is supposed
to transport the foot.  Net forward displacement per interval is reported next
to the split, so the shares can be read directly.

    .venv/bin/python scripts/left_foot_slip_split.py \\
        --npz runs/patient_import/Stroke50/TVC03/BWA6/stochastic/stochastic_seed0.npz \\
        --out runs/reference_audit/left_slip_split
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step_alignment import Kinematics, joint_map, merged_runs  # noqa: E402

CACHE = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr/Stroke50/TVC03/BWA6.npz"
FORCE_N = 20.0
AIRBORNE_M = 0.03          # above the foot's own floor level


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cache = np.load(CACHE, allow_pickle=True)
    adr = joint_map(cache["joint_names"], cache["jnt_type"])
    kin = Kinematics()
    ref_q = np.asarray(cache["qpos"], float)
    ref_feet, _ = kin.run(ref_q, adr)

    rows = []
    curves = {}
    for path in args.npz:
        ev = np.load(path, allow_pickle=True)
        t = np.asarray(ev["time"], float)
        dt = float(np.median(np.diff(t)))
        name = f"{Path(path).resolve().parent.parent.name}/{Path(path).stem}"
        feet, _ = kin.run(np.asarray(ev["qpos"], float), adr)

        for side, (kh, kt) in (("left", (0, 2)), ("right", (1, 3))):
            force = np.asarray(ev[f"contact_{side}_force"], float)
            heel_x, toe_x = feet[:, kh, 0], feet[:, kt, 0]
            z = np.minimum(feet[:, kh, 2], feet[:, kt, 2])
            floor = float(np.percentile(z, 10))
            loaded = force > FORCE_N
            low = (~loaded) & (z <= floor + AIRBORNE_M)
            air = (~loaded) & (z > floor + AIRBORNE_M)

            # intervals: same-side loaded onsets from the merged rule, so the
            # boundaries match the step table already published
            on = merged_runs(force > FORCE_N, dt)
            bounds = [a for a, _ in on] + [len(t) - 1]
            curves.setdefault(name, {})[side] = dict(
                t=t, heel=heel_x, toe=toe_x, force=force, z=z, floor=floor,
                loaded=loaded, low=low, air=air)

            d_heel = np.diff(heel_x)
            d_toe = np.diff(toe_x)
            for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
                if b - a < 10:
                    continue
                # increment i is x[i+1]-x[i]; classify it by the state at frame i
                seg = slice(a, b - 1)
                lmask = loaded[a:b - 1]
                lolmask = low[a:b - 1]
                airmask = air[a:b - 1]

                def total(d, mask):
                    return float(d[seg][mask].sum()) if mask.any() else 0.0

                cycle = {
                    "episode": name, "side": side, "cycle": k,
                    "t0_s": round(float(t[a]), 2), "t1_s": round(float(t[b]), 2),
                    "duration_s": round(float(b - a) * dt, 2),
                    "net_heel_m": round(float(heel_x[b] - heel_x[a]), 3),
                    "net_toe_m": round(float(toe_x[b] - toe_x[a]), 3),
                    "loaded_heel_m": round(total(d_heel, lmask), 3),
                    "loaded_toe_m": round(total(d_toe, lmask), 3),
                    "low_heel_m": round(total(d_heel, lolmask), 3),
                    "low_toe_m": round(total(d_toe, lolmask), 3),
                    "air_heel_m": round(total(d_heel, airmask), 3),
                    "air_toe_m": round(total(d_toe, airmask), 3),
                    "loaded_frame_fraction": round(float(loaded[a:b].mean()), 3),
                    "low_frame_fraction": round(float(low[a:b].mean()), 3),
                    "air_frame_fraction": round(float(air[a:b].mean()), 3),
                    "force_in_low_mean_N": round(float(force[a:b][low[a:b]].mean()), 1)
                    if low[a:b].any() else None,
                    "force_in_low_p95_N": round(float(np.percentile(force[a:b][low[a:b]], 95)), 1)
                    if low[a:b].any() else None,
                    "lift_in_air_mm": round(float(1000 * (z[a:b][air[a:b]].max() - floor)), 0)
                    if air[a:b].any() else None,
                    # height above the floor in each bucket: this is what tells a
                    # slide (0 mm, loaded) from a low swing (few cm, unloaded)
                    "height_loaded_mm_median": round(float(1000 * (np.median(z[a:b][loaded[a:b]]) - floor)), 1)
                    if loaded[a:b].any() else None,
                    "height_low_mm_median": round(float(1000 * (np.median(z[a:b][low[a:b]]) - floor)), 1)
                    if low[a:b].any() else None,
                    "n_force_dips": int(np.sum(loaded[a:b][:-1] & ~loaded[a:b][1:])),
                    "mean_force_loaded_N": round(float(force[a:b][loaded[a:b]].mean()), 1)
                    if loaded[a:b].any() else None,
                    "slip_speed_loaded_m_s": round(
                        float(np.abs(d_heel[seg][lmask]).sum() / max(lmask.sum() * dt, 1e-9)), 3),
                }
                cyc = cycle["net_heel_m"]
                if abs(cyc) > 1e-6:
                    cycle["loaded_share_of_net"] = round(cycle["loaded_heel_m"] / cyc, 3)
                    cycle["low_share_of_net"] = round(cycle["low_heel_m"] / cyc, 3)
                    cycle["air_share_of_net"] = round(cycle["air_heel_m"] / cyc, 3)
                else:
                    cycle["loaded_share_of_net"] = cycle["low_share_of_net"] = \
                        cycle["air_share_of_net"] = None
                rows.append(cycle)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"cycles": rows}, indent=1, ensure_ascii=False))
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    hdr = (f"{'episode':30}{'side':6}{'cycle':>6}{'duration':>9}{'net heel':>10}"
           f"{'loaded':>9}{'low':>8}{'air':>8}{'loaded%':>9}{'dips':>6}")
    print(hdr)
    for r in rows:
        share = r["loaded_share_of_net"]
        print(f"{r['episode'][:30]:30}{r['side']:6}{r['cycle']:>6}{r['duration_s']:>9.2f}"
              f"{r['net_heel_m']:>10.3f}{r['loaded_heel_m']:>9.3f}{r['low_heel_m']:>8.3f}"
              f"{r['air_heel_m']:>8.3f}{(100 * share if share is not None else float('nan')):>8.0f}%"
              f"{r['n_force_dips']:>6}")
    print(f"\nwrote {out.with_suffix('.json')} and .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
