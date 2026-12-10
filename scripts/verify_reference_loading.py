#!/usr/bin/env python3
"""Prove that the evaluation entry actually loads the reference we think it does.

Two failure modes are cheap here and expensive later: the motion key silently
resolving to a different file, and the reference being cached from an older run.
So for each key this prints

    the resolved trajectory path the environment is holding,
    its sha256,
    the number of frames and the sampling rate,
    the right-knee curve read out of the loaded trajectory cache (per-frame qpos),

and then asserts the two numbers we care about: the baseline still has its 8.9 deg
of right-knee range, and the variant has the 17.6 deg it was retargeted for.

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/verify_reference_loading.py \\
            --key Stroke50/TVC03/BWA6 Stroke50/TVC03/BWA6_knee80
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _digest(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(np.round(np.asarray(arr, dtype=np.float64), 6))
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", nargs="+", default=["Stroke50/TVC03/BWA6",
                                                "Stroke50/TVC03/BWA6_knee80"])
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--out", default="runs/reference_loading/verify.json")
    args = ap.parse_args()

    import logging

    import mujoco

    from _env_builder import build_eval_bundle, env_model

    amass = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
    # The loader reports which cache file it hit; capture it instead of guessing.
    class _Cap(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines: list[str] = []

        def emit(self, record):
            msg = record.getMessage()
            if "retargeted motion file at" in msg:
                self.lines.append(msg)

    cap = _Cap()
    logging.getLogger().addHandler(cap)

    rows = []
    for key in args.key:
        cap.lines.clear()
        bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=key)
        env = bundle.env
        model = env_model(env)

        qpos = np.asarray(env.th.traj.data.qpos, float)          # what the env holds
        knee_adr = int(model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_r")])
        knee = np.degrees(qpos[:, knee_adr])

        # Which cache file does the in-memory trajectory actually equal?
        candidates, matches = [], []
        for cand in sorted(amass.glob(f"{Path(key).parent.name}/{Path(key).name}.npz")) + \
                sorted(amass.glob("Stroke50/TVC03/*.npz")):
            fq = np.asarray(np.load(cand, allow_pickle=True)["qpos"], float)
            same = fq.shape == qpos.shape and np.allclose(fq, qpos, atol=1e-6)
            candidates.append({"path": str(cand), "sha256": sha256(cand),
                               "frames": int(fq.shape[0]), "equals_loaded": bool(same)})
            if same:
                matches.append(str(cand))
        expected = amass / f"{key}.npz"
        logged = cap.lines[-1].split("retargeted motion file at ")[-1].split(". Loading")[0] \
            if cap.lines else None

        row = {
            "key": key,
            "loader_reported_path": logged,
            "expected_path": str(expected),
            "loaded_matches": matches,
            "loaded_matches_expected": str(expected) in matches,
            "n_candidates_checked": len(candidates),
            "loaded_sha256": sha256(Path(matches[0])) if matches else None,
            "loaded_qpos_digest": _digest(qpos),
            "frames": int(qpos.shape[0]),
            "traj_dt": float(env.th.traj_dt),
            "control_dt": float(env.dt),
            "knee_angle_r_qpos_addr": knee_adr,
            "knee_min_deg": round(float(knee.min()), 3),
            "knee_max_deg": round(float(knee.max()), 3),
            "knee_rom_deg": round(float(knee.max() - knee.min()), 3),
            "first_knee_deg": round(float(knee[0]), 3),
            "candidates": candidates,
        }
        prov = amass / f"{key}_provenance.json"
        if prov.exists():
            row["provenance"] = json.loads(prov.read_text())
        rows.append(row)
        print(f"\n{key}")
        print(f"  loader said : {logged}")
        print(f"  content ==  : {matches}")
        print(f"  sha256      : {row['loaded_sha256']}")
        print(f"  frames      : {row['frames']} @ {row['traj_dt']*1000:.1f} ms "
              f"(control {row['control_dt']*1000:.1f} ms)")
        print(f"  knee_angle_r : {row['knee_min_deg']:.2f}..{row['knee_max_deg']:.2f} deg "
              f"ROM {row['knee_rom_deg']:.2f}")

    logging.getLogger().removeHandler(cap)

    # Expected right-knee ROM per reference key, so a single-key check is still
    # meaningful (and a wrong file -- e.g. 8.9 deg when 17.6 was asked for -- fails).
    EXPECTED_ROM = {"BWA6": 8.90, "BWA6_knee30": 15.31, "BWA6_knee80": 17.61}

    def expect_rom(key: str) -> float | None:
        return EXPECTED_ROM.get(Path(key).name)

    base, var = rows[0], rows[1] if len(rows) > 1 else None
    checks = {}
    for row in rows:
        exp = expect_rom(row["key"])
        name = Path(row["key"]).name
        checks[f"{name}_loaded_from_amass"] = row["loaded_matches_expected"]
        if exp is not None:
            checks[f"{name}_rom_matches_{exp}"] = abs(row["knee_rom_deg"] - exp) < 0.5
    if var is not None:
        checks.update({
            "distinct_content": base["loaded_qpos_digest"] != var["loaded_qpos_digest"],
            "same_frame_count": base["frames"] == var["frames"],
            "same_control_dt": abs(base["control_dt"] - var["control_dt"]) < 1e-9,
            "knee_qpos_addr_identical": base["knee_angle_r_qpos_addr"] == var["knee_angle_r_qpos_addr"],
        })
    ok = all(bool(v) for v in checks.values())
    print("\n" + json.dumps(checks, indent=2))
    print("all checks pass:", ok)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows, "checks": checks, "all_pass": ok}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
