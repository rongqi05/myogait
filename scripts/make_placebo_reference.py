"""Build a placebo reference: baseline pose with only the arm collateral applied.

Adding the knee PostureTask changes the whole IK solution, arms included (mean
4-5 deg, max 7 deg on shoulder/elbow joints, and the size of that change does not
depend on the knee weight). So "the new reference topples the policy" cannot be
attributed to the knee alone until we know whether the arm collateral is enough
on its own.

This writes `BWA6_placebo`: identical to the baseline reference except that the
arm joints take the values they have in `BWA6_knee80`. Legs, trunk and root stay
at baseline. The pose is therefore a blend, not a physical solution -- it is a
sensitivity probe, not a candidate reference.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ARM_KEYS = ("shoulder", "elv", "ulna", "humerus", "lunate", "elbow", "wrist",
            "hand", "clav", "radioulna", "pro_sup")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    cache = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr/Stroke50/TVC03"
    base_path, src_path = cache / "BWA6.npz", cache / "BWA6_knee80.npz"
    out_path = cache / "BWA6_placebo.npz"

    base = np.load(base_path, allow_pickle=True)
    src = np.load(src_path, allow_pickle=True)
    qb = np.array(base["qpos"], dtype=np.float64)
    qs = np.array(src["qpos"], dtype=np.float64)
    if qb.shape != qs.shape:
        raise SystemExit(f"shape mismatch {qb.shape} vs {qs.shape}")

    names = [str(n) for n in base["joint_names"]]
    jtype = base["jnt_type"]
    adr, a = {}, 0
    for n, jt in zip(names, jtype):
        adr[n] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(jt), 1)

    touched = []
    for n, at in adr.items():
        if n == "root" or any(k in n for k in ARM_KEYS):
            if n == "root":
                continue
            qb[:, at] = qs[:, at]
            touched.append(n)
    print(f"arm joints replaced: {len(touched)}")
    if not touched:
        raise SystemExit("no arm joints matched; refusing to write an identical file")

    payload = {k: base[k] for k in base.files if k not in ("qpos", "qvel", "canonicalization")}
    payload["qpos"] = qb.astype(np.float32)
    if "qvel" in base.files:
        payload["qvel"] = np.asarray(base["qvel"], np.float32)
    payload["canonicalization"] = np.asarray(
        [f"placebo_of={base_path.name}", f"arms_from={src_path.name}",
         f"n_arm_joints={len(touched)}"])
    np.savez(out_path, **payload)

    d = np.load(out_path)
    knee = np.degrees(np.asarray(d["qpos"], float)[:, adr["knee_angle_r"]])
    print(f"wrote {out_path}\n  sha256 {sha256(out_path)}\n"
          f"  knee_angle_r ROM {knee.max()-knee.min():.2f} (baseline 8.90)")
    (cache / "BWA6_placebo_provenance.json").write_text(json.dumps({
        "kind": "placebo perturbation, not a candidate reference",
        "base": str(base_path), "base_sha256": sha256(base_path),
        "arms_from": str(src_path), "arms_sha256": sha256(src_path),
        "output_sha256": sha256(out_path), "arm_joints": touched,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
