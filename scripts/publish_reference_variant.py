#!/usr/bin/env python3
"""Publish a retargeting variant into the AMASS cache under its own name.

``scripts/retarget_knee_relative.py`` writes into the C3D cache, which keeps the
patient's own lab heading and start position. The evaluation entry reads the
AMASS cache, whose references are canonicalised (heading 0, frame 0 at the xy
origin) -- the stock KIT/CMU references all look like that, and a reference with
the wrong heading makes the imitation target point backwards and topples
immediately. So a variant has to go through the same canonicalisation before it
can be replayed; this script does exactly that and nothing else:

    C3D cache variant --canonicalize()--> AMASS cache <key>.npz
                                          <key>_provenance.json

The existing reference is never touched: the output name is new, and the script
refuses to overwrite a file that does not carry a provenance record it wrote.

    PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python \\
        scripts/publish_reference_variant.py \\
            --src ~/.musclemimic/caches/C3D/MyoFullBody/gmr/BWA6_knee80.npz \\
            --key Stroke50/TVC03/BWA6_knee80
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="variant npz from the C3D cache")
    ap.add_argument("--key", required=True, help="AMASS cache key, e.g. Stroke50/TVC03/BWA6_knee80")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from import_patient_c3d import canonicalize

    amass = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
    dst = amass / f"{args.key}.npz"
    prov = amass / f"{args.key}_provenance.json"
    src = Path(args.src).expanduser()
    if not src.exists():
        raise SystemExit(f"variant not found: {src}")
    if dst.exists() and not prov.exists() and not args.force:
        raise SystemExit(
            f"{dst} already exists and has no provenance record from this script; "
            "refusing to overwrite it (that would replace a reference in use)")

    info = canonicalize(src, dst)
    record = {
        "published_from": str(src),
        "source_sha256": sha256(src),
        "output_sha256": sha256(dst),
        **info,
        "evaluation_key": args.key,
    }
    prov.write_text(json.dumps(record, indent=2))

    d = np.load(dst, allow_pickle=True)
    adr, a = {}, 0
    for name, jtype in zip(d["joint_names"], d["jnt_type"]):
        adr[str(name)] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(jtype), 1)
    knee = np.degrees(np.asarray(d["qpos"], float)[:, adr["knee_angle_r"]])
    print(json.dumps(record, indent=2))
    print(f"knee_angle_r at qpos {adr['knee_angle_r']}: "
          f"{knee.min():.2f}..{knee.max():.2f} deg, ROM {knee.max()-knee.min():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
