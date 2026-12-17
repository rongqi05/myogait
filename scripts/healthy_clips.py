#!/usr/bin/env python3
"""Discover healthy MyoFullBody retargeted clips available in the GMR cache.

Healthy clips are the AMASS ``CMU/*`` and ``KIT/*`` retargets under the local
(or cloud) MyoFullBody GMR cache.  Protected patient data (``Stroke50/*``) and
derived/stitched references are excluded, as are duplicate heading/rotation
variants that share the exact same non-root joint trajectory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

DEFAULT_CACHE = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
ALLOWED_PREFIXES = ("CMU/", "KIT/")
DERIVED_PREFIXES = ("Stage1Ready/", "Stage1ReadyMirror/", "Stage1Mirror/")
DEDUP_DERIVED_TOKENS = ("_h000", "_head", "rotref_slerp")


def is_healthy_key(key: str) -> bool:
    key = str(key).replace("\\", "/").lstrip("./")
    if not key.startswith(ALLOWED_PREFIXES):
        return False
    if "Stroke50" in key:
        return False
    if any(key.startswith(p) for p in DERIVED_PREFIXES):
        return False
    low = key.lower()
    if "stitched" in low:
        return False
    if low.endswith("_analysis"):
        return False
    # Rotated/slerped variants of the stitched reference are stitched-derived.
    if "rotref_slerp" in low:
        return False
    return True


def _motion_signature(path: Path) -> str | None:
    try:
        with np.load(path, allow_pickle=True) as z:
            if "qpos" not in z.files:
                return None
            qpos = np.asarray(z["qpos"], dtype=np.float64)
    except Exception:
        return None
    if qpos.ndim != 2 or qpos.shape[0] < 2:
        return None
    # Same joint trajectory => same clip (heading-zeroed / rotated copies only
    # differ in the 7 free-root columns).
    payload = qpos[:, 7:] if qpos.shape[1] > 7 else qpos
    digest = hashlib.sha256()
    digest.update(str(payload.shape).encode())
    digest.update(np.round(payload, 5).tobytes())
    return digest.hexdigest()


def _canonical_rank(key: str) -> tuple:
    low = key.lower()
    derived_penalty = sum(1 for tok in DEDUP_DERIVED_TOKENS if tok in low)
    return (derived_penalty, len(key), key)


def discover_healthy_clips(
    cache_root: str | Path = DEFAULT_CACHE,
    *,
    dedupe: bool = True,
    require_qpos: bool = True,
) -> list[str]:
    root = Path(cache_root).expanduser()
    if not root.is_dir():
        return []
    groups: dict[str, list[str]] = {}
    for path in sorted(root.glob("**/*.npz")):
        rel = path.relative_to(root).as_posix()
        key = rel[:-4] if rel.endswith(".npz") else rel
        if not is_healthy_key(key):
            continue
        sig = _motion_signature(path) if require_qpos else key
        if sig is None:
            continue
        groups.setdefault(sig, []).append(key)
    if dedupe:
        keys = [sorted(v, key=_canonical_rank)[0] for v in groups.values()]
    else:
        keys = [k for v in groups.values() for k in v]
    return sorted(keys)


def format_hydra_list(keys: list[str]) -> str:
    return "[" + ",".join(keys) + "]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE))
    ap.add_argument("--format", choices=("keys", "hydra", "json"), default="keys")
    ap.add_argument("--no-dedupe", action="store_true")
    args = ap.parse_args()
    keys = discover_healthy_clips(args.cache_root, dedupe=not args.no_dedupe)
    if args.format == "keys":
        for k in keys:
            print(k)
    elif args.format == "hydra":
        print(format_hydra_list(keys))
    else:
        print(json.dumps({"cache_root": str(Path(args.cache_root).expanduser()),
                          "count": len(keys), "keys": keys}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
