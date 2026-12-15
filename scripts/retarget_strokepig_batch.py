#!/usr/bin/env python3
"""Batch-retarget qualified StrokePiG trials onto MyoFullBody.

Drives the repository's existing C3D -> SMPL-H -> GMR pipeline
(``retarget_c3d_to_trajectory``), then canonicalises the result into the AMASS
cache exactly like ``scripts/import_patient_c3d.py``.

Safety rules enforced here:
  * the protected existing references (TVC03/BWA6, BWA6_knee80, TVC33/BWA04,
    TVC39/BWA03) are never touched;
  * any existing AMASS or C3D cache target is skipped, never overwritten;
  * a newly written AMASS reference is created in a temporary file, verified,
    and only then moved into place.

Example:
    PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python \\
        scripts/retarget_strokepig_batch.py --selection one-per-subject --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "MuscleMimic"))
sys.path.insert(0, str(ROOT / "scripts"))

DEFAULT_INVENTORY = ROOT / "reports/stage0_dataset/strokepig_raw_inventory.csv"
PROTECTED_KEYS = {
    "Stroke50/TVC03/BWA6",
    "Stroke50/TVC03/BWA6_knee80",
    "Stroke50/TVC33/BWA04",
    "Stroke50/TVC39/BWA03",
}


def _cache_key(subject: str, trial_id: str) -> str:
    return f"Stroke50/{subject}/{trial_id}"


def _load_inventory(path: Path):
    with path.open() as fh:
        return list(csv.DictReader(fh))


def select_keys(rows: list[dict], selection: str, limit: int | None = None) -> list[dict]:
    eligible = [r for r in rows if r["status"] == "eligible"]
    if selection == "all-eligible":
        chosen = eligible
    elif selection == "one-per-subject":
        by_subject = defaultdict(list)
        for r in eligible:
            by_subject[r["subject_id"]].append(r)
        chosen = []
        for subj in sorted(by_subject):
            trs = by_subject[subj]

            def score(r):
                # Prefer trials with a clear side signal, then a longer but not
                # extreme trajectory, then a path with both-side cycles.
                side = abs(float(r.get("trial_side_score_L") or 0.0))
                both = 1 if (r.get("L_corr_Pside") and r.get("R_corr_Pside")) else 0
                dur = float(r.get("duration_s") or 0.0)
                return (side, both, -abs(dur - 8.0), dur)

            chosen.append(max(trs, key=score))
    else:
        raise ValueError(f"unknown selection {selection}")
    if limit is not None:
        chosen = chosen[:limit]
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", default=str(DEFAULT_INVENTORY))
    ap.add_argument("--keys", nargs="*", help="explicit cache keys, e.g. Stroke50/TVC04/BWA6")
    ap.add_argument("--selection", choices=["all-eligible", "one-per-subject"], default="all-eligible")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage1-iters", type=int, default=4)
    ap.add_argument("--stage2-iters", type=int, default=80)
    ap.add_argument("--stage1-shape-solver", choices=["joint_dogleg_jax", "joint_dogleg"], default="joint_dogleg_jax")
    ap.add_argument("--surface", choices=["smplh", "smplx"], default="smplh")
    ap.add_argument("--gender", choices=["neutral", "male", "female"], default="neutral")
    ap.add_argument("--model-path", default=str(Path.home() / ".musclemimic" / "smpl"))
    ap.add_argument("--device", default="cpu", help="torch device for SMPL fitting (cpu or cuda)")
    ap.add_argument("--torch-threads", type=int, default=None)
    ap.add_argument("--status-log", default=str(ROOT / "runs/stage0_retarget/status.jsonl"))
    args = ap.parse_args()

    rows = _load_inventory(Path(args.inventory))
    by_key = {}
    for r in rows:
        key = _cache_key(r["subject_id"], r["trial_id"])
        r["cache_key"] = key
        by_key[key] = r

    if args.keys:
        selected = [by_key.get(k, {"cache_key": k, "subject_id": k.split("/")[1], "trial_id": k.split("/")[-1],
                                   "relative_path": None}) for k in args.keys]
    else:
        selected = select_keys(rows, args.selection, args.limit)
        for r in selected:
            r["cache_key"] = _cache_key(r["subject_id"], r["trial_id"])

    if args.torch_threads:
        import torch

        torch.set_num_threads(args.torch_threads)
        try:
            torch.set_num_interop_threads(args.torch_threads)
        except RuntimeError:
            pass

    from loco_mujoco.smpl.retargeting import get_converted_amass_dataset_path
    from musclemimic.web_viewer.c3d_pipeline import (
        get_converted_c3d_dataset_path,
        retarget_c3d_to_trajectory,
    )

    amass_root = Path(get_converted_amass_dataset_path())
    c3d_cache_root = Path(get_converted_c3d_dataset_path())
    amass_dst_dir = amass_root / "MyoFullBody" / "gmr"
    c3d_src_dir = c3d_cache_root / "MyoFullBody" / "gmr"

    # Optional CUDA device injection without editing upstream files.
    if args.device == "cuda":
        import torch
        import musclemimic.web_viewer.c3d_to_smpl as c2s
        import musclemimic.web_viewer.c3d_pipeline as c3dp

        orig_cached = c2s.fit_smpl_to_c3d_cached

        def _cached_cuda(*a, **k):
            k.setdefault("device", "cuda")
            return orig_cached(*a, **k)

        c2s.fit_smpl_to_c3d_cached = _cached_cuda
        c3dp.fit_smpl_to_c3d_cached = _cached_cuda
        logging.getLogger(__name__).info("CUDA device requested for SMPL fitting")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("retarget_batch")

    from import_patient_c3d import canonicalize, verify_reference

    status_path = Path(args.status_log)
    status_path.parent.mkdir(parents=True, exist_ok=True)

    def record(rec: dict):
        with status_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")

    todo = []
    for r in selected:
        key = r["cache_key"]
        dst = amass_dst_dir / f"{key}.npz"
        src = c3d_src_dir / f"{key}.npz"
        if key in PROTECTED_KEYS:
            todo.append((r, "skip:protected", key))
        elif dst.exists():
            todo.append((r, "skip:exists", key))
        elif not r.get("relative_path"):
            todo.append((r, "skip:no_raw_path", key))
        else:
            todo.append((r, "run", key))

    print(f"selected {len(todo)} keys; to run: {sum(1 for _,s,_ in todo if s=='run')}")
    for r, status, key in todo:
        print(f"  {key:35s} {status}")

    if args.dry_run:
        return 0

    for r, status, key in todo:
        if status.startswith("skip"):
            print(f"[{status}] {key}")
            record({"key": key, "status": status, "timestamp": time.time()})
            continue
        dst = amass_dst_dir / f"{key}.npz"
        c3d_path = Path(r["relative_path"])
        if not c3d_path.is_absolute():
            c3d_path = ROOT / c3d_path
        started = time.time()
        print(f"[retarget] {key} <- {c3d_path}")
        try:
            retarget_c3d_to_trajectory(
                c3d_path=str(c3d_path),
                model_name="MyoFullBody",
                retargeting_method="gmr",
                surface_model_type=args.surface,
                gender=args.gender,
                c3d_fit_model_path=args.model_path,
                optimize_toes=True,
                stage1_iters=args.stage1_iters,
                stage2_iters=args.stage2_iters,
                stage1_shape_solver=args.stage1_shape_solver,
                converted_c3d_name=key,
            )
            src = c3d_src_dir / f"{key}.npz"
            if not src.exists():
                raise FileNotFoundError(f"expected converted trajectory at {src}")
            if dst.exists():
                raise FileExistsError(f"refusing to overwrite existing reference {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + ".tmp.npz")
            info = canonicalize(src, tmp)
            check = verify_reference(tmp)
            if check.get("verdict") != "ok":
                raise RuntimeError(f"verify_reference failed: {check}")
            os.replace(tmp, dst)
            elapsed = time.time() - started
            print(f"[done] {key} ({elapsed:.1f}s): {check['verdict']} heading={info['heading_deg']:.2f}")
            record({"key": key, "status": "done", "elapsed_s": round(elapsed, 1),
                    "canonicalization": info, "verify": check, "timestamp": time.time()})
        except Exception as exc:
            elapsed = time.time() - started
            tmp = dst.with_name(dst.stem + ".tmp.npz")
            if tmp.exists():
                tmp.unlink()
            print(f"[error] {key}: {type(exc).__name__}: {exc}")
            log.exception("retarget failed for %s", key)
            record({"key": key, "status": "error", "elapsed_s": round(elapsed, 1),
                    "error": f"{type(exc).__name__}: {exc}", "timestamp": time.time()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
