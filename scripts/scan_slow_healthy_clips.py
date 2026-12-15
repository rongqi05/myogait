#!/usr/bin/env python3
"""Find healthy slow-walking transition clips (0.25-0.90 m/s, >=4 s, straight).

Scans local retargeted MyoFullBody trajectories under
``~/.musclemimic/caches/AMASS/MyoFullBody/gmr`` (excluding Stroke50 patients),
and optionally the raw AMASS CMU/KIT cache under ``~/.musclemimic/AMASS`` to
list fetchable candidates that have not yet been retargeted locally.

Straightness is measured geometrically from the horizontal root path: net
displacement / path length, maximum deviation from the start-end chord, and
the maximum chord-direction change in any 2 s window.  This is deliberately
insensitive to normal mediolateral pelvis sway, which instantaneous heading
would misclassify as a turn.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
DEFAULT_RAW_AMASS = Path.home() / ".musclemimic/AMASS"
DEFAULT_OUT = ROOT / "reports/stage0_dataset"
EXCLUDE_NAME = re.compile(r"(backward|turn|circle)", re.IGNORECASE)


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _chord_turn_deg(xy: np.ndarray, fps: float, window_s: float = 2.0) -> float:
    if len(xy) < 3:
        return 0.0
    overall = xy[-1] - xy[0]
    if np.linalg.norm(overall) < 1e-6:
        return 180.0
    theta0 = float(np.degrees(np.arctan2(overall[1], overall[0])))
    w = max(2, int(round(window_s * fps)))
    step = max(1, w // 4)
    max_turn = 0.0
    for i in range(0, max(1, len(xy) - w + 1), step):
        seg = xy[i:i + w]
        d = seg[-1] - seg[0]
        if np.linalg.norm(d) < 0.05:  # too little motion in this window
            continue
        theta = float(np.degrees(np.arctan2(d[1], d[0])))
        max_turn = max(max_turn, abs(float(wrap180(theta - theta0))))
    return max_turn


def analyse_path(xy: np.ndarray, fps: float, window_s: float = 2.0) -> dict:
    n = len(xy)
    duration = (n - 1) / fps if fps > 0 else float("nan")
    if n < 2:
        return {"frames": n, "duration_s": 0.0, "v_ref_mps": 0.0, "path_speed_mps": 0.0,
                "straightness_ratio": 0.0, "max_cross_track_deviation_m": 0.0,
                "max_chord_turn_2s_deg": 0.0}
    dxy = np.diff(xy, axis=0)
    path = float(np.linalg.norm(dxy, axis=1).sum())
    net = float(np.linalg.norm(xy[-1] - xy[0]))
    ratio = net / path if path > 1e-9 else 0.0
    span = xy[-1] - xy[0]
    L = np.linalg.norm(span)
    if L > 1e-9:
        # signed perpendicular distance to the start-end chord (2D)
        rel = xy - xy[0]
        dev = np.abs(span[0] * rel[:, 1] - span[1] * rel[:, 0]) / L
        max_dev = float(dev.max())
    else:
        max_dev = float("inf")
    return {
        "frames": int(n),
        "duration_s": round(float(duration), 3),
        "path_length_m": round(path, 4),
        "net_displacement_m": round(net, 4),
        "v_ref_mps": round(net / duration, 4) if duration > 0 else 0.0,
        "path_speed_mps": round(path / duration, 4) if duration > 0 else 0.0,
        "straightness_ratio": round(ratio, 4),
        "max_cross_track_deviation_m": round(max_dev, 4),
        "max_chord_turn_2s_deg": round(_chord_turn_deg(xy, fps, window_s), 2),
    }


def _load_retargeted(path: Path) -> tuple[np.ndarray, float]:
    d = np.load(path, allow_pickle=True)
    q = np.asarray(d["qpos"], dtype=float)
    fps = float(d["frequency"]) if "frequency" in d.files else 100.0
    return q[:, :2], fps


def _load_raw_amass(path: Path) -> tuple[np.ndarray, float] | None:
    try:
        d = np.load(path, allow_pickle=True)
        if "trans" not in d.files or "mocap_framerate" not in d.files:
            return None
        trans = np.asarray(d["trans"], dtype=float)
        fps = float(d["mocap_framerate"])
    except Exception:
        return None
    if trans.ndim != 2 or trans.shape[1] != 3 or len(trans) < 2 or not np.isfinite(trans).all():
        return None
    up = int(np.argmin(np.ptp(trans, axis=0)))
    horiz = [i for i in range(3) if i != up]
    return trans[:, horiz], fps


def filter_record(rec: dict, args) -> bool:
    if rec["duration_s"] < args.min_duration:
        return False
    if not (args.min_speed <= rec["v_ref_mps"] <= args.max_speed):
        return False
    if rec["straightness_ratio"] < args.min_straightness:
        return False
    if rec["max_cross_track_deviation_m"] > args.max_deviation_m:
        return False
    if rec["max_chord_turn_2s_deg"] > args.max_turn_deg:
        return False
    if EXCLUDE_NAME.search(rec.get("clip", "")) or EXCLUDE_NAME.search(rec.get("key", "")):
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default=str(DEFAULT_CACHE))
    ap.add_argument("--raw-amass-root", default=str(DEFAULT_RAW_AMASS))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--min-speed", type=float, default=0.25)
    ap.add_argument("--max-speed", type=float, default=0.90)
    ap.add_argument("--min-duration", type=float, default=4.0)
    ap.add_argument("--min-straightness", type=float, default=0.95)
    ap.add_argument("--max-deviation-m", type=float, default=0.25)
    ap.add_argument("--max-turn-deg", type=float, default=20.0)
    ap.add_argument("--skip-raw-scan", action="store_true")
    ap.add_argument("--max-raw-candidates", type=int, default=200)
    args = ap.parse_args()

    cache_root = Path(args.cache_root).expanduser()
    raw_root = Path(args.raw_amass_root).expanduser()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    local = []
    cache_files = sorted(p for p in cache_root.glob("**/*.npz")
                         if "Stroke50" not in p.parts and not p.name.endswith("_analysis.npz"))
    for p in cache_files:
        key = str(p.relative_to(cache_root).with_suffix(""))
        try:
            xy, fps = _load_retargeted(p)
        except Exception:
            continue
        rec = {"key": key, "path": str(p), "source": "local_retargeted",
               "clip": p.stem, **analyse_path(xy, fps)}
        if filter_record(rec, args):
            local.append(rec)

    # identify already retargeted raw clip basenames to avoid duplicate candidates
    cached_basenames = {Path(k).name.replace("_poses", "") for k in [r["key"] for r in local]}
    for p in cache_files:
        cached_basenames.add(p.stem.replace("_poses", ""))
    raw_candidates = []
    raw_scanned = 0
    raw_errors = 0
    if not args.skip_raw_scan and raw_root.exists():
        raw_files = sorted(p for p in raw_root.glob("**/*.npz")
                           if "shape.npz" not in p.name and not p.name.endswith("_analysis.npz"))
        for p in raw_files:
            if "CMU" not in p.parts and "KIT" not in p.parts:
                continue
            raw_scanned += 1
            loaded = _load_raw_amass(p)
            if loaded is None:
                raw_errors += 1
                continue
            xy, fps = loaded
            rel = p.relative_to(raw_root)
            clip_id = str(rel.with_suffix(""))
            stem = p.stem.replace("_poses", "")
            if stem in cached_basenames:
                continue
            rec = {"key": clip_id, "path": str(p), "source": "raw_amass_candidate",
                   "clip": stem, **analyse_path(xy, fps)}
            if filter_record(rec, args):
                raw_candidates.append(rec)
    raw_candidates.sort(key=lambda r: (-r["straightness_ratio"], -r["v_ref_mps"]))
    raw_candidates = raw_candidates[:args.max_raw_candidates]

    out_json = out_dir / "slow_healthy_clips.json"
    out_csv = out_dir / "slow_healthy_clips.csv"
    payload = {
        "filters": {
            "speed_mps": [args.min_speed, args.max_speed],
            "min_duration_s": args.min_duration,
            "min_straightness_ratio": args.min_straightness,
            "max_cross_track_deviation_m": args.max_deviation_m,
            "max_chord_turn_2s_deg": args.max_turn_deg,
            "excluded_name_pattern": EXCLUDE_NAME.pattern,
        },
        "n_local_retargeted_passing": len(local),
        "n_raw_amass_scanned": raw_scanned,
        "n_raw_amass_parse_errors": raw_errors,
        "n_raw_amass_candidates": len(raw_candidates),
        "local_retargeted_clips": local,
        "raw_amass_candidates": raw_candidates,
    }
    out_json.write_text(json.dumps(payload, indent=2))
    all_rows = local + raw_candidates
    fieldnames = ["source", "key", "clip", "path", "frames", "duration_s", "v_ref_mps",
                  "path_speed_mps", "straightness_ratio", "max_cross_track_deviation_m",
                  "max_chord_turn_2s_deg"]
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{k: r.get(k) for k in fieldnames} for r in all_rows])
    print(json.dumps({k: payload[k] for k in (
        "filters", "n_local_retargeted_passing", "n_raw_amass_scanned",
        "n_raw_amass_parse_errors", "n_raw_amass_candidates")}, indent=2))
    print("local clips:")
    for r in local:
        print(f"  {r['key']:55s} dur={r['duration_s']:5.2f} v={r['v_ref_mps']:5.3f} "
              f"ratio={r['straightness_ratio']:.3f} dev={r['max_cross_track_deviation_m']:.2f} "
              f"turn2s={r['max_chord_turn_2s_deg']:.1f}")
    print(f"[wrote] {out_json}")
    print(f"[wrote] {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
