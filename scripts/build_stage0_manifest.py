#!/usr/bin/env python3
"""Build the Stage 0 patient-level dataset manifest from audit results.

Produces ``configs/stage0_dataset_manifest.json`` with a strict subject-level
train / held-out split (no subject can appear on both sides), speed-binned
training subjects for curriculum sampling, and the healthy slow-walking
transition clips collected in Step 3.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "reports/stage0_dataset/summary.json"
DEFAULT_RAW_SUMMARY = ROOT / "reports/stage0_dataset/raw_inventory_summary.json"
DEFAULT_SLOW = ROOT / "reports/stage0_dataset/slow_healthy_clips.json"
DEFAULT_OUT = ROOT / "configs/stage0_dataset_manifest.json"

HELD_OUT_REQUIRED = ["TVC39"]
HELD_OUT_PREFERRED = ["TVC39", "TVC24", "TVC30", "TVC35", "TVC32"]
SPEED_BINS = {
    "easy": (0.0, 0.30),
    "medium": (0.30, 0.60),
    "hard": (0.60, float("inf")),
}


def _norm_local_key(key: str) -> str:
    """Map duplicated local slow-clip variants onto one source clip id."""
    if key in {"CMU/120/120_19_straight", "CMU/120/cmu120_19_straight_h000"}:
        return "CMU/120/120_19_straight"
    if "136_25" in key:
        return "CMU/136/136_25_poses"
    if "stitched_20s" in key:
        return "CMU/136/cmu136_stitched_20s"
    if key.startswith("KIT/3/") and (
        "rotref_slerp" in key or "straight_stitched_10s" in key
    ):
        return "KIT/3/straight_stitched_10s"
    return key


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    ap.add_argument("--raw-summary", default=str(DEFAULT_RAW_SUMMARY))
    ap.add_argument("--slow", default=str(DEFAULT_SLOW))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    summary = json.loads(Path(args.summary).read_text())
    raw_summary = json.loads(Path(args.raw_summary).read_text())
    slow = json.loads(Path(args.slow).read_text())

    # Collect per-subject PASS information from the audit summary.
    pass_subjects: dict[str, dict] = {}
    for subj in summary.get("subjects", []):
        if subj.get("subject_verdict") == "PASS" and subj.get("n_pass_trials", 0) > 0:
            pass_subjects[subj["subject_id"]] = subj

    # Gather per-trial details from the audit CSV.
    csv_path = Path(args.summary).with_name("strokepig_inventory.csv")
    trials_by_subject: dict[str, list[dict]] = defaultdict(list)
    with csv_path.open() as fh:
        for row in csv.DictReader(fh):
            if row.get("is_canonical_trial") == "True" and row.get("verdict") == "PASS":
                trials_by_subject[row["subject_id"]].append(row)

    def subject_trial(subject_id: str) -> dict:
        rows = trials_by_subject.get(subject_id, [])
        if not rows:
            raise ValueError(f"PASS subject {subject_id} has no canonical PASS trial row")
        # If a subject has more than one PASS trial, prefer one above the raw
        # 3.0 s cutoff, then the higher minimum L/R knee-correlation.
        rows = sorted(
            rows,
            key=lambda r: (
                float(r.get("duration_s") or 0.0) >= 3.0,
                min(
                    float(r.get("corr_L_vs_raw_knee") or 0.0),
                    float(r.get("corr_R_vs_raw_knee") or 0.0),
                ),
            ),
        )
        return rows[-1]

    def subject_entry(subject_id: str, bin_name: str | None = None) -> dict:
        s = pass_subjects[subject_id]
        t = subject_trial(subject_id)
        entry = {
            "subject_id": subject_id,
            "key": t["key"],
            "trial_id": t["trial_id"],
            "affected_side": s.get("affected_side") or t.get("affected_side"),
            "side_confidence": s.get("side_confidence") or t.get("side_confidence"),
            "v_ref_mps": round(float(t["v_ref_mps"]), 4),
            "duration_s": round(float(t["duration_s"]), 4),
            "frames": int(float(t["frames"])),
            "corr_L_vs_raw_knee": float(t["corr_L_vs_raw_knee"]) if t.get("corr_L_vs_raw_knee") else None,
            "corr_R_vs_raw_knee": float(t["corr_R_vs_raw_knee"]) if t.get("corr_R_vs_raw_knee") else None,
        }
        if bin_name is not None:
            entry["speed_bin"] = bin_name
        return entry

    # Held-out: fixed TVC39 plus 4 preferred diverse PASS subjects; fall back to
    # other PASS subjects only if a preferred candidate did not pass audit.
    held_ids: list[str] = []
    for sid in HELD_OUT_PREFERRED:
        if sid in pass_subjects:
            held_ids.append(sid)
    # Ensure required TVC39 even if missing (manifest should fail loudly).
    if "TVC39" not in held_ids:
        raise ValueError("required held-out subject TVC39 did not PASS the Stage 0 audit")
    # If fewer than 5 held-out subjects are available, fall back to extra PASS subjects.
    if len(held_ids) < 5:
        for sid in sorted(pass_subjects):
            if sid not in held_ids:
                held_ids.append(sid)
            if len(held_ids) >= 5:
                break

    held_set = set(held_ids)
    train_bins: dict[str, list[str]] = {k: [] for k in SPEED_BINS}
    train_details: list[dict] = []
    for sid in sorted(pass_subjects):
        if sid in held_set:
            continue
        speed = float(subject_entry(sid)["v_ref_mps"])
        if speed < 0.30:
            b = "easy"
        elif speed < 0.60:
            b = "medium"
        else:
            b = "hard"
        train_bins[b].append(sid)
        train_details.append(subject_entry(sid, b))

    # Slow healthy clips: keep all locally cached passing files, flag duplicates.
    canonical_slow = {
        "CMU/120/120_19_straight",
        "CMU/136/136_25_poses",
        "CMU/136/cmu136_stitched_20s",
        "KIT/3/straight_stitched_10s",
    }
    local_clips = slow.get("local_retargeted_clips", [])
    representatives: dict[str, str] = {}
    for c in local_clips:
        uk = _norm_local_key(c["key"])
        if uk not in representatives:
            representatives[uk] = c["key"]
        if c["key"] in canonical_slow:
            representatives[uk] = c["key"]
    slow_entries = []
    for c in local_clips:
        uk = _norm_local_key(c["key"])
        slow_entries.append({
            "key": c["key"],
            "unique_clip_id": uk,
            "duplicate_variant": bool(c["key"] != representatives[uk]),
            "path": c["path"],
            "clip": c.get("clip"),
            "frames": c.get("frames"),
            "duration_s": c.get("duration_s"),
            "v_ref_mps": c.get("v_ref_mps"),
            "straightness_ratio": c.get("straightness_ratio"),
            "max_cross_track_deviation_m": c.get("max_cross_track_deviation_m"),
            "max_chord_turn_2s_deg": c.get("max_chord_turn_2s_deg"),
        })
    raw_candidates = []
    for c in slow.get("raw_amass_candidates", []):
        raw_candidates.append({
            "key": c["key"],
            "path": c["path"],
            "clip": c.get("clip"),
            "frames": c.get("frames"),
            "duration_s": c.get("duration_s"),
            "v_ref_mps": c.get("v_ref_mps"),
            "straightness_ratio": c.get("straightness_ratio"),
        })

    audit_counts = {
        "n_trajectories": summary.get("n_trajectories"),
        "n_canonical_trial_trajectories": summary.get("n_canonical_trial_trajectories"),
        "n_variant_trajectories": summary.get("n_variant_trajectories"),
        "n_pass_canonical_trials": summary.get("n_pass_canonical_trials"),
        "n_subjects_retargeted": summary.get("n_subjects_retargeted"),
        "n_subjects_pass": summary.get("n_subjects_pass"),
        "n_subjects_reject": summary.get("n_subjects_reject"),
        "reject_reason_counts": summary.get("reject_reason_counts"),
    }

    manifest = {
        "manifest_version": 1,
        "stage": "stage0",
        "purpose": "From-scratch MyoFullBody hemiparetic closed-loop policy: Stage 0 data foundation",
        "baseline_commit": "43fecfc",
        "model": {
            "robot": "MyoFullBody",
            "musclemimic_models_version": "1.0.5",
            "joint_layout_nq_trajectory": 89,
        },
        "source_dataset": {
            "name": "StrokePiG Stroke50",
            "raw_root": "artifacts/datasets/stroke50/c3d/50_StrokePiG",
            "retargeted_cache_root": "~/.musclemimic/caches/AMASS/MyoFullBody/gmr",
            "n_subjects_raw": raw_summary.get("n_subjects"),
            "n_trials_raw": raw_summary.get("n_trials"),
            "n_eligible_trials_raw": raw_summary.get("n_eligible_trials"),
            "n_short_trials_raw": raw_summary.get("n_short_trials"),
            "n_subjects_with_eligible_trial_raw": raw_summary.get("n_subjects_with_eligible_trial"),
        },
        "split_policy": {
            "type": "strict_subject_level",
            "no_subject_overlap": True,
            "held_out_note": "TVC39 is fixed; other held-out subjects cover different walking speeds and both affected sides.",
            "speed_bins_mps": {"easy": [0.0, 0.30], "medium": [0.30, 0.60], "hard": [0.60, None]},
            "speed_definition": "median PASS retargeted pelvis net-displacement speed v_ref per subject",
        },
        "held_out_subjects": held_ids,
        "held_out_subject_details": [subject_entry(sid) for sid in held_ids],
        "train_subjects": train_bins,
        "train_subjects_flat": sorted(
            sid for ids in train_bins.values() for sid in ids
        ),
        "train_subject_details": train_details,
        "slow_healthy_clips": slow_entries,
        "slow_healthy_unique_clip_count": len({e["unique_clip_id"] for e in slow_entries}),
        "slow_healthy_local_file_count": len(slow_entries),
        "slow_healthy_raw_candidates": raw_candidates,
        "slow_healthy_raw_candidate_count": len(raw_candidates),
        "slow_healthy_filters": slow.get("filters"),
        "audit_counts": audit_counts,
        "protected_references": [
            "Stroke50/TVC03/BWA6",
            "Stroke50/TVC03/BWA6_knee80",
            "Stroke50/TVC33/BWA04",
            "Stroke50/TVC39/BWA03",
        ],
        "frozen_eval_configs": ["configs/eval_walk.json", "configs/eval_hemiparetic.json"],
    }

    overlap = set(manifest["held_out_subjects"]) & set(manifest["train_subjects_flat"])
    if overlap:
        raise ValueError(f"subject-level split overlap: {sorted(overlap)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[wrote] {out}")
    print(json.dumps({
        "held_out_subjects": held_ids,
        "train_counts": {k: len(v) for k, v in train_bins.items()},
        "n_train_subjects": len(manifest["train_subjects_flat"]),
        "slow_healthy_clips": len(slow_entries),
        "slow_healthy_unique": manifest["slow_healthy_unique_clip_count"],
        "slow_healthy_raw_candidates": len(raw_candidates),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
