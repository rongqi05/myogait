#!/usr/bin/env python3
"""Aggregate Stage-2 / zero-shot eval_walk.json outputs into JSON + Markdown."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
from pathlib import Path

from eval_walk import aggregate_results


def _normalize(r: dict) -> dict:
    if r.get("reason") == "numeric_anomaly":
        r["reason"] = "numerical_error"
    elif r.get("reason") == "clip_end":
        r["reason"] = "clip_end_success"
    return r


def load_results(directory: Path) -> list[dict]:
    if not directory.is_dir():
        return []
    out = []
    for f in sorted(directory.glob("**/*_seed*.json")):
        if f.name == "summary.json":
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if isinstance(d, dict) and "reason" in d and "duration_s" in d:
            out.append(_normalize(d))
    return out


def _fmt_rate(d: dict) -> str:
    if not d or d.get("rate") is None:
        return "n/a"
    lo, hi = d.get("wilson95") or (float("nan"), float("nan"))
    return f"{d['passed']}/{d['total']} ({d['rate']:.3f}, 95% CI [{lo:.3f}, {hi:.3f}])"


def _fmt_speed(sr: dict) -> str:
    if not sr or sr.get("n", 0) == 0:
        return "n/a"
    mean = sr.get("mean")
    med = sr.get("median")
    m = f"{mean:.3f}" if mean is not None else "n/a"
    md = f"{med:.3f}" if med is not None else "n/a"
    return f"{m} / {md} (T2 {sr.get('tier2_pass_count', 0)}/{sr.get('n', 0)})"


def _duration_stats(results: list[dict]) -> dict:
    durs = [float(r.get("duration_s", 0.0)) for r in results]
    if not durs:
        return {"mean": None, "median": None, "max": None}
    s = sorted(durs)
    med = s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])
    return {"mean": sum(durs) / len(durs), "median": med, "max": max(durs)}


def arm_brief(results: list[dict], seconds: float) -> dict:
    agg = aggregate_results(results, seconds=seconds)
    return {
        "n": len(results),
        "aggregate": agg,
        "reasons": agg["by_reason"],
        "duration_s": _duration_stats(results),
        "speed_ratio": agg["speed_ratio"],
        "max_lateral_deviation": agg["max_lateral_deviation"],
        "strict_full_horizon": agg["strict_full_horizon"],
        "valid_window_rate": agg["valid_window_rate"],
        "non_fall_complete": agg["non_fall_complete"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    root = Path(args.root)
    seconds = float(args.seconds)
    z0 = load_results(root / "zeroshot_beta0")
    z1 = load_results(root / "zeroshot_beta1")
    c0 = load_results(root / "clips_beta0")
    c1 = load_results(root / "clips_beta1")

    healthy0 = [r for r in c0 if not str(r.get("motion_path", "")).startswith("Stroke50/")]
    healthy1 = [r for r in c1 if not str(r.get("motion_path", "")).startswith("Stroke50/")]
    refs0 = [r for r in c0 if str(r.get("motion_path", "")).startswith("Stroke50/")]
    refs1 = [r for r in c1 if str(r.get("motion_path", "")).startswith("Stroke50/")]

    groups = {
        "zeroshot_cmu_120_19_straight_beta0": arm_brief(z0, seconds),
        "zeroshot_cmu_120_19_straight_beta1": arm_brief(z1, seconds),
        "healthy_clips_beta0": arm_brief(healthy0, seconds),
        "healthy_clips_beta1": arm_brief(healthy1, seconds),
        "protected_refs_beta0": arm_brief(refs0, seconds),
        "protected_refs_beta1": arm_brief(refs1, seconds),
        "all_clips_beta0": arm_brief(c0, seconds),
        "all_clips_beta1": arm_brief(c1, seconds),
    }

    by_clip0: dict[str, list[dict]] = {}
    by_clip1: dict[str, list[dict]] = {}
    for r in c0:
        by_clip0.setdefault(str(r.get("motion_path", "")), []).append(r)
    for r in c1:
        by_clip1.setdefault(str(r.get("motion_path", "")), []).append(r)
    all_clips = sorted(set(by_clip0) | set(by_clip1))
    if any("TVC39/BWA03" in c for c in all_clips):
        raise SystemExit("ERROR: forbidden held-out clip Stroke50/TVC39/BWA03 found in eval outputs")

    paired = []
    for clip in all_clips:
        paired.append({
            "clip": clip,
            "beta0": arm_brief(by_clip0.get(clip, []), seconds),
            "beta1": arm_brief(by_clip1.get(clip, []), seconds),
        })

    checkpoint = args.checkpoint or next(
        (r.get("checkpoint") for r in z0 + z1 + c0 + c1 if r.get("checkpoint")), ""
    )
    payload = {
        "checkpoint": checkpoint,
        "seconds": seconds,
        "groups": groups,
        "paired_clips": paired,
    }

    out_json = Path(args.out_json) if args.out_json else root / "stage2_eval_summary.json"
    out_md = Path(args.out_md) if args.out_md else root / "stage2_eval_summary.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))

    lines = []
    lines.append("# Stage 2 / Zero-shot Evaluation Summary")
    lines.append("")
    lines.append(f"- checkpoint: `{checkpoint}`")
    lines.append(f"- eval window: {seconds:g} s")
    lines.append("")
    lines.append("## Overall metrics (Wilson 95% CI)")
    lines.append("")
    lines.append("| Group | N | strict_full_horizon | valid_window_rate | non_fall_complete | R_v mean / median (Tier-2 pass) | lat mean/max (aux) |")
    lines.append("|---|---:|---|---|---|---|---|")
    for name, g in groups.items():
        agg = g["aggregate"]
        lat = agg["max_lateral_deviation"]
        lat_s = (
            f"{lat['mean']:.3f}/{lat['max']:.3f}"
            if lat["n"] and lat["mean"] is not None and lat["max"] is not None
            else "n/a"
        )
        lines.append(
            f"| {name} | {g['n']} | {_fmt_rate(agg['strict_full_horizon'])} | "
            f"{_fmt_rate(agg['valid_window_rate'])} | {_fmt_rate(agg['non_fall_complete'])} | "
            f"{_fmt_speed(agg['speed_ratio'])} | {lat_s} |"
        )
    lines.append("")
    lines.append("## Paired β=0.0 vs β=1.0 per clip")
    lines.append("")
    lines.append(
        "| Clip | β=0 reasons | β=0 dur (s, mean/med) | β=0 R_v | β=0 lat max | β=0 nonfall | "
        "β=1 reasons | β=1 dur (s, mean/med) | β=1 R_v | β=1 lat max | β=1 nonfall |"
    )
    lines.append("|---|---|---|---:|---:|---|---|---|---:|---:|---|")

    def _reasons(b: dict) -> str:
        return ", ".join(f"{k}:{v}" for k, v in sorted(b["reasons"].items())) or "n/a"

    def _dur(b: dict) -> str:
        d = b["duration_s"]
        if d["mean"] is None:
            return "n/a"
        return f"{d['mean']:.2f}/{d['median']:.2f}"

    def _rv(b: dict) -> str:
        sr = b["speed_ratio"]
        return f"{sr['mean']:.3f}" if sr["n"] and sr["mean"] is not None else "n/a"

    def _latmax(b: dict) -> str:
        l = b["max_lateral_deviation"]
        return f"{l['max']:.3f}" if l["n"] and l["max"] is not None else "n/a"

    def _nf(b: dict) -> str:
        d = b["non_fall_complete"]
        return f"{d['passed']}/{d['total']}"

    for row in paired:
        b0, b1 = row["beta0"], row["beta1"]
        lines.append(
            f"| `{row['clip']}` | {_reasons(b0)} | {_dur(b0)} | {_rv(b0)} | {_latmax(b0)} | {_nf(b0)} | "
            f"{_reasons(b1)} | {_dur(b1)} | {_rv(b1)} | {_latmax(b1)} | {_nf(b1)} |"
        )
    lines.append("")
    lines.append("Notes: `success` uses Tier-2 speed tracking `0.85 <= R_v <= 1.15`; lateral deviation is auxiliary.")
    out_md.write_text("\n".join(lines) + "\n")
    print(f"wrote {out_json}")
    print(f"wrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
