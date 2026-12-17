#!/usr/bin/env python3
"""Lightweight unit tests for eval_walk termination classification and summary."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "false")

import math
import subprocess
import sys
from pathlib import Path

from eval_walk import (
    SUCCESS_REASONS,
    TIER2_SPEED_RATIO_BAND,
    aggregate_results,
    classify_termination,
    is_physical_fall,
)

ROOT = Path(__file__).resolve().parents[1]


def test_classification():
    assert classify_termination(duration=8.0, seconds=8.0, done=True, horizon_reached=True) == "time_limit_success"
    assert classify_termination(duration=8.0, seconds=8.0, done=False) == "time_limit_success"
    assert classify_termination(duration=8.0, seconds=8.0, done=True, clip_end=True) == "time_limit_success"
    assert classify_termination(duration=6.75, seconds=8.0, done=True, clip_end=True) == "clip_end_success"
    assert classify_termination(duration=2.5, seconds=8.0, done=True, physical_fall=True) == "physical_fall"
    assert classify_termination(duration=6.75, seconds=8.0, done=True, clip_end=True, physical_fall=True) == "physical_fall"
    assert classify_termination(duration=3.0, seconds=8.0, done=False, numerical_error=True) == "numerical_error"
    assert classify_termination(duration=3.0, seconds=8.0, done=False, reset_override=True) == "reset_or_state_override"
    assert classify_termination(duration=5.0, seconds=8.0, done=True, reference_deviation=True) == "reference_deviation"
    assert classify_termination(duration=5.0, seconds=8.0, done=True) == "other"
    assert classify_termination(duration=5.0, seconds=8.0, done=True, horizon_reached=True) == "time_limit_success"
    assert SUCCESS_REASONS == ("time_limit_success", "clip_end_success")

    assert is_physical_fall(0.59, 10.0, 10.0)
    assert is_physical_fall(0.9, 60.5, 10.0)
    assert not is_physical_fall(0.6, 60.0, 60.0)


def test_three_tier_aggregate():
    results = [
        {
            "reason": "time_limit_success",
            "duration_s": 8.0,
            "available_ref_window_s": 11.43,
            "valid_window": True,
            "speed_ratio": 1.0,
            "max_lateral_deviation": 0.10,
            "min_root_height": 0.9,
            "max_tilt_pelvis_deg": 10.0,
            "max_tilt_torso_deg": 10.0,
        },
        {
            "reason": "time_limit_success",
            "duration_s": 8.0,
            "available_ref_window_s": 11.43,
            "valid_window": True,
            "speed_ratio": 0.5,
            "max_lateral_deviation": 0.50,
            "min_root_height": 0.9,
            "max_tilt_pelvis_deg": 10.0,
            "max_tilt_torso_deg": 10.0,
        },
        {
            "reason": "clip_end_success",
            "duration_s": 6.75,
            "available_ref_window_s": 6.75,
            "valid_window": False,
            "speed_ratio": 0.95,
            "max_lateral_deviation": 0.20,
            "min_root_height": 0.9,
            "max_tilt_pelvis_deg": 10.0,
            "max_tilt_torso_deg": 10.0,
        },
        {
            "reason": "physical_fall",
            "duration_s": 2.0,
            "available_ref_window_s": 11.43,
            "valid_window": True,
            "max_lateral_deviation": 0.30,
            "min_root_height": 0.4,
            "max_tilt_pelvis_deg": 30.0,
            "max_tilt_torso_deg": 30.0,
        },
        {
            "reason": "numerical_error",
            "duration_s": 3.0,
            "available_ref_window_s": 11.43,
            "valid_window": True,
            "max_lateral_deviation": 0.40,
            "min_root_height": 0.8,
            "max_tilt_pelvis_deg": 10.0,
            "max_tilt_torso_deg": 10.0,
        },
    ]
    agg = aggregate_results(results, seconds=8.0)
    assert agg["n_episodes"] == 5
    assert agg["by_reason"] == {
        "time_limit_success": 2,
        "clip_end_success": 1,
        "physical_fall": 1,
        "numerical_error": 1,
    }
    assert agg["strict_full_horizon"]["passed"] == 2
    assert agg["strict_full_horizon"]["total"] == 5
    assert math.isclose(agg["strict_full_horizon"]["rate"], 0.4)

    # valid-window denominator excludes the short clip window (ep3): 2/4.
    assert agg["valid_window_rate"]["passed"] == 2
    assert agg["valid_window_rate"]["total"] == 4
    assert math.isclose(agg["valid_window_rate"]["rate"], 0.5)
    # unused variable sanity
    assert agg["n_valid_window_starts"] == 4

    assert agg["non_fall_complete"]["passed"] == 3
    assert agg["non_fall_complete"]["total"] == 5
    assert math.isclose(agg["non_fall_complete"]["rate"], 3 / 5)

    sr = agg["speed_ratio"]
    assert sr["n"] == 3
    assert math.isclose(sr["mean"], (1.0 + 0.5 + 0.95) / 3)
    assert math.isclose(sr["median"], 0.95)
    assert sr["tier2_band"] == list(TIER2_SPEED_RATIO_BAND)
    assert sr["tier2_pass_count"] == 2
    assert math.isclose(sr["tier2_pass_rate"], 2 / 3)
    assert agg["max_lateral_deviation"]["n"] == 5
    assert math.isclose(agg["max_lateral_deviation"]["max"], 0.5)

    lo, hi = agg["strict_full_horizon"]["wilson95"]
    assert 0.0 <= lo <= 0.4 <= hi <= 1.0
    lo3, hi3 = agg["non_fall_complete"]["wilson95"]
    assert 0.0 <= lo3 <= 0.6 <= hi3 <= 1.0

    # `valid_window` field is authoritative when present.
    override = [dict(results[2], valid_window=True)]
    agg2 = aggregate_results(override, seconds=8.0)
    assert agg2["valid_window_rate"]["total"] == 1
    assert agg2["valid_window_rate"]["passed"] == 0


def test_cli_flags_compatible():
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/eval_walk.py"), "--help"],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = proc.stdout
    for flag in (
        "--checkpoint",
        "--motion_path",
        "--mode",
        "--noise_scale",
        "--min_speed",
        "--seeds",
        "--start_step",
        "--seconds",
        "--horizon",
        "--video",
        "--out_dir",
    ):
        assert flag in out, f"missing CLI flag {flag}"


def main():
    test_classification()
    test_three_tier_aggregate()
    test_cli_flags_compatible()
    print("test_eval_walk_termination: ALL PASS")


if __name__ == "__main__":
    main()
