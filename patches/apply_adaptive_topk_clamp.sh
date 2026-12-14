#!/usr/bin/env bash
# Apply the adaptive-sampling top_k clamp (logging only) to the vendored upstream.
#
# With adaptive_sampling.enabled=true and fewer than 3 trajectories,
# runner.py calls jax.lax.top_k(k=3) on a length-2 array and crashes at startup.
# The patch clamps k to the trajectory count; it is a no-op for n_traj >= 3.
#
#   bash patches/apply_adaptive_topk_clamp.sh            # apply
#   bash patches/apply_adaptive_topk_clamp.sh --reverse  # remove
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPSTREAM="$ROOT/external/MuscleMimic"
PATCH="$ROOT/patches/0003-adaptive-sampling-topk-clamp.patch"

cd "$UPSTREAM"
MODE="${1:-}"

if [ "$MODE" = "--reverse" ]; then
  git apply --reverse --check "$PATCH" 2>/dev/null || { echo "not applied; nothing to reverse" >&2; exit 1; }
  git apply --reverse "$PATCH"
  echo "reversed $(basename "$PATCH")"
  exit 0
fi

if git apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "already applied: $(basename "$PATCH")"
  exit 0
fi

if git apply --check "$PATCH" 2>/dev/null; then
  git apply "$PATCH"
  echo "applied $(basename "$PATCH") to external/MuscleMimic ($(git rev-parse --short HEAD))"
  exit 0
fi

echo "patch does not apply cleanly against $(git rev-parse --short HEAD)" >&2
exit 1
