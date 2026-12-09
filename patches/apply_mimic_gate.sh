#!/usr/bin/env bash
# Apply the MimicReward single-joint tracking gate to the vendored upstream tree.
#
# external/ is git-ignored in this repository, so the reward change lives as a
# patch.  Idempotent: re-running on an already patched tree is a no-op.
#
#   bash patches/apply_mimic_gate.sh            # apply
#   bash patches/apply_mimic_gate.sh --reverse  # remove
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UPSTREAM="$ROOT/external/MuscleMimic"
PATCH="$ROOT/patches/0001-mimic-reward-single-joint-gate.patch"

if [ ! -d "$UPSTREAM/.git" ]; then
  echo "external/MuscleMimic is missing or not a git checkout" >&2
  exit 1
fi

cd "$UPSTREAM"
MODE="${1:-}"

if [ "$MODE" = "--reverse" ]; then
  git apply --reverse --check "$PATCH" 2>/dev/null || {
    echo "the patch is not currently applied; nothing to reverse" >&2
    exit 1
  }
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

echo "patch does not apply cleanly; external/MuscleMimic has diverged from the" >&2
echo "commit the patch was produced against (47b653d). Re-derive it by hand." >&2
exit 1
