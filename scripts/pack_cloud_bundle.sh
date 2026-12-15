#!/usr/bin/env bash
# Package a lightweight RTX-4090 cloud bundle for Stage 1.
#
# Contents:
#   * scripts/ (excluding __pycache__)
#   * configs/
#   * patches/
#   * 49 canonical PASS Stroke50 retargeted .npz files
#   * the protected TVC03/BWA6_knee80 .npz required by the five regression gates
#   * the 12 deduplicated slow_healthy .npz files from the Stage-0 manifest
#
# The 5.2 GB full AMASS cache is deliberately NOT packed.  Output defaults to
# runs/stage1_cloud/stage1_cloud_bundle.tar.gz (ignored by git).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
OUT="${1:-$ROOT/runs/stage1_cloud/stage1_cloud_bundle.tar.gz}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/scripts" "$STAGE/configs" "$STAGE/patches"

# Code + configs + patches (no caches / virtualenvs / secrets).
cp -a scripts/. "$STAGE/scripts/"
find "$STAGE/scripts" -type d -name __pycache__ -prune -exec rm -rf {} +
cp -a configs/. "$STAGE/configs/"
cp -a patches/. "$STAGE/patches/"
# Optional fallback wheel for distrax's prerelease-only tfp-nightly dependency.
for whl in "$ROOT"/runs/stage1_cloud/tfp_nightly-*.whl; do
  [ -f "$whl" ] && cp -a "$whl" "$STAGE/"
done

export STAGE_ROOT="$STAGE" ROOT_DIR="$ROOT"
PY="${PY:-python3}"
"$PY" - <<'PY'
import csv, json, os, shutil
from pathlib import Path

stage = Path(os.environ["STAGE_ROOT"])
root = Path(os.environ["ROOT_DIR"])
cache_gmr = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr"
dest_root = stage / "cache/AMASS/MyoFullBody/gmr"
dest_root.mkdir(parents=True, exist_ok=True)

def copy_key(key: str) -> str:
    src = cache_gmr / f"{key}.npz"
    if not src.exists():
        raise SystemExit(f"missing source cache file: {src}")
    dst = dest_root / f"{key}.npz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return key

inv_path = root / "reports/stage0_dataset/strokepig_inventory.csv"
with inv_path.open() as fh:
    rows = list(csv.DictReader(fh))
canonical_pass = [r["key"] for r in rows
                  if r.get("is_canonical_trial") == "True" and r.get("verdict") == "PASS"]
assert len(canonical_pass) == 49, f"expected 49 canonical PASS Stroke50 trajectories, got {len(canonical_pass)}"
copied = [copy_key(k) for k in canonical_pass]

# BWA6_knee80 is not a canonical patient trial (it is a protected calibration
# variant) but the 5 regression gates require it.  Include exactly that one
# protected variant in addition to the 49 canonical PASS files.
required_protected_variant = "Stroke50/TVC03/BWA6_knee80"
if required_protected_variant not in copied:
    copied.append(copy_key(required_protected_variant))

manifest = json.loads((root / "configs/stage0_dataset_manifest.json").read_text())
slow = [c["key"] for c in manifest["slow_healthy_clips"] if not c.get("duplicate_variant", False)]
assert len(slow) == 12, f"expected 12 deduplicated slow_healthy clips, got {len(slow)}"
for k in slow:
    copy_key(k)

(stage / "BUNDLE_CONTENTS.json").write_text(json.dumps({
    "stroke50_canonical_pass_count": len(canonical_pass),
    "stroke50_protected_variant_extra": required_protected_variant,
    "stroke50_npz_count": len(copied),
    "slow_healthy_unique_count": len(slow),
    "total_npz_count": len(copied) + len(slow),
}, indent=2) + "\n")
print(f"[bundle] copied {len(copied)} Stroke50 npz + {len(slow)} slow_healthy npz")
PY

mkdir -p "$(dirname "$OUT")"
tar -czf "$OUT" -C "$STAGE" .
ls -lh "$OUT"
echo "[pack] wrote $OUT"
