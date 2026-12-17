#!/usr/bin/env bash
# Bootstrap an RTX-4090 cloud machine from the lightweight Stage-1 bundle.
#
# Steps: install dependencies with configs/constraints.txt, clone upstream
# MuscleMimic@47b653d, apply patches/0002 and 0003, install the local npz cache,
# prepare the checkpoint/test fixture if missing, then run the 5 existing
# regression gates and the new Stage-1 unit tests.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONPATH="$ROOT/external/MuscleMimic:$ROOT/scripts:${PYTHONPATH:-}"
PY="${PY:-$ROOT/.venv/bin/python}"

echo "=== [bootstrap] repository: $ROOT ==="
if [ ! -x "$PY" ]; then
  echo "--- creating Python 3.11 virtualenv at .venv ---"
  if command -v uv >/dev/null 2>&1; then
    uv venv "$ROOT/.venv" --python 3.11
  else
    python3.11 -m venv "$ROOT/.venv"
  fi
  PY="$ROOT/.venv/bin/python"
fi
if ! "$PY" -m pip --version >/dev/null 2>&1; then
  "$PY" -m ensurepip --upgrade
fi
"$PY" -m pip install --upgrade pip setuptools wheel

echo "--- installing dependencies with configs/constraints.txt ---"
"$PY" -m pip install -c "$ROOT/configs/constraints.txt" \
  numpy==2.2.6 "scipy>=1.14.0" mujoco==3.4.0 mujoco-mjx==3.4.0 \
  warp-lang==1.10.0 "jax[cuda12]==0.7.2" jaxlib==0.7.2 \
  flax==0.12.0 optax==0.2.8 orbax-checkpoint==0.11.37 \
  absl-py "chex==0.1.92" "six>=1.10.0" decorator cloudpickle \
  "gast>=0.3.2" dm-tree \
  hydra-core pyyaml "ml-collections>=1.1.0" opencv-python gitpython \
  "lxml>=6.0.0" tqdm huggingface_hub "imageio>=2.37.0" \
  "imageio-ffmpeg>=0.6.0" "glfw>=2.9.0" "seaborn>=0.13.2" \
  metrx "wandb>=0.19.10" "viser>=1.0.10" "trimesh>=4.0.0" "Pillow>=10.0.0"

# distrax 0.1.7 depends on tfp-nightly, a prerelease-only package that many
# PyPI mirrors (e.g. Aliyun) omit; install it explicitly from PyPI and then
# install distrax with --no-deps so pip's resolver never searches the mirror
# for tfp-nightly.
echo "--- installing tfp-nightly + distrax ---"
TFP_NIGHTLY_VERSION="0.26.0.dev20261029"
TFP_NIGHTLY_WHEEL="tfp_nightly-${TFP_NIGHTLY_VERSION}-py2.py3-none-any.whl"
TFP_NIGHTLY_URL="https://files.pythonhosted.org/packages/51/d2/6244679e95fbd7c3e56ea6564e23aef2ece45ee888cdef81a1234cd4fed0/${TFP_NIGHTLY_WHEEL}"
TFP_NIGHTLY_PATH="$ROOT/${TFP_NIGHTLY_WHEEL}"
if [ ! -f "$TFP_NIGHTLY_PATH" ] && [ -f "/tmp/${TFP_NIGHTLY_WHEEL}" ]; then
  TFP_NIGHTLY_PATH="/tmp/${TFP_NIGHTLY_WHEEL}"
fi
if [ -f "$TFP_NIGHTLY_PATH" ]; then
  echo "  installing bundled local wheel: $TFP_NIGHTLY_PATH"
  "$PY" -m pip install --no-deps "$TFP_NIGHTLY_PATH"
elif ! "$PY" -m pip install --pre --extra-index-url https://pypi.org/simple \
    "tfp-nightly==${TFP_NIGHTLY_VERSION}"; then
  echo "  PyPI index failed; downloading wheel directly from files.pythonhosted.org"
  curl -fL --retry 3 -o "/tmp/${TFP_NIGHTLY_WHEEL}" "$TFP_NIGHTLY_URL"
  "$PY" -m pip install --no-deps "/tmp/${TFP_NIGHTLY_WHEEL}"
fi
"$PY" -m pip install --no-deps "distrax==0.1.7"
"$PY" -c "import distrax, jax; import tensorflow_probability.substrates.jax as tfp; print('distrax', getattr(distrax, '__version__', 'ok'), 'jax', jax.__version__)"

echo "--- cloning upstream MuscleMimic@47b653d ---"
if [ ! -d "$ROOT/external/MuscleMimic/.git" ]; then
  mkdir -p "$ROOT/external"
  git clone https://github.com/amathislab/MuscleMimic.git "$ROOT/external/MuscleMimic"
fi
git -C "$ROOT/external/MuscleMimic" checkout 47b653db2bce25de834360d2ee6b2dd88142bd78

echo "--- applying patches/0002, 0003, 0004 and 0005 ---"
for patch in \
  "$ROOT/patches/0002-obs-local-root-xy-yaw-feedback.patch" \
  "$ROOT/patches/0003-adaptive-sampling-topk-clamp.patch" \
  "$ROOT/patches/0004-ppo-squashed-gaussian-action-dist.patch" \
  "$ROOT/patches/0005-ppo-std-cosine-anneal.patch"; do
  if (cd "$ROOT/external/MuscleMimic" && git apply --reverse --check "$patch" >/dev/null 2>&1); then
    echo "  already applied: $(basename "$patch")"
  else
    (cd "$ROOT/external/MuscleMimic" && git apply "$patch")
    echo "  applied: $(basename "$patch")"
  fi
done

echo "--- installing musclemimic_models==1.0.5 (constraints locked) ---"
if ! "$PY" -c "import importlib.metadata as m; assert m.version('musclemimic_models') == '1.0.5'" 2>/dev/null; then
  if [ ! -d "$ROOT/external/musclemimic_models/.git" ]; then
    git clone https://github.com/amathislab/musclemimic_models.git "$ROOT/external/musclemimic_models"
  fi
  git -C "$ROOT/external/musclemimic_models" checkout v1.0.5
  "$PY" -m pip install --no-deps -c "$ROOT/configs/constraints.txt" "$ROOT/external/musclemimic_models"
fi
"$PY" -c "import importlib.metadata as m; v=m.version('musclemimic_models'); print('musclemimic_models', v); assert v=='1.0.5'"

echo "--- installing bundled retargeted .npz cache ---"
if [ -d "$ROOT/cache/AMASS/MyoFullBody/gmr" ]; then
  mkdir -p "$HOME/.musclemimic/caches/AMASS/MyoFullBody/gmr"
  cp -a "$ROOT/cache/AMASS/MyoFullBody/gmr/." "$HOME/.musclemimic/caches/AMASS/MyoFullBody/gmr/"
fi

echo "--- preparing upstream checkpoint_12500 (if missing) ---"
if [ ! -e "$ROOT/artifacts/checkpoints/checkpoint_12500" ]; then
  if [ "${SKIP_CHECKPOINT_DOWNLOAD:-0}" = "1" ]; then
    echo "SKIP_CHECKPOINT_DOWNLOAD=1 but checkpoint_12500 is missing" >&2
    exit 1
  fi
  mkdir -p "$ROOT/artifacts/checkpoints"
  "$PY" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("amathislab/mm-10m-2", local_dir="artifacts/checkpoints/mm-10m-2")
PY
  ln -sfn "$ROOT/artifacts/checkpoints/mm-10m-2" "$ROOT/artifacts/checkpoints/checkpoint_12500"
fi
test -e "$ROOT/artifacts/checkpoints/checkpoint_12500"

# check_mjx_features.py reads a small eval fixture for two static postures; make
# a minimal one from the bundled BWA6_knee80 reference if it is not present.
echo "--- preparing posture fixture for check_mjx_features.py ---"
mkdir -p "$ROOT/runs/phase1/BWA6_knee80"
"$PY" - <<'PY'
import os
from pathlib import Path
import numpy as np
out = Path("runs/phase1/BWA6_knee80/seed0.npz")
if not out.exists():
    src = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr/Stroke50/TVC03/BWA6_knee80.npz"
    qpos = np.asarray(np.load(src, allow_pickle=True)["qpos"])
    n = min(qpos.shape[0], 161)
    np.savez(out, c_qpos=qpos[:n].astype(np.float64))
    print(f"[fixture] wrote {out} from {src} ({n} frames)")
else:
    print(f"[fixture] exists: {out}")
PY

echo "--- running 5 existing regression gates ---"
"$PY" scripts/check_residual_identity.py
"$PY" scripts/check_c2_features.py
"$PY" scripts/check_mjx_features.py
"$PY" scripts/test_residual_ppo_step.py
"$PY" scripts/check_mirror_symmetry.py

echo "--- running Stage-1 unit tests ---"
"$PY" scripts/test_hemi_stage1.py

echo "=== [bootstrap] all checks passed; python: $PY ==="
