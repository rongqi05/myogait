#!/usr/bin/env python3
"""Minimal SMPL-H forward kinematics, numpy only.

The C3D pipeline stores the fitted motion as axis-angle ``poses`` plus ``betas``
and ``trans``, but no joint positions.  To ask "what does the fitted body
actually do" -- as opposed to "what do the fitted joint angles say" -- the joints
have to be re-computed.  Using the model's own kinematic tree also removes any
doubt about joint ordering: index 4 is the left knee and 5 the right, both taken
from ``kintree_table`` rather than assumed.

    joints, verts = forward_kinematics(poses, betas, trans)
"""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = Path.home() / ".musclemimic/smpl/SMPLH_NEUTRAL.pkl"


@lru_cache(maxsize=1)
def load_model(path: str | None = None) -> dict:
    d = pickle.load(open(path or MODEL, "rb"), encoding="latin1")
    parents = np.asarray(d["kintree_table"])[0].astype(np.int64)
    parents[0] = -1
    return {
        "v_template": np.asarray(d["v_template"], float),
        "shapedirs": np.asarray(d["shapedirs"], float)[:, :, :16],
        "posedirs": np.asarray(d["posedirs"], float),
        "J_regressor": np.asarray(d["J_regressor"], float),
        "weights": np.asarray(d["weights"], float),
        "parents": parents,
    }


def _rodrigues(aa: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle -> (..., 3, 3) rotation matrices."""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(theta, 1e-12)
    kx = np.zeros(aa.shape[:-1] + (3, 3))
    kx[..., 0, 1], kx[..., 0, 2] = -k[..., 2], k[..., 1]
    kx[..., 1, 0], kx[..., 1, 2] = k[..., 2], -k[..., 0]
    kx[..., 2, 0], kx[..., 2, 1] = -k[..., 1], k[..., 0]
    s = np.sin(theta)[..., None]
    c = np.cos(theta)[..., None]
    eye = np.broadcast_to(np.eye(3), (3, 3))
    return eye + s * kx + (1 - c) * (kx @ kx)


def forward_kinematics(poses: np.ndarray, betas: np.ndarray, trans: np.ndarray,
                       with_vertices: bool = False):
    """poses (T, 156) axis-angle, betas (16,), trans (T, 3) -> joints (T, 24, 3)."""
    md = load_model()
    poses = np.asarray(poses, float)
    n = poses.shape[0]
    body = poses[:, :66].reshape(n, 22, 3)          # 22 joints incl. both hands' roots
    hand = poses[:, 66:].reshape(n, 30, 3)

    v_shaped = md["v_template"] + md["shapedirs"] @ np.asarray(betas, float)
    j = md["J_regressor"] @ v_shaped

    full = np.concatenate([body, hand], axis=1)      # (n, 52, 3)
    rot = _rodrigues(full.reshape(-1, 3)).reshape(n, 52, 3, 3)
    # pose blendshapes use every non-root rotation, flattened row-major
    feat = (rot[:, 1:] - np.eye(3)).reshape(n, -1)   # (n, 51*9 = 459)
    pd = md["posedirs"].reshape(-1, feat.shape[1])
    v_posed = v_shaped[None] + (pd @ feat.T).T.reshape(n, -1, 3)

    parents = md["parents"]
    T = np.zeros((n, len(parents), 4, 4))
    T[:, :, 3, 3] = 1.0
    T[:, 0, :3, :3] = rot[:, 0]
    T[:, 0, :3, 3] = j[0]
    for i in range(1, len(parents)):
        p = parents[i]
        local = np.zeros((n, 4, 4))
        local[:, :3, :3] = rot[:, i]
        local[:, :3, 3] = j[i] - j[p]
        local[:, 3, 3] = 1.0
        T[:, i] = T[:, p] @ local

    joints = T[:, :, :3, 3] + np.asarray(trans, float)[:, None, :]
    if not with_vertices:
        return joints, None

    v_h = np.concatenate([v_posed, np.ones((n, v_posed.shape[1], 1))], axis=2)
    # linear blend skinning with the first 24 joints only (hands share their root)
    w = md["weights"]
    out = np.zeros((n, v_h.shape[1], 3))
    for k in range(w.shape[1]):
        out += w[:, k][None, :, None] * np.einsum("nij,nvj->nvi", T[:, k], v_h)[..., :3]
    return joints, out + np.asarray(trans, float)[:, None, :]


if __name__ == "__main__":
    import sys

    p = sys.argv[1] if len(sys.argv) > 1 else str(
        Path("artifacts/datasets/stroke50/c3d/50_StrokePiG/TVC03/.smpl_cache/"
             "BWA6_smplh_for_gmr.npz"))
    d = np.load(p, allow_pickle=True)
    joints, _ = forward_kinematics(d["poses"], d["betas"], d["trans"])
    print("joints", joints.shape)
    print("pelvis height range %.3f .. %.3f m" % (joints[:, 0, 2].min(), joints[:, 0, 2].max()))
    print("left knee y range %.3f .. %.3f m" % (joints[:, 4, 2].min(), joints[:, 4, 2].max()))
