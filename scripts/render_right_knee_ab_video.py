#!/usr/bin/env python3
"""Side-by-side video: GMR reference | arm A | arm B, one camera, one clock.

Each panel shows the same instant of the same episode.  The reference panel is
the MyoFullBody skeleton placed on the reference qpos, so all three panels share
model geometry and camera; A and B are their own recorded qpos.  The overlay
carries only values that can be recomputed from the recording: time, right knee
angle, and the right-foot contact state (force > 20 N inside an audited stance).

Run::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \
        scripts/render_right_knee_ab_video.py --seed 0 \
        --out reports/video/right_knee_ab_seed0.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from playback_contact_audit import FORCE_N, MERGE_GAP_S, MIN_STANCE_S, episodes


def stance_mask(force: np.ndarray, dt: float) -> np.ndarray:
    mask = np.zeros(len(force), bool)
    for a, b in episodes(force > FORCE_N, dt, MERGE_GAP_S, MIN_STANCE_S):
        mask[a : b + 1] = True
    return mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/right_knee_ab")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--motion_path", default="Stroke50/TVC03/BWA6")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="reports/video/right_knee_ab_seed0.mp4")
    ap.add_argument("--panel", type=int, nargs=2, default=[960, 720], metavar=("W", "H"))
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--max_seconds", type=float, default=None)
    args = ap.parse_args()

    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    import crutch_env
    from _env_builder import build_eval_bundle, env_data, env_model

    root = Path(args.root)
    pw, ph = int(args.panel[0]), int(args.panel[1])

    # MuJoCo caps the offscreen buffer from the model XML, so the panel size has to
    # be injected before the model is built.
    crutch_env.install(mount=None, render_size=(pw, ph))
    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.motion_path,
                              horizon=4000)
    env = bundle.env
    model, data = env_model(env), env_data(env)
    if (model.vis.global_.offwidth, model.vis.global_.offheight) != (pw, ph):
        raise SystemExit(f"offscreen buffer is {model.vis.global_.offwidth}x"
                         f"{model.vis.global_.offheight}, expected {pw}x{ph}")

    joints = json.loads((root / "joints.json").read_text())
    knee = joints["knee_angle_r_qpos_addr"]

    runs = {}
    for arm in ("A", "B"):
        npz = root / arm / "stochastic" / f"stochastic_seed{args.seed}.npz"
        if not npz.exists():
            raise SystemExit(f"missing {npz}")
        r = np.load(npz)
        t = np.asarray(r["time"], float)
        dt = float(np.median(np.diff(t)))
        runs[arm] = {
            "t": t,
            "qpos": np.asarray(r["qpos"], float),
            "ref_qpos": np.asarray(r["ref_qpos"], float),
            "force": np.asarray(r["contact_right_force"], float),
            "stance": stance_mask(np.asarray(r["contact_right_force"], float), dt),
            "dt": dt,
        }

    n = min(len(runs["A"]["t"]), len(runs["B"]["t"]))
    if args.max_seconds is not None:
        n = min(n, int(round(args.max_seconds / runs["A"]["dt"])) + 1)

    renderer = mujoco.Renderer(model, height=ph, width=pw)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = 1
    cam.distance = 3.6
    cam.azimuth = 128.0
    cam.elevation = -8.0

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                                  size=max(12, ph // 36))
    except Exception:
        font = ImageFont.load_default()

    def panel(q, label: str, t_rel: float, knee_deg: float, contact: str) -> np.ndarray:
        data.qpos[:] = q
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render().copy())
        d = ImageDraw.Draw(img)
        step = max(12, ph // 20)
        d.rectangle([0, 0, pw, 3 * step + 16], fill=(0, 0, 0))
        d.text((10, 8), label, fill=(255, 255, 255), font=font)
        d.text((10, 8 + step), f"t={t_rel:5.2f}s  knee_r={knee_deg:6.2f}deg", fill=(255, 255, 0), font=font)
        d.text((10, 8 + 2 * step), f"right foot: {contact}", fill=(190, 255, 190), font=font)
        return np.asarray(img)

    idx = list(range(0, n, args.every))
    frames = []
    for i in idx:
        t_rel = float(runs["A"]["t"][i] - runs["A"]["t"][0])
        ref_q = runs["A"]["ref_qpos"][i]
        pa = panel(ref_q, f"GMR reference (seed {args.seed})", t_rel,
                   float(np.rad2deg(ref_q[knee])), "-")
        pb = panel(runs["A"]["qpos"][i], "arm A  lambda=0.00", t_rel,
                   float(np.rad2deg(runs["A"]["qpos"][i][knee])),
                   "stance" if runs["A"]["stance"][i] else "swing")
        pc = panel(runs["B"]["qpos"][i], "arm B  lambda=0.15", t_rel,
                   float(np.rad2deg(runs["B"]["qpos"][i][knee])),
                   "stance" if runs["B"]["stance"][i] else "swing")
        frames.append(np.hstack([pa, pb, pc]))

    fps = args.fps if args.fps is not None else 1.0 / (runs["A"]["dt"] * args.every)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=9,
                            macro_block_size=1, pixelformat="yuv420p",
                            ffmpeg_params=["-crf", "18", "-preset", "slow"]) as w:
        for f in frames:
            w.append_data(f)
    print(f"wrote {out}  {len(frames)} frames  {3 * pw}x{ph}  {fps:.2f} fps  "
          f"({len(idx) * args.every} of {n} steps, every {args.every})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
