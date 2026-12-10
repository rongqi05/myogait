#!/usr/bin/env python3
"""Re-render a recorded episode at higher resolution, from its own qpos.

The existing videos were rendered straight to mp4 at 640x480 and 1280x720, so
there is no higher-resolution source to recover.  But each run also stored the
per-step ``qpos``, and MuJoCo renders geometry at whatever buffer the model
allows -- so replaying those qpos at a larger size produces a genuinely sharper
image, not an upscaled one.

The camera and overlay are reproduced exactly as the original writers had them,
so the high-resolution export is the same shot rather than a new one:

  patient  tracking body 1, distance 3.6, azimuth 135, elevation -12,
           yellow ``mode seed step t`` + pelvis/trunk tilt overlay
  crutch   tracking body 1, distance 2.9, azimuth 128, elevation -8, no overlay

    export PYTHONPATH="$PWD/external/MuscleMimic:$PWD/scripts"
    .venv/bin/python scripts/render_hd.py \\
        --npz runs/patient_import/Stroke50/TVC33/BWA04/stochastic/stochastic_seed1.npz \\
        --motion_path Stroke50/TVC33/BWA04 --preset patient \\
        --size 1920 1080 --out reports/video/stochastic_seed1_1080p.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

PRESETS = {
    # name: (distance, azimuth, elevation, overlay)
    "patient": (3.6, 135.0, -12.0, True),
    "crutch": (2.9, 128.0, -8.0, False),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="recorded episode with qpos")
    ap.add_argument("--motion_path", required=True, help="reference used by the run")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--preset", choices=list(PRESETS), default="patient")
    ap.add_argument("--size", type=int, nargs=2, default=[1920, 1080], metavar=("W", "H"))
    ap.add_argument("--every", type=int, default=5, help="render every Nth control step")
    ap.add_argument("--fps", type=float, default=None, help="default: 1/(dt*every)")
    ap.add_argument("--frames", type=int, nargs=2, default=None, metavar=("START", "END"),
                    help="optional frame window, inclusive")
    ap.add_argument("--offset", type=int, default=0,
                    help="first control step to sample, so the export starts on the same "
                         "frame as the original recording")
    ap.add_argument("--label", default=None, help="overlay label, default from the npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import mujoco

    from _env_builder import build_eval_bundle, env_data, env_model
    import crutch_env

    width, height = int(args.size[0]), int(args.size[1])
    dist, azim, elev, overlay = PRESETS[args.preset]

    # MuJoCo refuses to allocate an offscreen buffer larger than the model's
    # <visual><global offwidth/offheight>, so the size has to go into the build.
    crutch_env.install(mount=None, render_size=(width, height))
    bundle = build_eval_bundle(checkpoint_path=args.checkpoint,
                              motion_path=args.motion_path, horizon=4000)
    env = bundle.env
    m, d = env_model(env), env_data(env)
    if (m.vis.global_.offwidth, m.vis.global_.offheight) != (width, height):
        raise SystemExit(f"offscreen buffer is {m.vis.global_.offwidth}x"
                         f"{m.vis.global_.offheight}, expected {width}x{height}")

    rec = np.load(args.npz, allow_pickle=True)
    qpos = np.asarray(rec["qpos"], float)
    if qpos.shape[1] != m.nq:
        raise SystemExit(f"recorded qpos has {qpos.shape[1]} entries, model has {m.nq}")
    times = np.asarray(rec["time"], float) if "time" in rec else np.arange(len(qpos)) * 0.01
    # The original videos stamp tilt values in a sign convention the current code
    # no longer emits (it returns magnitudes), and the recorded numbers do not
    # reproduce those frames exactly, so the label carries only the fields that
    # can be verified against the recording: which run, which step, which time.
    label = args.label or (
        f"{Path(args.npz).parent.parent.parent.name}" if args.preset == "crutch"
        else f"{Path(args.npz).stem.replace('_seed', ' seed=')}")

    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = 1
    cam.distance = dist
    cam.azimuth = azim
    cam.elevation = elev

    idx = np.arange(args.offset, len(qpos), args.every)
    if args.frames:
        lo, hi = args.frames
        idx = idx[(idx >= lo) & (idx <= hi)]

    frames = []
    for i in idx:
        d.qpos[:] = qpos[i]
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=cam)
        img = renderer.render().copy()
        if overlay:
            from PIL import Image, ImageDraw, ImageFont

            pil = Image.fromarray(img)
            draw = ImageDraw.Draw(pil)
            # scale the text with the frame so it reads the same at 1080p
            try:
                font = ImageFont.truetype(
                    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
                    size=max(16, height // 46))
            except Exception:
                font = ImageFont.load_default()
            step, t = int(i), float(times[i])
            draw.text((height // 64, height // 72),
                      f"{label}  step={step}  t={t:.2f}s",
                      fill=(255, 255, 0), font=font)
            img = np.asarray(pil)
        frames.append(img)

    fps = args.fps if args.fps is not None else 1.0 / (float(env.dt) * args.every)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=9,
                            macro_block_size=1, pixelformat="yuv420p",
                            ffmpeg_params=["-crf", "16", "-preset", "slow"]) as w:
        for f in frames:
            w.append_data(f)
    print(f"wrote {out}  {len(frames)} frames  {width}x{height}  {fps:.2f} fps  "
          f"(from {len(qpos)} recorded steps, every {args.every})")
    del label
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
