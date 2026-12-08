#!/usr/bin/env python3
"""Side view of the left foot through its longest loaded interval.

The quantitative panels can say "the heel and the toe both moved 0.5 m while the
foot was loaded", but not whether that looks like a foot skating along the floor
or like a foot rolling.  This renders the same interval from the side, with the
heel and toe forward positions and the vertical force stamped on every frame, so
the two can be checked against each other.

    .venv/bin/python scripts/render_left_foot_side.py \\
        --npz runs/patient_import/Stroke50/TVC03/BWA6/stochastic/stochastic_seed0.npz \\
        --out runs/reference_audit/left_foot_side.mp4
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step_alignment import Kinematics, joint_map, merged_runs  # noqa: E402

CACHE = Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr/Stroke50/TVC03/BWA6.npz"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--fps", type=int, default=25)
    # the model XML caps the offscreen buffer at 640x480; render at that size
    # and upscale afterwards, otherwise Renderer refuses to build
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--scale", type=float, default=1.6)
    args = ap.parse_args()

    import mujoco

    ev = np.load(args.npz, allow_pickle=True)
    t = np.asarray(ev["time"], float)
    qpos = np.asarray(ev["qpos"], float)
    dt = float(np.median(np.diff(t)))
    cache = np.load(CACHE, allow_pickle=True)
    adr = joint_map(cache["joint_names"], cache["jnt_type"])

    kin = Kinematics()
    feet, _ = kin.run(qpos, adr)

    force = np.asarray(ev["contact_left_force"], float)
    runs = merged_runs(force > 20.0, dt)
    a, b = max(runs, key=lambda r: r[1] - r[0])
    t0 = args.start if args.start is not None else float(t[max(a - 20, 0)])
    t1 = args.end if args.end is not None else float(t[min(b + 20, len(t) - 1)])

    m = kin.m
    d = kin.d
    renderer = mujoco.Renderer(m, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # A camera that follows the foot would hide the slip, so it is fixed at the
    # middle of the interval and framed on the feet: the foot then visibly
    # travels across the image while the floor grid stays put.
    x_mid = float((feet[a, 0, 0] + feet[b, 0, 0]) / 2)
    cam.distance = 1.35
    cam.elevation = -12
    cam.azimuth = 90          # look along the walking axis: x runs across the frame
    cam.lookat[:] = (x_mid, 0.0, 0.18)

    frames = [i for i in range(len(t)) if t0 <= t[i] <= t1]
    step = max(1, int(round(1.0 / (args.fps * dt))))
    frames = frames[::step]

    tmp = Path(tempfile.mkdtemp(prefix="leftfoot_"))
    written = 0
    for k, i in enumerate(frames):
        d.qpos[:] = 0.0
        for name, src in adr.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            w = {0: 7, 3: 1, 2: 1}.get(int(m.jnt_type[jid]), 1)
            at = m.jnt_qposadr[jid]
            d.qpos[at:at + w] = qpos[i, src:src + w]
        mujoco.mj_forward(m, d)
        # keep the body in frame without moving the camera, so the floor is a
        # fixed reference and any foot motion is unambiguous
        renderer.update_scene(d, cam)
        img = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        if args.scale != 1.0:
            img = cv2.resize(img, None, fx=args.scale, fy=args.scale,
                             interpolation=cv2.INTER_CUBIC)

        hx, tx = feet[i, 0, 0], feet[i, 2, 0]
        bar = img.copy()
        cv2.rectangle(bar, (0, 0), (bar.shape[1], 86), (255, 255, 255), -1)
        img = cv2.addWeighted(bar, 0.75, img, 0.25, 0)
        cv2.putText(img, f"t = {t[i]:.2f} s   left Fz = {force[i]:.0f} N", (14, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
        cv2.putText(img, f"heel x = {hx:+.3f} m    toe x = {tx:+.3f} m    "
                        f"toe-heel = {tx - hx:+.3f} m",
                    (14, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (60, 60, 60), 1)
        cv2.imwrite(str(tmp / f"f{k:04d}.png"), img)
        written += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        import subprocess
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
                        "-i", str(tmp / "f%04d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "20", str(out)], check=True)
    else:
        import imageio.v2 as imageio
        with imageio.get_writer(str(out), fps=args.fps, codec="libx264", quality=7,
                                macro_block_size=1, pixelformat="yuv420p") as w:
            for f in sorted(tmp.glob("f*.png")):
                w.append_data(imageio.imread(f))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {out} ({written} frames, {t0:.2f}-{t1:.2f} s, longest loaded interval)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
