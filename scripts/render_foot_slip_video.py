#!/usr/bin/env python3
"""Side-by-side video: frozen policy | finetuned policy, one fixed camera.

Both panels are driven by the same recorded clock, so the two columns always show
the same instant.  The overlay reports, per panel, the loaded foot and its
force-weighted tangential slip speed (the same quantity the diagnostic measures
at 2 ms; smoothed over 20 ms here so it is readable).

The camera is *fixed* rather than tracking the body: the point of these two
clips is that the finetuned model keeps walking while drifting sideways, and a
tracking camera would hide exactly that.

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/render_foot_slip_video.py --seed 0 --out reports/video/slip_seed0.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FORCE_N = 20.0


def slip_track(path: Path):
    d = np.load(path)
    t = np.asarray(d["t"], float)
    dt = float(d["dt_phys"])
    w = max(1, int(round(0.02 / dt)))
    k = np.ones(w) / w
    out = {}
    for side in ("left", "right"):
        v = np.where(d[f"fn_{side[0]}"] > FORCE_N, d[f"v_{side[0]}"] * 100.0, 0.0)
        sm = np.convolve(v, k, mode="same")
        out[side] = np.where(d[f"fn_{side[0]}"] > FORCE_N, sm, np.nan)
    out["t"] = t
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--diag_root", default="runs/foot_slip_diag")
    ap.add_argument("--frozen", default=None)
    ap.add_argument("--ft", default=None)
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--motion_path", default="Stroke50/TVC03/BWA6_knee80")
    ap.add_argument("--out", required=True)
    ap.add_argument("--panel", type=int, nargs=2, default=[960, 540], metavar=("W", "H"))
    ap.add_argument("--every", type=int, default=5)     # control steps per frame
    args = ap.parse_args()

    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    import crutch_env
    from _env_builder import build_eval_bundle, env_data, env_model

    pw, ph = int(args.panel[0]), int(args.panel[1])
    crutch_env.install(mount=None, render_size=(pw, ph))
    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.motion_path,
                              horizon=4000)
    env = bundle.env
    model, data = env_model(env), env_data(env)
    if (model.vis.global_.offwidth, model.vis.global_.offheight) != (pw, ph):
        raise SystemExit(f"offscreen buffer is {model.vis.global_.offwidth}x"
                         f"{model.vis.global_.offheight}, expected {pw}x{ph}")

    arms = []
    for name, p in (("frozen", args.frozen or f"runs/right_knee_fix/knee80/stochastic/"
                                             f"stochastic_seed{args.seed}.npz"),
                    ("finetuned", args.ft or f"runs/right_knee_finetune/knee80/stochastic/"
                                             f"stochastic_seed{args.seed}.npz")):
        p = Path(p)
        d = np.load(p)
        meta = json.loads(p.with_suffix(".json").read_text())
        arms.append({"name": name, "qpos": np.asarray(d["qpos"], float),
                     "time": np.asarray(d["time"], float), "reason": meta["reason"],
                     "slip": slip_track(Path(args.diag_root) / f"{name}_seed{args.seed}.npz")})

    renderer = mujoco.Renderer(model, height=ph, width=pw)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # nearly front-on, wide enough that seed 0's 2.1 m sideways drift stays in
    # frame while both figures keep the same scale
    cam.lookat[:] = [1.8, 1.3, 0.9]
    cam.distance = 5.0
    cam.azimuth = 175.0
    cam.elevation = -20.0

    font = None
    for cand in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/arphic/uming.ttc"):
        try:
            font = ImageFont.truetype(cand, size=max(12, ph // 26))
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    def status(a, t_now):
        sk = a["slip"]
        i = int(np.argmin(np.abs(sk["t"] - t_now)))
        parts, vals = [], []
        for side, tag in (("left", "左"), ("right", "右")):
            v = sk[side][i]
            if np.isfinite(v):
                parts.append(f"{tag}足")
                vals.append(v)
        if not parts:
            return "承重: 无（腾空/已结束）", 0.0
        return "承重: " + "+".join(parts), float(np.mean(vals))

    def panel(qpos, t_rel, label, stance, v_slip, done):
        data.qpos[:] = qpos
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render().copy())
        draw = ImageDraw.Draw(img)
        step = max(12, ph // 18)
        draw.rectangle([0, 0, pw, 3 * step + 14], fill=(0, 0, 0))
        draw.text((10, 6), label, fill=(255, 255, 255), font=font)
        draw.text((10, 6 + step), f"t={t_rel:5.2f}s  {stance}",
                  fill=(190, 255, 190), font=font)
        vtxt = f"滑速 {v_slip:6.1f} cm/s" if np.isfinite(v_slip) else "滑速   ——"
        draw.text((10, 6 + 2 * step), vtxt, fill=(255, 255, 0), font=font)
        if done:
            bbox = draw.textbbox((0, 0), done, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            y = ph - h - 20
            draw.rectangle([0, y - 8, pw, ph], fill=(120, 0, 0))
            draw.text((10, y), done, fill=(255, 255, 255), font=font)
        return np.asarray(img)

    n_last = max(len(a["time"]) for a in arms)
    n = n_last + 25                       # hold so both end banners are visible
    frames = []
    labels = {"frozen": "冻结策略", "finetuned": "微调策略"}
    for i in range(0, n, args.every):
        t_rel = i / 100.0
        cols = []
        for a in arms:
            if i < len(a["time"]):
                s, v = status(a, float(a["time"][i]))
                cols.append(panel(a["qpos"][i], t_rel, labels[a["name"]], s, v, None))
            else:
                j = len(a["time"]) - 1
                reason = "跌倒" if a["reason"] == "physical_fall" else a["reason"]
                cols.append(panel(a["qpos"][j], t_rel, labels[a["name"]], "承重: —（已结束）",
                                  float("nan"),
                                  f"ended: {reason} @ {a['time'][j]:.2f}s"))
        frames.append(np.hstack(cols))

    fps = 100.0 / args.every
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=9,
                            macro_block_size=1, pixelformat="yuv420p",
                            ffmpeg_params=["-crf", "18", "-preset", "slow"]) as w:
        for f in frames:
            w.append_data(f)
    print(f"wrote {out}  {len(frames)} frames  {2*pw}x{ph}  {fps:.1f} fps  "
          f"(t = 0.00 .. {args.every*(len(frames)-1)/100.0:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
