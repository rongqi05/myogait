#!/usr/bin/env python3
"""Side-by-side video: knee80 reference | frozen replay | finetuned replay.

One camera, one physical clock.  Every panel is driven by the same control-step
index, which is also the reference frame index (both replays start at frame 0 and
advance one reference frame per control step), so the three columns show the same
instant.

When an episode ends early, that column keeps showing its last frame with the end
reason burnt in -- the fall itself is kept, not cut away.

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/render_knee80_finetune_video.py --seed 1 \\
        --out reports/video/knee80_seed1.mp4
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
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--frozen", default=None,
                    help="frozen-policy npz (default runs/right_knee_fix/knee80/stochastic/...)")
    ap.add_argument("--ft", default=None,
                    help="finetuned-policy npz (default runs/right_knee_finetune/knee80/stochastic/...)")
    ap.add_argument("--ref_npz", default=str(Path.home() / ".musclemimic/caches/AMASS/"
                                             "MyoFullBody/gmr/Stroke50/TVC03/BWA6_knee80.npz"))
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--motion_path", default="Stroke50/TVC03/BWA6_knee80")
    ap.add_argument("--out", required=True)
    ap.add_argument("--panel", type=int, nargs=2, default=[640, 720], metavar=("W", "H"))
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--fps", type=float, default=None)
    args = ap.parse_args()

    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    import crutch_env
    from _env_builder import build_eval_bundle, env_data, env_model

    frozen_p = Path(args.frozen or f"runs/right_knee_fix/knee80/stochastic/stochastic_seed{args.seed}.npz")
    ft_p = Path(args.ft or f"runs/right_knee_finetune/knee80/stochastic/stochastic_seed{args.seed}.npz")
    for p in (frozen_p, ft_p):
        if not p.exists():
            raise SystemExit(f"missing {p}")

    pw, ph = int(args.panel[0]), int(args.panel[1])
    crutch_env.install(mount=None, render_size=(pw, ph))
    bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=args.motion_path,
                              horizon=4000)
    env = bundle.env
    model, data = env_model(env), env_data(env)
    if (model.vis.global_.offwidth, model.vis.global_.offheight) != (pw, ph):
        raise SystemExit(f"offscreen buffer is {model.vis.global_.offwidth}x"
                         f"{model.vis.global_.offheight}, expected {pw}x{ph}")
    knee_adr = int(model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_angle_r")])

    ref = np.load(args.ref_npz)
    ref_qpos = np.asarray(ref["qpos"], float)
    ref_knee = np.degrees(ref_qpos[:, knee_adr])

    def load(p: Path):
        d = np.load(p)
        meta = json.loads(p.with_suffix(".json").read_text())
        t = np.asarray(d["time"], float)
        force = np.asarray(d["contact_right_force"], float)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
        return {"qpos": np.asarray(d["qpos"], float),
                "knee": np.degrees(np.asarray(d["qpos"], float)[:, knee_adr]),
                "stance": stance_mask(force, dt), "reason": meta["reason"],
                "n": len(t), "t0": float(t[0])}

    arms = [("knee80 参考", None, None), ("冻结策略", load(frozen_p), None),
            ("微调策略", load(ft_p), None)]

    n_ref = len(ref_qpos)
    # Run past the longest arm by ~0.25 s so that *every* arm gets its end banner
    # on screen; otherwise the arm that ends last has no frame showing why.
    n_last = max(a[1]["n"] for a in arms[1:])
    n = min(n_ref, n_last + 25)

    renderer = mujoco.Renderer(model, height=ph, width=pw)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = 1
    cam.distance = 3.6
    cam.azimuth = 128.0
    cam.elevation = -8.0

    # The labels are Chinese: DejaVu has no CJK glyphs and draws empty boxes.
    font = None
    for cand in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/truetype/arphic/uming.ttc"):
        try:
            font = ImageFont.truetype(cand, size=max(12, ph // 34))
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    def panel(qpos: np.ndarray, label: str, t_rel: float, knee_deg: float,
              contact: str, done: str | None) -> np.ndarray:
        data.qpos[:] = qpos
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render().copy())
        draw = ImageDraw.Draw(img)
        step = max(12, ph // 20)
        draw.rectangle([0, 0, pw, 3 * step + 16], fill=(0, 0, 0))
        draw.text((10, 8), label, fill=(255, 255, 255), font=font)
        draw.text((10, 8 + step), f"t={t_rel:5.2f}s  knee_r={knee_deg:6.2f}deg", fill=(255, 255, 0), font=font)
        draw.text((10, 8 + 2 * step), f"right foot: {contact}", fill=(190, 255, 190), font=font)
        if done:
            bbox = draw.textbbox((0, 0), done, font=font)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            y = ph - h - 24
            draw.rectangle([0, y - 8, pw, ph], fill=(120, 0, 0))
            draw.text((10, y), done, fill=(255, 255, 255), font=font)
        return np.asarray(img)

    idx = list(range(0, n, args.every))
    frames = []
    for i in idx:
        t_rel = i / 100.0
        cols = []
        # reference panel
        qi = min(i, n_ref - 1)
        cols.append(panel(ref_qpos[qi], "knee80 参考", t_rel, float(ref_knee[qi]), "-", None))
        for label, a, _ in arms[1:]:
            if i < a["n"]:
                cols.append(panel(a["qpos"][i], label, t_rel, float(a["knee"][i]),
                                  "stance" if a["stance"][i] else "swing", None))
            else:
                # hold the last frame and state why the episode is over
                j = a["n"] - 1
                reason = ("跌倒" if a["reason"] == "physical_fall" else a["reason"])
                cols.append(panel(a["qpos"][j], label, t_rel, float(a["knee"][j]),
                                  "stance" if a["stance"][j] else "swing",
                                  f"ended: {reason} @ {a['n']/100.0:.2f}s"))
        frames.append(np.hstack(cols))

    fps = args.fps if args.fps is not None else 1.0 / (0.01 * args.every)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=9,
                            macro_block_size=1, pixelformat="yuv420p",
                            ffmpeg_params=["-crf", "18", "-preset", "slow"]) as w:
        for f in frames:
            w.append_data(f)
    print(f"wrote {out}  {len(frames)} frames  {3*pw}x{ph}  {fps:.2f} fps  "
          f"(steps 0..{idx[-1]} of {n})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
