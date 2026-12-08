#!/usr/bin/env python3
"""Play the three representations of one patient step side by side.

Same timestamps, same metre scale, same viewing angle, three panels:

    A  raw C3D            the measured marker skeleton
    B  SMPL-H fit         the fitted body, re-computed by forward kinematics
    C  MyoFullBody ref    the reference qpos rendered by MuJoCo

The point is to make the layer where the patient's motion changes visible instead
of inferable.  Each panel is centred on its own pelvis so the three can share one
coordinate window, and every frame is stamped with the simulation time and both
knee flexions measured the same way in all three panels (joint positions, not
joint angles).

    PYTHONPATH=external/MuscleMimic:scripts .venv-gmr/bin/python \\
        scripts/render_layer_compare.py --t0 2.75 --t1 4.50 \\
        --out runs/reference_audit/TVC03_layers.mp4
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Serif CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from reference_layer_audit import (c3d_knee, label_index, ref_knee, sagittal_flexion)

C3D_BONES = [
    ("LASI", "RASI"), ("LPSI", "RPSI"), ("LASI", "LPSI"), ("RASI", "RPSI"),
    ("LASI", "STRN"), ("RASI", "STRN"), ("STRN", "CLAV"), ("CLAV", "C7"),
    ("C7", "T10"), ("C7", "LFHD"), ("C7", "RFHD"), ("LFHD", "RFHD"),
    ("LFHD", "LBHD"), ("RFHD", "RBHD"), ("LBHD", "RBHD"), ("C7", "LBHD"),
    ("LSHO", "LELB"), ("LELB", "LWRA"), ("LWRA", "LFIN"), ("LSHO", "CLAV"),
    ("RSHO", "RELB"), ("RELB", "RWRA"), ("RWRA", "RFIN"), ("RSHO", "CLAV"),
    ("LASI", "LKNE"), ("LKNE", "LANK"), ("LANK", "LTOE"), ("LANK", "LHEE"),
    ("LHEE", "LTOE"), ("LTHI", "LKNE"),
    ("RASI", "RKNE"), ("RKNE", "RANK"), ("RANK", "RTOE"), ("RANK", "RHEE"),
    ("RHEE", "RTOE"), ("RTHI", "RKNE"),
]

SMPL_BONES = [
    (0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (4, 7), (5, 8), (7, 10), (8, 11),
    (3, 6), (6, 9), (9, 12), (9, 13), (9, 14), (12, 15), (13, 16), (14, 17),
    (16, 18), (17, 19), (18, 20), (19, 21), (1, 16), (2, 17),
]


def c3d_points(c3d, frame):
    p = c3d["pts"][:3, :, frame].T.astype(float) / 1000.0
    return p


def smpl_points(joints, frame):
    j = joints[frame].copy()
    # the fit lives in the C3D frame; make x the walking direction and z up
    return j


def draw_skeleton(ax, pts, bones, idx, colour, knee_pts=None, lw=2.0):
    for a, b in bones:
        if a not in idx or b not in idx:
            continue
        pa, pb = pts[idx[a]], pts[idx[b]]
        if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
            continue
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]], color=colour, lw=lw,
                solid_capstyle="round")
    if knee_pts:
        for (x, y, z), c in knee_pts:
            ax.scatter([x], [y], [z], s=45, color=c, depthshade=False, zorder=5)


def draw_smpl(ax, joints, frame, colour):
    j = joints[frame]
    for a, b in SMPL_BONES:
        pa, pb = j[a], j[b]
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]], color="#22223b", lw=2.4,
                solid_capstyle="round")


def write_video(frames, out: Path, fps: int) -> None:
    """Encode PNG frames to mp4 with whatever encoder this environment has."""
    import imageio.v2 as imageio

    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                        "-i", str(Path(frames[0]).parent / "f%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
                       check=True)
        return
    try:                                     # imageio ships its own ffmpeg binary
        with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=7,
                                macro_block_size=1, pixelformat="yuv420p") as w:
            for f in frames:
                w.append_data(imageio.imread(f))
        return
    except Exception as exc:                 # last resort: OpenCV
        import cv2

        img = cv2.imread(str(frames[0]))
        h, w_ = img.shape[:2]
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w_, h))
        for f in frames:
            vw.write(cv2.imread(str(f)))
        vw.release()
        print(f"note: fell back to OpenCV after {type(exc).__name__}", file=sys.stderr)


def set_camera(ax, elev=0, azim=-90, half=0.48):
    """Sagittal view with the pelvis at the origin: x forward, z up.

    Looking along y is what makes knee flexion readable; a three-quarter view
    hides it behind the other leg on a walking figure.
    """
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_zlim(-0.98, 1.02)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1.25, 1.25, 2.0))
    ax.set_axis_off()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c3d", required=True)
    ap.add_argument("--smpl", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--t0", type=float, default=2.75)
    ap.add_argument("--t1", type=float, default=4.50)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from reference_layer_audit import load_c3d
    from _smpl_fk import forward_kinematics

    c3d = load_c3d(args.c3d)
    fps_c3d = c3d["fps"]
    idx = c3d["idx"]
    d = np.load(args.smpl, allow_pickle=True)
    joints, _ = forward_kinematics(d["poses"], d["betas"], d["trans"])

    kL, kR = c3d_knee(c3d, "L"), c3d_knee(c3d, "R")
    sL = sagittal_flexion(joints[:, 1], joints[:, 4], joints[:, 7], drop_axis=1)
    sR = sagittal_flexion(joints[:, 2], joints[:, 5], joints[:, 8], drop_axis=1)
    rL, rR, _ = ref_knee(args.key)
    ref_npz = np.load(Path.home() / ".musclemimic/caches/AMASS/MyoFullBody/gmr" / f"{args.key}.npz",
                      allow_pickle=True)
    ref_offset = 4          # frames, from reference_layer_audit.py

    import mujoco
    import musclemimic_models

    xml = Path(musclemimic_models.__path__[0]) / "model/body/myofullbody.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(m)

    # Draw the reference as a stick figure too, from body origins.  Rendering it
    # with the MuJoCo offscreen renderer would make panel 3 the only shaded one,
    # and a visual-style difference is exactly what a layer comparison must not
    # introduce.  Positions are also the same quantity the knee measure uses.
    chains = [
        ("pelvis", "lumbar5"), ("lumbar5", "lumbar1"), ("lumbar1", "thorax"),
        ("thorax", "cervical_spine"), ("cervical_spine", "head"),
        ("thorax", "clavicle_l"), ("clavicle_l", "humerus_l"), ("humerus_l", "ulna_l"),
        ("ulna_l", "lunate_l"), ("thorax", "clavicle_r"), ("clavicle_r", "humerus_r"),
        ("humerus_r", "ulna_r"), ("ulna_r", "lunate_r"),
        ("pelvis", "femur_l"), ("femur_l", "tibia_l"), ("tibia_l", "talus_l"),
        ("talus_l", "calcn_l"), ("pelvis", "femur_r"), ("femur_r", "tibia_r"),
        ("tibia_r", "talus_r"), ("talus_r", "calcn_r"),
    ]
    body_ids = []
    for a, b in chains:
        try:
            body_ids.append((m.body(a).id, m.body(b).id))
        except Exception:
            pass
    names = [str(x) for x in ref_npz["joint_names"]]
    adr, a = {}, 0
    for n, t in zip(names, ref_npz["jnt_type"]):
        adr[n] = a
        a += {0: 7, 3: 1, 2: 1}.get(int(t), 1)

    frames = np.arange(int(args.t0 * fps_c3d), int(args.t1 * fps_c3d),
                       max(1, int(round(fps_c3d / args.fps))))
    tmp = Path(tempfile.mkdtemp(prefix="layers_"))
    written = 0
    for n, f in enumerate(frames):
        t = f / fps_c3d
        fig = plt.figure(figsize=(13.2, 5.6), dpi=120)
        axes = [fig.add_subplot(1, 3, k + 1, projection="3d") for k in range(3)]
        ax_img = axes[2]

        # A: C3D markers
        pw = c3d_points(c3d, f)
        i = {k: v for k, v in idx.items()}
        mid = (pw[i["LASI"]] + pw[i["RASI"]]) / 2
        pw_c = pw - mid
        draw_skeleton(axes[0], pw_c, C3D_BONES, i, "#2a6f97",
                      knee_pts=[(pw_c[i["LKNE"]], "#1b9e77"), (pw_c[i["RKNE"]], "#d95f02")])
        set_camera(axes[0])
        axes[0].set_title("① 原始 C3D 标记点", fontsize=11)
        axes[0].text2D(0.02, 0.94, f"膝 L {kL[f]:.0f}°  R {kR[f]:.0f}°", transform=axes[0].transAxes,
                       fontsize=9, color="#333")

        # B: SMPL-H fit
        js = smpl_points(joints, f)
        mid = (js[1] + js[2]) / 2
        js_c = js - mid
        draw_smpl(axes[1], js_c[None], 0, "#8d99ae")
        axes[1].scatter([js_c[4][0]], [js_c[4][1]], [js_c[4][2]], s=45, color="#1b9e77", depthshade=False)
        axes[1].scatter([js_c[5][0]], [js_c[5][1]], [js_c[5][2]], s=45, color="#d95f02", depthshade=False)
        set_camera(axes[1])
        axes[1].set_title("② SMPL-H 拟合（前向运动学）", fontsize=11)
        axes[1].text2D(0.02, 0.94, f"膝 L {sL[f]:.0f}°  R {sR[f]:.0f}°", transform=axes[1].transAxes,
                       fontsize=9, color="#333")

        # C: MyoFullBody reference, same joint-position measure, same drawing
        rf = min(f + ref_offset, len(ref_npz["qpos"]) - 1)
        data.qpos[:] = 0.0
        for name, src in adr.items():
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            w = {0: 7, 3: 1, 2: 1}.get(int(m.jnt_type[jid]), 1)
            data.qpos[m.jnt_qposadr[jid]:m.jnt_qposadr[jid] + w] = ref_npz["qpos"][rf, src:src + w]
        mujoco.mj_kinematics(m, data)
        centre = data.xpos[m.body("pelvis").id].copy()
        for a, b in body_ids:
            pa, pb = data.xpos[a] - centre, data.xpos[b] - centre
            axes[2].plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]], color="#2a6f97",
                         lw=2.2, solid_capstyle="round")
        for nm, c in ((("tibia_l"), "#1b9e77"), (("tibia_r"), "#d95f02")):
            kp = data.xpos[m.body(nm).id] - centre
            axes[2].scatter([kp[0]], [kp[1]], [kp[2]], s=45, color=c, depthshade=False)
        set_camera(axes[2])
        axes[2].set_title("③ MyoFullBody 参考", fontsize=11)
        axes[2].text2D(0.02, 0.94, f"膝 L {rL[min(rf, len(rL) - 1)]:.0f}°  R {rR[min(rf, len(rR) - 1)]:.0f}°",
                       transform=axes[2].transAxes, fontsize=9, color="#333")

        fig.suptitle(f"同一时刻 t = {t:5.2f} s     三个表示的人体", fontsize=12, y=0.99)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        path = tmp / f"f{n:04d}.png"
        fig.savefig(path, facecolor="white")
        plt.close(fig)
        written += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_video(sorted(tmp.glob("f*.png")), out, args.fps)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {out} ({written} frames, {args.t0:.2f}-{args.t1:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
