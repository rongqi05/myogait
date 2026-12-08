#!/usr/bin/env python3
"""Per-side muscle output of the frozen full-strength policy on a given reference.

Question this answers: when an F0 = 1.0 (fully innervated on *both* sides)
musculoskeletal model is asked to imitate a hemiparetic walking reference, how
far apart are the muscle outputs of the paretic and the non-paretic side?

Everything here is read back from an ``eval_walk.py`` episode: ``actuator_force``
and ``act`` are per-muscle arrays in the same order as ``model.nu``, so the
anatomical groups from ``_env_builder.muscle_groups`` classify them directly.

Reported per side (left_lower/right_lower, left_upper/right_upper,
left_trunk/right_trunk) and per muscle:

    mean_act        mean activation, 0..1 (neural drive the policy asks for)
    mean_abs_force  mean |F|, newtons, over the walking window
    impulse         integral of |F| dt, newton-seconds
    pct_bw          mean |F| as a percentage of body weight force

and the asymmetry index ``AI = (P - N) / (P + N)`` with ``P`` = paretic side, so
AI > 0 means the paretic side generates more.

Usage:
    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \
        scripts/analyze_side_force.py --eval_npz runs/.../stochastic_seed0.npz \
        --motion_path Stroke50/TVC33/BWA04 --paretic left \
        --out runs/side_force/TVC33_BWA04.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

CHECKPOINT = "artifacts/checkpoints/checkpoint_12500"

GROUP_SIDES = {
    "lower": ("left_lower", "right_lower"),
    "upper": ("left_upper", "right_upper"),
    "trunk": ("left_trunk", "right_trunk"),
}

# Sagittal joints whose excursion the imitation target specifies, so the
# kinematic asymmetry of reference and of the achieved motion can be put next to
# the muscle-force asymmetry.
JOINTS = (("knee", "knee_angle_"), ("ankle", "ankle_angle_"), ("hip", "hip_flexion_"))
SIDE_SUFFIX = {"left": "l", "right": "r"}


def actuator_groups(motion_path: str, checkpoint: str = CHECKPOINT):
    """Groups, body-weight force and joint addresses, from a model built like eval does."""
    import mujoco

    from _env_builder import build_eval_bundle, env_model, muscle_groups

    bundle = build_eval_bundle(
        checkpoint_path=checkpoint,
        motion_path=motion_path,
        start_step=0,
        traj_index=0,
        strict_termination=False,
        horizon=None,
    )
    model = env_model(bundle.env)
    groups = muscle_groups(model)
    bw = float(sum(model.body_mass) * 9.81)

    adr = {}
    for joint, prefix in JOINTS:
        for side, suf in SIDE_SUFFIX.items():
            name = f"{prefix}{suf}"
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                continue
            adr[(joint, side)] = (int(model.jnt_qposadr[jid]), int(model.jnt_type[jid]))
    return groups, bw, adr


def joint_rom(qpos: np.ndarray, adr: dict) -> dict:
    """Range of motion per (joint, side), degrees."""
    out = {}
    for (joint, side), (a, jtype) in adr.items():
        if jtype != 3:      # hinge only
            continue
        y = np.degrees(np.asarray(qpos)[:, a])
        out[f"{joint}_{side}"] = {"rom_deg": round(float(y.max() - y.min()), 2),
                                  "min_deg": round(float(y.min()), 2),
                                  "max_deg": round(float(y.max()), 2)}
    return out


def rom_asymmetry(rom: dict, paretic: str) -> dict:
    other = "right" if paretic == "left" else "left"
    out = {}
    for joint, _ in JOINTS:
        kp, kn = f"{joint}_{paretic}", f"{joint}_{other}"
        if kp in rom and kn in rom:
            out[joint] = round(asymmetry(rom[kp]["rom_deg"], rom[kn]["rom_deg"]), 4)
    return out


def side_stats(force: np.ndarray, act: np.ndarray, idx: list[int], dt: float,
               bw: float) -> dict:
    f = np.abs(force[:, idx])
    a = act[:, idx]
    return {
        "n_muscles": len(idx),
        "mean_act": float(a.mean()),
        "mean_abs_force_N": float(f.mean()),
        "impulse_Ns": float(f.sum() * dt),
        "pct_bw": float(f.mean() / bw * 100.0),
        "peak_abs_force_N": float(f.max()),
        "p95_abs_force_N": float(np.percentile(f, 95)),
    }


def asymmetry(paretic: float, nonparetic: float) -> float:
    total = abs(paretic) + abs(nonparetic)
    return float((abs(paretic) - abs(nonparetic)) / total) if total > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_npz", required=True, nargs="+",
                    help="one or more npz written by eval_walk.py")
    ap.add_argument("--motion_path", required=True, help="same value passed to eval_walk")
    ap.add_argument("--paretic", choices=["left", "right"], required=True)
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--seconds", type=float, default=6.0,
                    help="compare the first N seconds so trials of different length stay comparable")
    ap.add_argument("--out", required=True,
                    help="output .json; with several episodes a summary .json sits beside it")
    args = ap.parse_args()

    groups, bw, adr = actuator_groups(args.motion_path, args.checkpoint)
    paretic = args.paretic
    other = "right" if paretic == "left" else "left"

    reports = []
    for path in args.eval_npz:
        reports.append(analyse_one(Path(path), groups, bw, adr, paretic, other,
                                   args.seconds, args.motion_path))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for rep in reports:
        show(rep, paretic, bw)
        per_muscle = rep.pop("_per_muscle")
        stem = out.with_suffix("") if len(reports) == 1 else \
            out.parent / f"{out.stem}_{Path(rep['eval_npz']).parent.parent.name}_{Path(rep['eval_npz']).stem}"
        stem.with_suffix(".json").write_text(json.dumps(rep, indent=2))
        with stem.with_suffix(".csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_muscle[0].keys()))
            w.writeheader()
            w.writerows(per_muscle)
        print(f"[wrote] {stem.with_suffix('.json').name} and {stem.with_suffix('.csv').name}")
    if len(reports) > 1:
        summarise(reports, out)
    return 0




def analyse_one(path: Path, groups: dict, bw: float, adr: dict, paretic: str,
                other: str, seconds: float, motion_path: str) -> dict:
    """All metrics of one episode: muscle output per side plus the kinematic chain."""
    d = np.load(path)
    force = np.asarray(d["actuator_force"], float)
    act = np.asarray(d["act"], float)
    t = np.asarray(d["time"], float) - float(d["time"][0])
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01

    n = min(int(round(seconds / dt)) + 1, len(t))
    force, act, t = force[:n], act[:n], t[:n]

    nu = force.shape[1]
    if max(max(g["indices"]) for g in groups.values()) >= nu:
        raise SystemExit(f"group indices exceed recorded actuator count {nu}")

    report: dict = {
        "eval_npz": str(path),
        "motion_path": motion_path,
        "paretic_side": paretic,
        "window_s": round(float(t[-1]), 3),
        "steps": int(n),
        "dt": dt,
        "body_weight_N": round(bw, 2),
        "groups": {},
        "asymmetry": {},
    }

    per_muscle: list[dict] = []
    for region in GROUP_SIDES:
        gi_p = groups[f"{paretic}_{region}"]["indices"]
        gi_n = groups[f"{other}_{region}"]["indices"]
        sp = side_stats(force, act, gi_p, dt, bw)
        sn = side_stats(force, act, gi_n, dt, bw)
        report["groups"][region] = {"paretic": sp, "nonparetic": sn}
        report["asymmetry"][region] = {
            "ai_mean_abs_force": round(asymmetry(sp["mean_abs_force_N"], sn["mean_abs_force_N"]), 4),
            "ai_mean_act": round(asymmetry(sp["mean_act"], sn["mean_act"]), 4),
            "force_ratio_p_over_n": round(sp["mean_abs_force_N"] / max(sn["mean_abs_force_N"], 1e-9), 4),
        }
        for side, gi, in ((paretic, gi_p), (other, gi_n)):
            names = groups[f"{side}_{region}"]["names"]
            for j, name in zip(gi, names):
                per_muscle.append({
                    "region": region, "side": side, "muscle": name,
                    "mean_act": round(float(act[:, j].mean()), 5),
                    "mean_abs_force_N": round(float(np.abs(force[:, j]).mean()), 3),
                    "pct_bw": round(float(np.abs(force[:, j]).mean() / bw * 100), 3),
                })

    qpos = np.asarray(d["qpos"], float)[:n]
    ref_qpos = np.asarray(d["ref_qpos"], float)[:n] if "ref_qpos" in d else None
    rom_ref = joint_rom(ref_qpos, adr) if ref_qpos is not None else {}
    rom_act = joint_rom(qpos, adr)
    report["rom_reference"] = rom_ref
    report["rom_achieved"] = rom_act
    report["rom_asymmetry_reference"] = rom_asymmetry(rom_ref, paretic)
    report["rom_asymmetry_achieved"] = rom_asymmetry(rom_act, paretic)

    if "contact_left" in d and "contact_right" in d:
        cl = np.asarray(d["contact_left"], float)[:n]
        cr = np.asarray(d["contact_right"], float)[:n]
        cp, cn = (cl, cr) if paretic == "left" else (cr, cl)
        report["contact_fraction"] = {"paretic": round(float(cp.mean()), 4),
                                      "nonparetic": round(float(cn.mean()), 4),
                                      "ai": round(asymmetry(cp.mean(), cn.mean()), 4)}

    all_p = [i for r in GROUP_SIDES for i in groups[f"{paretic}_{r}"]["indices"]]
    all_n = [i for r in GROUP_SIDES for i in groups[f"{other}_{r}"]["indices"]]
    tot_p = side_stats(force, act, all_p, dt, bw)
    tot_n = side_stats(force, act, all_n, dt, bw)
    report["total"] = {"paretic": tot_p, "nonparetic": tot_n,
                       "ai_mean_abs_force": round(asymmetry(tot_p["mean_abs_force_N"],
                                                           tot_n["mean_abs_force_N"]), 4),
                       "ai_mean_act": round(asymmetry(tot_p["mean_act"], tot_n["mean_act"]), 4)}
    report["_per_muscle"] = per_muscle
    return report


def show(report: dict, paretic: str, bw: float) -> None:
    print(f"\n{report['eval_npz']}")
    print(f"  {report['motion_path']}  paretic={paretic}  "
          f"window {report['window_s']:.2f}s  BW {bw:.1f} N")
    print(f"  {'region':7}{'paretic N':>11}{'nonpar N':>10}{'ratio':>7}"
          f"{'AI(force)':>11}{'AI(act)':>9}")
    for region in GROUP_SIDES:
        g, a = report["groups"][region], report["asymmetry"][region]
        print(f"  {region:7}{g['paretic']['mean_abs_force_N']:>11.2f}"
              f"{g['nonparetic']['mean_abs_force_N']:>10.2f}"
              f"{a['force_ratio_p_over_n']:>7.3f}{a['ai_mean_abs_force']:>11.3f}"
              f"{a['ai_mean_act']:>9.3f}")
    tp, tn = report["total"]["paretic"], report["total"]["nonparetic"]
    print(f"  {'total':7}{tp['mean_abs_force_N']:>11.2f}{tn['mean_abs_force_N']:>10.2f}"
          f"{tp['mean_abs_force_N']/max(tn['mean_abs_force_N'],1e-9):>7.3f}"
          f"{report['total']['ai_mean_abs_force']:>11.3f}"
          f"{report['total']['ai_mean_act']:>9.3f}")
    print("  kinematic asymmetry (ROM, paretic vs nonparetic), AI>0 = paretic moves more:")
    print(f"    {'joint':7}{'reference':>11}{'achieved':>10}")
    for joint, _ in JOINTS:
        r = report["rom_asymmetry_reference"].get(joint)
        a = report["rom_asymmetry_achieved"].get(joint)
        print(f"    {joint:7}{(f'{r:+.3f}' if r is not None else '    n/a'):>11}"
              f"{(f'{a:+.3f}' if a is not None else '   n/a'):>10}")
    if "contact_fraction" in report:
        c = report["contact_fraction"]
        print(f"    contact fraction  paretic {c['paretic']:.3f}  "
              f"nonparetic {c['nonparetic']:.3f}  AI {c['ai']:+.3f}")


def _agg(values: list[float]) -> dict:
    return {"mean": round(float(np.mean(values)), 4),
            "sd": round(float(np.std(values, ddof=1)), 4) if len(values) > 1 else 0.0,
            "min": round(float(np.min(values)), 4),
            "max": round(float(np.max(values)), 4), "n": len(values)}


def summarise(reports: list[dict], out_path: Path) -> dict:
    """Mean and spread of each asymmetry index over the given episodes."""
    blk = {"motion_path": reports[0]["motion_path"],
           "n_episodes": len(reports), "window_s": reports[0]["window_s"],
           "regions": {}, "rom_achieved": {}}
    for region in GROUP_SIDES:
        blk["regions"][region] = {
            "ai_mean_abs_force": _agg([r["asymmetry"][region]["ai_mean_abs_force"] for r in reports]),
            "ai_mean_act": _agg([r["asymmetry"][region]["ai_mean_act"] for r in reports]),
            "force_ratio_p_over_n": _agg([r["asymmetry"][region]["force_ratio_p_over_n"] for r in reports]),
        }
    blk["regions"]["total"] = {
        "ai_mean_abs_force": _agg([r["total"]["ai_mean_abs_force"] for r in reports]),
        "ai_mean_act": _agg([r["total"]["ai_mean_act"] for r in reports]),
    }
    for joint, _ in JOINTS:
        vals = [r["rom_asymmetry_achieved"][joint] for r in reports
                if joint in r["rom_asymmetry_achieved"]]
        if vals:
            blk["rom_achieved"][joint] = _agg(vals)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(blk, indent=2))
    lo = blk["regions"]["lower"]["ai_mean_abs_force"]
    up = blk["regions"]["upper"]["ai_mean_abs_force"]
    print(f"\n[summary over {len(reports)} episodes] AI(force) lower {lo['mean']:+.4f} +/- {lo['sd']:.4f}, "
          f"upper {up['mean']:+.4f} +/- {up['sd']:.4f}")
    print(f"[wrote] {out_path}")
    return blk


if __name__ == "__main__":
    raise SystemExit(main())
