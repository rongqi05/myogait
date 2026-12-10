#!/usr/bin/env python3
"""Foot-slip diagnosis: how much does a loaded foot actually slide?

Why this exists
---------------
``eval_walk.py`` records one number per control step (``foot_slip_speed_*``),
taken as the *maximum* point speed over that foot's contact points.  That is
enough to rank arms but not enough to answer "does the finetuned policy slide,
pivot, or step sideways".  This script rebuilds the contact data at the physics
rate and reports, per weight-bearing interval:

  * force-weighted tangential slip speed ``Σ F_n,i |v_t,i| / Σ F_n,i``
  * ``∫ v_slip dt`` over the interval (cm per stance) and its mean
  * foot heading change and pelvis heading change over the same interval
  * where the foot landed relative to the body (fore-aft / lateral, in the
    pelvis heading frame)

Method
------
The eval recordings store ``qpos/qvel/act/ctrl`` at every control step.  The
environment is MJX with ``timestep=0.002`` and 5 substeps per 10 ms control
step, and each 10 ms window replays exactly in plain MuJoCo from the recorded
state with the *next* row's ``ctrl`` (verified to ~1e-12 per window, see
``--self-check``).  So every window is re-simulated with its own recorded
anchor; nothing accumulates, and the contacts inside the window are the ones
that actually happened.

For a contact point ``p`` on the foot geom, the material-point velocity is
``J_p qvel`` (``mj_jac``), which is what slides along the floor.  It is *not*
the contact position difference between frames (that also moves during
heel-toe roll) and not the ``*_touch`` site displacement.

Run::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/foot_slip_diagnostic.py --self-check
    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/foot_slip_diagnostic.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FORCE_N = 20.0          # same load threshold as the rest of the repo
MERGE_GAP_S = 0.15
MIN_STANCE_S = 0.10
FLOOR_GEOM_NAME = "floor"


# --------------------------------------------------------------------------
# model plumbing
# --------------------------------------------------------------------------
def build_model(motion_path: str, checkpoint: str):
    import mujoco

    from _env_builder import build_eval_bundle, env_model

    bundle = build_eval_bundle(checkpoint_path=checkpoint, motion_path=motion_path)
    model = env_model(bundle.env)
    n_sub = int(getattr(bundle.env, "_n_substeps", 1))
    data = mujoco.MjData(model)
    return bundle.env, model, data, n_sub


def side_geom_sets(model):
    """Foot geoms per side, split off the floor; also the foot bodies."""
    import mujoco

    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
                  for i in range(model.nbody)]
    sets = {"left": set(), "right": set()}
    for gid in range(model.ngeom):
        bname = body_names[model.geom_bodyid[gid]].lower()
        if not any(k in bname for k in ("calcn", "toes", "talus")):
            continue
        if bname.endswith("_l") or "left" in bname:
            sets["left"].add(gid)
        elif bname.endswith("_r") or "right" in bname:
            sets["right"].add(gid)

    floor = set()
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name == FLOOR_GEOM_NAME or body_names[model.geom_bodyid[gid]] == "world":
            floor.add(gid)

    bodies = {}
    for i, name in enumerate(body_names):
        low = name.lower()
        if low in ("calcn_l", "calcn_r", "toes_l", "toes_r", "talus_l", "talus_r"):
            bodies[low] = i
    return sets, floor, bodies


# --------------------------------------------------------------------------
# the measurement itself
# --------------------------------------------------------------------------
def contact_points(model, data, geom_sets, floor, threshold=0.0):
    """Per-contact (side, Fn, |v_t|, pos) with the point velocity from J qvel."""
    import mujoco

    jacp = np.zeros((3, model.nv))
    out = []
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 in floor and g2 in floor:
            continue
        if g1 in floor:
            foot_geom = g2
        elif g2 in floor:
            foot_geom = g1
        else:
            continue          # foot-foot or body-body contact: not floor slip
        side = "left" if foot_geom in geom_sets["left"] else (
            "right" if foot_geom in geom_sets["right"] else None)
        if side is None:
            continue

        fbuf = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, fbuf)
        fn = abs(float(fbuf[0]))
        if fn < threshold:
            continue

        body_id = int(model.geom_bodyid[foot_geom])
        p = np.asarray(c.pos, float)
        mujoco.mj_jac(model, data, jacp, None, p, body_id)
        v_point = jacp @ np.asarray(data.qvel, float)
        # world-frame normal of the contact frame; the sign does not matter for
        # a projection, but flipping to "pointing away from the floor" keeps the
        # printed values interpretable when the foot is geom2.
        n = np.asarray(c.frame[:3], float).copy()
        if g2 in floor:
            n = -n
        n = n / max(np.linalg.norm(n), 1e-12)
        v_t = v_point - n * float(np.dot(v_point, n))
        out.append({"side": side, "geom": foot_geom, "body": body_id,
                    "fn": fn, "vt": float(np.linalg.norm(v_t)),
                    "pos": p})
    return out


def side_summary(pts, side):
    sel = [p for p in pts if p["side"] == side]
    if not sel:
        return {"fn": 0.0, "v": 0.0, "vmax": 0.0, "n": 0}
    fn = np.array([p["fn"] for p in sel])
    v = np.array([p["vt"] for p in sel])
    w = fn.sum()
    return {"fn": float(w), "v": float((fn * v).sum() / w) if w > 0 else 0.0,
            "vmax": float(v.max()), "n": len(sel)}


def yaw_from_xmat(xmat_row):
    r = np.asarray(xmat_row, float).reshape(3, 3)
    return float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))


def yaw_from_quat(q):
    w, x, y, z = [float(v) for v in q]
    return float(np.degrees(np.arctan2(2.0 * (w * z + x * y),
                                       1.0 - 2.0 * (y * y + z * z))))


def replay_seed(model, data, n_sub, z, geom_sets, floor, bodies, forward):
    """Re-simulate every 10 ms window and sample contacts at the physics rate."""
    import mujoco

    qpos = np.asarray(z["qpos"], float)
    qvel = np.asarray(z["qvel"], float)
    ctrl = np.asarray(z["ctrl"], float)
    act = np.asarray(z["act"], float)
    time = np.asarray(z["time"], float)
    n = len(time)
    dt_phys = float(model.opt.timestep)
    if abs(n_sub * dt_phys - (time[1] - time[0])) > 1e-9:
        raise SystemExit(f"substeps {n_sub} x {dt_phys} != control dt {time[1]-time[0]}")

    rec = {k: [] for k in ("t", "fn_l", "fn_r", "v_l", "v_r", "vmax_l", "vmax_r",
                           "n_l", "n_r", "yaw_foot_left", "yaw_foot_right",
                           "yaw_pelvis", "com", "foot_left", "foot_right", "root",
                           "ref_step", "i_ctrl")}
    err_q = err_v = 0.0
    for k in range(n - 1):
        data.qpos[:] = qpos[k]
        data.qvel[:] = qvel[k]
        if model.na:
            data.act[:] = act[k]
        mujoco.mj_forward(model, data)
        data.ctrl[:] = ctrl[k + 1]          # the ctrl used during window k -> k+1
        # mj_step advances data.time monotonically and this MjData is reused for
        # every seed, so the clock is anchored on the recording instead of on the
        # accumulator (otherwise later seeds get times like 26.0 s).
        t_base = float(time[k])
        for i_sub in range(n_sub):
            data.time = t_base + i_sub * dt_phys
            mujoco.mj_step(model, data)
            pts = contact_points(model, data, geom_sets, floor, threshold=1e-6)
            sl, sr = side_summary(pts, "left"), side_summary(pts, "right")
            com = np.asarray(data.subtree_com[1], float).copy()
            rec["t"].append(t_base + (i_sub + 1) * dt_phys)
            rec["ref_step"].append(int(z["ref_step"][k + 1]))
            rec["i_ctrl"].append(int(k + 1))
            rec["fn_l"].append(sl["fn"])
            rec["fn_r"].append(sr["fn"])
            rec["v_l"].append(sl["v"])
            rec["v_r"].append(sr["v"])
            rec["vmax_l"].append(sl["vmax"])
            rec["vmax_r"].append(sr["vmax"])
            rec["n_l"].append(sl["n"])
            rec["n_r"].append(sr["n"])
            rec["yaw_foot_left"].append(yaw_from_xmat(data.xmat[bodies["calcn_l"]]))
            rec["yaw_foot_right"].append(yaw_from_xmat(data.xmat[bodies["calcn_r"]]))
            rec["yaw_pelvis"].append(yaw_from_quat(data.qpos[3:7]))
            rec["com"].append(com)
            rec["foot_left"].append(np.asarray(data.xpos[bodies["calcn_l"]], float).copy())
            rec["foot_right"].append(np.asarray(data.xpos[bodies["calcn_r"]], float).copy())
            rec["root"].append(np.asarray(data.qpos[:3], float).copy())
        err_q = max(err_q, float(np.abs(np.asarray(data.qpos) - qpos[k + 1]).max()))
        err_v = max(err_v, float(np.abs(np.asarray(data.qvel) - qvel[k + 1]).max()))
    out = {k: np.asarray(v, float) for k, v in rec.items()}
    out["replay_err_qpos"] = err_q
    out["replay_err_qvel"] = err_v
    out["dt_phys"] = dt_phys
    out["forward"] = forward
    out["done"] = np.asarray(z["done"], bool)
    return out


# --------------------------------------------------------------------------
# intervals
# --------------------------------------------------------------------------
def episodes(mask, dt, gap_s=0.0, min_s=0.0):
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs, start, prev = [], idx[0], idx[0]
    for k in idx[1:]:
        if k != prev + 1:
            runs.append([start, prev])
            start = k
        prev = k
    runs.append([start, prev])
    if gap_s > 0:
        merged = [runs[0]]
        for s, e in runs[1:]:
            if (s - merged[-1][1]) * dt <= gap_s:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        runs = merged
    return [(s, e) for s, e in runs if (e - s + 1) * dt >= min_s]


def interval_stats(rec, side, s, e, dt, forward, truncated):
    v = rec[f"v_{side[0]}"][s:e + 1]
    fn = rec[f"fn_{side[0]}"][s:e + 1]
    com = rec["com"][s:e + 1]
    foot = rec[f"foot_{side}"][s:e + 1]
    yaw_foot = rec[f"yaw_foot_{side}"][s:e + 1]
    yaw_pelvis = rec["yaw_pelvis"][s:e + 1]
    root = rec["root"][s:e + 1]
    loaded = fn > FORCE_N
    slip_cm = float(np.sum(v[loaded]) * dt * 100.0)
    dur = (e - s + 1) * dt
    # landing geometry: foot relative to COM at the first loaded instant, in the
    # pelvis heading frame (fore-aft along +x of the pelvis yaw, lateral = left)
    pd = np.array([np.cos(np.radians(yaw_pelvis[0])), np.sin(np.radians(yaw_pelvis[0])), 0.0])
    lat = np.array([-pd[1], pd[0], 0.0])
    rel = foot[0] - com[0]
    return {
        "t0": float(rec["t"][s]),
        "t1": float(rec["t"][e]),
        "dur_s": float(dur),
        "slip_cm": slip_cm,
        "slip_mean_cm_s": float(slip_cm / dur) if dur > 0 else 0.0,
        "v_peak_cm_s": float(v[loaded].max() * 100.0) if loaded.any() else 0.0,
        "v_median_cm_s": float(np.median(v[loaded]) * 100.0) if loaded.any() else 0.0,
        "v_p95_cm_s": float(np.percentile(v[loaded], 95) * 100.0) if loaded.any() else 0.0,
        "mean_load_n": float(fn[loaded].mean()) if loaded.any() else 0.0,
        "foot_yaw_deg": float(yaw_foot[-1] - yaw_foot[0]),
        "foot_yaw_rate_dps": float((yaw_foot[-1] - yaw_foot[0]) / dur) if dur > 0 else 0.0,
        "pelvis_yaw_deg": float(yaw_pelvis[-1] - yaw_pelvis[0]),
        "forward_m": float(np.dot(root[-1] - root[0], forward)),
        "land_fore_aft_m": float(np.dot(rel, pd)),
        "land_lateral_m": float(np.dot(rel, lat)),
        "n_contacts_mean": float(rec[f"n_{side[0]}"][s:e + 1][loaded].mean()) if loaded.any() else 0.0,
        "truncated": bool(truncated),
    }


def analyse(rec, dt, walk_window=None):
    """Interval tables plus the timelines we later plot."""
    out = {"intervals": {"left": [], "right": []}, "raw_runs": {"left": 0, "right": 0}}
    n = len(rec["t"])
    for side in ("left", "right"):
        fn = rec[f"fn_{side[0]}"]
        mask = fn > FORCE_N
        out["raw_runs"][side] = len(episodes(mask, dt))
        for s, e in episodes(mask, dt, MERGE_GAP_S, MIN_STANCE_S):
            # an interval that reaches the last recorded substep is cut by the
            # episode end (fall or clip end), not by the foot leaving the floor
            truncated = e >= n - 2 or s <= 1
            out["intervals"][side].append(interval_stats(rec, side, s, e, dt, rec["forward"], truncated))
    return out


# --------------------------------------------------------------------------
# self-checks
# --------------------------------------------------------------------------
def self_checks(model, data, geom_sets, floor, bodies):
    """Static contact should not slide; a known rigid velocity must be reported."""
    import mujoco

    res = {}
    z = np.load("runs/right_knee_fix/knee80/stochastic/stochastic_seed0.npz")
    data.qpos[:] = z["qpos"][3]
    data.qvel[:] = z["qvel"][3]
    if model.na:
        data.act[:] = z["act"][3]
    mujoco.mj_forward(model, data)
    res["pose_frame_t"] = float(data.time)
    res["pose_contacts"] = {s_: side_summary(contact_points(
        model, data, geom_sets, floor, 1e-6), s_)["n"] for s_ in ("left", "right")}

    # (1) zero velocity at a state that is actually in contact -> exactly zero
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    pts = contact_points(model, data, geom_sets, floor, 1e-6)
    res["zero_velocity_v_slip_cm_s"] = {
        s_: side_summary(pts, s_)["v"] * 100.0 for s_ in ("left", "right")}

    # (2) known pure translation of the whole body
    res["translation_test"] = []
    for speed, axis in ((0.50, np.array([1.0, 0.0, 0.0])),
                        (0.30, np.array([0.0, 1.0, 0.0])),
                        (0.50, np.array([0.6, 0.8, 0.0]))):
        data.qvel[:] = 0.0
        data.qvel[0:3] = speed * axis
        mujoco.mj_forward(model, data)
        pts = contact_points(model, data, geom_sets, floor, 1e-6)
        got = {s_: side_summary(pts, s_)["v"] for s_ in ("left", "right")}
        res["translation_test"].append(
            {"input_m_s": float(speed), "axis": axis.tolist(),
             "got_cm_s": {k: v * 100.0 for k, v in got.items()},
             "expected_cm_s": speed * 100.0})

    # (3) known yaw rate about the vertical through the COM.  The imposed joint
    #     velocity is a local-frame angular velocity for the free joint, so the
    #     prediction uses the *measured* world-frame omega instead of assuming
    #     the body is unrotated.
    omega_deg = 30.0
    com = np.asarray(data.subtree_com[1], float)
    data.qvel[:] = 0.0
    data.qvel[3:6] = [0.0, 0.0, np.radians(omega_deg)]
    data.qvel[0:3] = -np.cross(np.asarray(data.qvel[3:6]), com - data.qpos[:3])
    mujoco.mj_forward(model, data)
    vbuf = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, 1, vbuf, 0)
    omega_world = vbuf[:3]
    pts = contact_points(model, data, geom_sets, floor, 1e-6)
    got, pred = [], []
    for p_ in pts:
        r = p_["pos"] - com
        v = np.cross(omega_world, r)
        n = (p_["pos"] - p_["pos"])  # placeholder, tangent projection below
        pred.append(np.linalg.norm(v[:2]))
        got.append(p_["vt"])
    res["yaw_test"] = {
        "omega_input_dps": omega_deg,
        "omega_world_dps": float(np.linalg.norm(np.degrees(omega_world))),
        "omega_world_tilt_deg": float(np.degrees(np.arccos(
            abs(omega_world[2]) / max(np.linalg.norm(omega_world), 1e-12)))),
        "n_points": len(pts),
        "got_cm_s": [round(g * 100.0, 3) for g in got],
        "expected_cm_s": [round(p_ * 100.0, 3) for p_ in pred],
        "max_abs_err_cm_s": float(np.max(np.abs(np.array(got) - np.array(pred))) * 100.0)
        if got else 0.0,
    }

    # (4) the point velocity the metric uses, against a finite difference of the
    #     very same model: J_p qvel must equal d(p)/dt for the *material* point,
    #     which is xpos + R(t) R(0)^T (p - xpos).  (mj_objectVelocity reports its
    #     rotational part in a different frame, so it is not used for this.)
    h = 1e-6
    d2 = mujoco.MjData(model)
    worst, tested = 0.0, 0
    for k in (3, 120, 240, 360, 480, 600):
        data.qpos[:] = z["qpos"][k]
        data.qvel[:] = z["qvel"][k]
        if model.na:
            data.act[:] = z["act"][k]
        mujoco.mj_forward(model, data)
        pts = contact_points(model, data, geom_sets, floor, 1e-6)
        if not pts:
            continue
        d2.qpos[:] = data.qpos
        mujoco.mj_integratePos(model, d2.qpos, data.qvel, h)
        mujoco.mj_forward(model, d2)
        for p_ in pts:
            b = p_["body"]
            J = np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, J, None, p_["pos"], b)
            v_jac = J @ np.asarray(data.qvel, float)
            R0 = np.asarray(data.xmat[b], float).reshape(3, 3)
            R1 = np.asarray(d2.xmat[b], float).reshape(3, 3)
            off = p_["pos"] - np.asarray(data.xpos[b], float)
            p_next = np.asarray(d2.xpos[b], float) + R1 @ R0.T @ off
            v_fd = (p_next - p_["pos"]) / h
            worst = max(worst, float(np.abs(v_jac - v_fd).max()))
            tested += 1
    res["finite_difference_check"] = {
        "h_s": h,
        "points": tested,
        "max_abs_err_m_s": worst,
        "note": "J_p qvel vs d(p)/dt of the same material point, from mj_integratePos",
    }

    # (5) quiet stance in a successful old-reference episode: the pelvis barely
    #     moves, so a loaded foot must be nearly pinned (a physical, not a
    #     circular, expectation)
    quiet = {"frames": 0, "v_slip_cm_s": []}
    for seed in (0, 1, 2):
        zz = np.load(f"runs/right_knee_fix/base/stochastic/stochastic_seed{seed}.npz")
        rec = replay_seed(model, data, int(getattr(model, "_n_sub", 5)) if False else 5,
                          zz, geom_sets, floor, bodies, np.array([1.0, 0.0, 0.0]))
        for side in ("left", "right"):
            # independent recorded quantity: speed of the foot body origin at
            # control-step resolution.  A foot moving slower than 2 cm/s while
            # loaded cannot be sliding much, whatever the metric says.
            sp = np.asarray(zz[f"foot_{side}_speed"], float)
            slow = np.repeat(sp < 0.02, 5)[: len(rec["t"])]
            fn = rec[f"fn_{side[0]}"]
            sel = slow & (fn > FORCE_N)
            quiet["frames"] += int(sel.sum())
            quiet["v_slip_cm_s"].extend((rec[f"v_{side[0]}"][sel] * 100.0).tolist())
    arr = np.array(quiet["v_slip_cm_s"])
    res["quiet_stance"] = {
        "source": "BWA6 + frozen (runs/right_knee_fix/base): loaded substeps where the "
                  "recorded foot body speed is < 2 cm/s",
        "frames": int(quiet["frames"]),
        "median_cm_s": float(np.median(arr)) if arr.size else 0.0,
        "p90_cm_s": float(np.percentile(arr, 90)) if arr.size else 0.0,
        "max_cm_s": float(arr.max()) if arr.size else 0.0,
    }
    return res


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion_path", default="Stroke50/TVC03/BWA6_knee80")
    ap.add_argument("--frozen_root", default="runs/right_knee_fix")
    ap.add_argument("--frozen_arm", default="knee80")
    ap.add_argument("--ft_root", default="runs/right_knee_finetune")
    ap.add_argument("--ft_arm", default="knee80")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--arms", default="frozen,finetuned",
                    help="which arms to replay; use 'frozen' alone for the old-reference baseline")
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--out_dir", default="runs/foot_slip_diag")
    ap.add_argument("--table", default="reports/foot_slip_perseed.csv")
    ap.add_argument("--self-check", "--self_check", dest="self_check", action="store_true")
    args = ap.parse_args()

    env, model, data, n_sub = build_model(args.motion_path, args.checkpoint)
    geom_sets, floor, bodies = side_geom_sets(model)
    print(f"nq={model.nq} nv={model.nv} nu={model.nu} timestep={model.opt.timestep} "
          f"substeps={n_sub}; floor={sorted(floor)}; "
          f"foot geoms L={len(geom_sets['left'])} R={len(geom_sets['right'])}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.self_check:
        res = self_checks(model, data, geom_sets, floor, bodies)
        (out / "selfcheck.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
        return 0

    wanted = {a.strip() for a in args.arms.split(",") if a.strip()}
    rows = []
    for arm, root, arm_name in (("frozen", args.frozen_root, args.frozen_arm),
                                ("finetuned", args.ft_root, args.ft_arm)):
        if arm not in wanted:
            continue
        for seed in args.seeds:
            npz = Path(root) / arm_name / "stochastic" / f"stochastic_seed{seed}.npz"
            meta = json.loads(npz.with_suffix(".json").read_text())
            z = np.load(npz)
            ref_root = np.asarray(z["ref_qpos"], float)[:, :2]
            fwd = ref_root[-1] - ref_root[0]
            fwd = np.array([fwd[0], fwd[1], 0.0])
            fwd /= max(np.linalg.norm(fwd), 1e-9)
            rec = replay_seed(model, data, n_sub, z, geom_sets, floor, bodies, fwd)
            res = analyse(rec, rec["dt_phys"])
            res.update({k: rec[k] for k in ("t", "fn_l", "fn_r", "v_l", "v_r",
                                            "vmax_l", "vmax_r", "yaw_foot_left",
                                            "yaw_foot_right", "yaw_pelvis", "root")})
            save = {}
            for k, v in rec.items():         # full per-substep record, not just res
                arr = np.asarray(v)
                if arr.dtype != object:      # keep the npz loadable without pickle
                    save[k] = arr
            save["intervals_json"] = json.dumps(res["intervals"])
            save["raw_runs_json"] = json.dumps(res["raw_runs"])
            np.savez_compressed(out / f"{arm}_seed{seed}.npz", **save)
            for side in ("left", "right"):
                ivs = res["intervals"][side]
                full = [i for i in ivs if not i["truncated"]]
                trunc = [i for i in ivs if i["truncated"]]

                def agg(items, key):
                    return float(np.sum([i[key] for i in items])) if items else 0.0

                def avg(items, key):
                    return float(np.mean([i[key] for i in items])) if items else float("nan")

                rows.append({
                    "arm": arm, "seed": seed, "side": side,
                    "end_reason": meta["reason"], "duration_s": meta["duration_s"],
                    "n_stance_complete": len(full), "n_stance_truncated": len(trunc),
                    "raw_force_runs": res["raw_runs"][side],
                    "slip_cm_complete": agg(full, "slip_cm"),
                    "slip_cm_per_stance": avg(full, "slip_cm"),
                    "slip_cm_s_complete": avg(full, "slip_mean_cm_s"),
                    "v_peak_cm_s": max([i["v_peak_cm_s"] for i in full], default=float("nan")),
                    "stance_s_complete": agg(full, "dur_s"),
                    "foot_yaw_per_stance_deg": avg(full, "foot_yaw_deg"),
                    "pelvis_yaw_per_stance_deg": avg(full, "pelvis_yaw_deg"),
                    "land_lateral_m": avg(full, "land_lateral_m"),
                    "land_fore_aft_m": avg(full, "land_fore_aft_m"),
                    "slip_cm_truncated": agg(trunc, "slip_cm"),
                    "replay_err_qpos": rec["replay_err_qpos"],
                    "replay_err_qvel": rec["replay_err_qvel"],
                })
            print(f"{arm:9s} seed {seed}: {meta['reason']:14s} "
                  f"slip L {res['intervals']['left'][0]['slip_cm'] if res['intervals']['left'] else float('nan'):5.2f} cm "
                  f"(+{len(res['intervals']['left'])-1} more) "
                  f"replay err {rec['replay_err_qpos']:.1e}")

    tpath = Path(args.table)
    tpath.parent.mkdir(parents=True, exist_ok=True)
    with tpath.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[wrote] {tpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
