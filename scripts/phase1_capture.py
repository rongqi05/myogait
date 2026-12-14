#!/usr/bin/env python3
"""Phase 1 capture: the first support transition of the frozen policy, at 2 ms.

Runs the official ``checkpoint_12500`` on two references (``BWA6`` and
``BWA6_knee80``) for 3.0 s per seed and stores everything the Phase-1 questions
need:

* control rate (10 ms): qpos/qvel/ctrl/act, actuator forces, the full 2418-dim
  observation the policy actually received, per-foot vertical force, end flag;
* physics rate (2 ms, by replaying each 10 ms window with the ctrl recorded for
  it -- the same window-anchored replay verified to 1e-15 on qpos): per-foot
  ground-reaction components (Fx, Fy, Fz), contact count, the contact-point
  lateral extent, whole-body COM, and both calcaneus positions;
* reference geometry at 100 Hz: COM, foot positions, torso frame, and the
  relative positions of the 16 mimic sites (for the frontal-plane audit).

Nothing is trained and no reference file is modified; outputs go to
``runs/phase1/<arm>/seed<k>.npz``.

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python \\
        scripts/phase1_capture.py --arm BWA6 BWA6_knee80 --seeds 0 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SECONDS = 3.0
FLOOR_NAME = "floor"
FOOT_BODIES = ("calcn_l", "calcn_r", "toes_l", "toes_r")


def make_policy(agent_conf, noise_scale: float = 1.0):
    import jax
    import jax.numpy as jnp

    def _act(ts, obs, rng):
        obs_b = jnp.atleast_2d(obs)
        y, updates = agent_conf.network.apply(
            {"params": ts.params, "run_stats": ts.run_stats}, obs_b, mutable=["run_stats"]
        )
        pi, _ = y
        if noise_scale == 1.0:
            a = pi.sample(seed=rng)
        else:
            noise = jax.random.normal(rng, shape=pi.mean().shape, dtype=pi.mean().dtype)
            a = pi.mean() + noise_scale * pi.stddev() * noise
        if hasattr(a, "ndim") and a.ndim > 1 and a.shape[0] == 1:
            a = a[0]
        return a, ts.replace(run_stats=updates["run_stats"])

    return jax.jit(_act)


def rollout(bundle, seed: int, seconds: float, noise_scale: float = 1.0):
    """One episode at control rate; returns arrays plus the policy's own obs."""
    import jax
    import mujoco

    from _env_builder import env_data, env_model

    env = bundle.env
    model, data = env_model(env), env_data(env)
    policy = make_policy(bundle.agent_conf, noise_scale)
    ts = bundle.agent_state.train_state
    rng = jax.random.key(seed)
    obs = env.reset()

    n = int(round(seconds / float(env.dt))) + 1
    rec = {k: [] for k in ("t", "qpos", "qvel", "ctrl", "act", "actuator_force",
                           "obs", "fn_l", "fn_r", "done")}
    for _ in range(n):
        rng, _rng = jax.random.split(rng)
        action, ts = policy(ts, obs, _rng)
        obs, _rew, _absorbing, done, _info = env.step(np.atleast_2d(action))
        rec["t"].append(float(data.time))
        rec["qpos"].append(np.array(data.qpos, copy=True))
        rec["qvel"].append(np.array(data.qvel, copy=True))
        rec["ctrl"].append(np.array(data.ctrl, copy=True))
        rec["act"].append(np.array(data.act, copy=True))
        rec["actuator_force"].append(np.array(data.actuator_force, copy=True))
        rec["obs"].append(np.asarray(obs, float).ravel())
        rec["done"].append(bool(np.asarray(done).item()))
        # per-foot vertical force at the control step (crude, for phase masks)
        fl = fr = 0.0
        for i in range(data.ncon):
            c = data.contact[i]
            b1 = int(model.geom_bodyid[int(c.geom1)])
            b2 = int(model.geom_bodyid[int(c.geom2)])
            names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b1),
                     mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b2)}
            if not ({"world"} & names):
                continue
            fbuf = np.zeros(6)
            mujoco.mj_contactForce(model, data, i, fbuf)
            foot = "l" if any(nm and nm.endswith("_l") for nm in names) else (
                "r" if any(nm and nm.endswith("_r") for nm in names) else None)
            if foot == "l":
                fl += abs(float(fbuf[0]))
            elif foot == "r":
                fr += abs(float(fbuf[0]))
        rec["fn_l"].append(fl)
        rec["fn_r"].append(fr)
        if bool(np.asarray(done).item()):
            break
    out = {k: np.asarray(v) for k, v in rec.items()}
    out["dt"] = float(env.dt)
    return out


def geom_sets(model):
    import mujoco

    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or ""
                  for i in range(model.nbody)]
    sets = {"l": set(), "r": set()}
    for gid in range(model.ngeom):
        b = body_names[model.geom_bodyid[gid]].lower()
        if not any(k in b for k in ("calcn", "toes", "talus")):
            continue
        if b.endswith("_l"):
            sets["l"].add(gid)
        elif b.endswith("_r"):
            sets["r"].add(gid)
    floor = {gid for gid in range(model.ngeom)
             if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) == FLOOR_NAME}
    return sets, floor


def substep_replay(bundle, roll: dict):
    """Replay every 10 ms window at the physics rate and aggregate contacts."""
    import mujoco

    from _env_builder import env_model

    model = env_model(bundle.env)
    n_sub = int(getattr(bundle.env, "_n_substeps", 1))
    d = mujoco.MjData(model)
    sets, floor = geom_sets(model)
    bid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in FOOT_BODIES}
    qpos, qvel, ctrl, act = roll["qpos"], roll["qvel"], roll["ctrl"], roll["act"]
    t = roll["t"]
    dt = float(model.opt.timestep)
    rec = {k: [] for k in ("t", "fx_l", "fy_l", "fz_l", "fx_r", "fy_r", "fz_r",
                           "n_l", "n_r", "ymin_l", "ymax_l", "ymin_r", "ymax_r",
                           "com", "calcn_l", "calcn_r")}
    for k in range(len(t) - 1):
        d.qpos[:] = qpos[k]
        d.qvel[:] = qvel[k]
        if model.na:
            d.act[:] = act[k]
        mujoco.mj_forward(model, d)
        d.ctrl[:] = ctrl[k + 1]
        base = float(t[k])
        for i in range(n_sub):
            d.time = base + i * dt
            mujoco.mj_step(model, d)
            agg = {"l": np.zeros(3), "r": np.zeros(3), "nl": 0, "nr": 0}
            ys = {"l": [], "r": []}
            for c_i in range(d.ncon):
                c = d.contact[c_i]
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 not in floor and g2 not in floor:
                    continue
                foot_geom = g2 if g1 in floor else g1
                side = "l" if foot_geom in sets["l"] else ("r" if foot_geom in sets["r"] else None)
                if side is None:
                    continue
                fbuf = np.zeros(6)
                mujoco.mj_contactForce(model, d, c_i, fbuf)
                # mj_contactForce returns [normal, friction1, friction2] in the
                # contact frame, whose rows are (n, t1, t2); world = R^T f.
                R = np.asarray(c.frame, float).reshape(3, 3)
                f_world = R.T @ np.asarray(fbuf[:3], float)
                # the floor must push the foot up: orient every contact force so
                # its vertical component is positive (this also keeps the
                # lateral sign consistent with the normal it belongs to)
                if f_world[2] < 0:
                    f_world = -f_world
                agg[side] += f_world
                agg["n" + side] += 1
                ys[side].append(float(c.pos[1]))
            rec["t"].append(base + (i + 1) * dt)
            rec["fx_l"].append(agg["l"][0]); rec["fy_l"].append(agg["l"][1]); rec["fz_l"].append(agg["l"][2])
            rec["fx_r"].append(agg["r"][0]); rec["fy_r"].append(agg["r"][1]); rec["fz_r"].append(agg["r"][2])
            rec["n_l"].append(agg["nl"]); rec["n_r"].append(agg["nr"])
            rec["ymin_l"].append(min(ys["l"]) if ys["l"] else np.nan)
            rec["ymax_l"].append(max(ys["l"]) if ys["l"] else np.nan)
            rec["ymin_r"].append(min(ys["r"]) if ys["r"] else np.nan)
            rec["ymax_r"].append(max(ys["r"]) if ys["r"] else np.nan)
            rec["com"].append(np.asarray(d.subtree_com[1], float).copy())
            rec["calcn_l"].append(np.asarray(d.xpos[bid["calcn_l"]], float).copy())
            rec["calcn_r"].append(np.asarray(d.xpos[bid["calcn_r"]], float).copy())
    return {k: np.asarray(v) for k, v in rec.items()}


def ref_geometry(bundle):
    """Reference qpos plus FK geometry (COM, feet, torso frame, 16 site rpos)."""
    import mujoco

    from _env_builder import env_model

    env = bundle.env
    model = env_model(env)
    d = mujoco.MjData(model)
    split = np.asarray(env.th.traj.data.split_points)
    qpos = np.asarray(env.th.traj.data.qpos[int(split[0]):int(split[1])], float)
    site_names = list(env._goal._info_props["sites_for_mimic"])
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, env._goal.main_body_name)
    sid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, n) for n in site_names]
    bl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_l")
    br = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "calcn_r")
    com, fl, fr, rpos, torso_pos, torso_xmat = [], [], [], [], [], []
    for q in qpos:
        d.qpos[:] = q
        d.qvel[:] = 0.0
        mujoco.mj_forward(model, d)
        com.append(np.asarray(d.subtree_com[1], float).copy())
        fl.append(np.asarray(d.xpos[bl], float).copy())
        fr.append(np.asarray(d.xpos[br], float).copy())
        tp = np.asarray(d.xpos[torso], float)
        R = np.asarray(d.xmat[torso], float).reshape(3, 3)
        torso_pos.append(tp.copy())
        torso_xmat.append(R.copy())
        rel = []
        for s in sid[1:]:                    # pelvis_mimic is the torso frame itself
            rel.append(R.T @ (np.asarray(d.site_xpos[s], float) - tp))
        rpos.append(np.asarray(rel, float).ravel())
    return {"qpos": qpos, "com": np.asarray(com), "foot_l": np.asarray(fl),
            "foot_r": np.asarray(fr), "site_rpos": np.asarray(rpos),
            "site_names": np.asarray(site_names[1:]), "t": np.arange(len(qpos)) * 0.01,
            "torso_pos": np.asarray(torso_pos)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", nargs="+", default=["BWA6", "BWA6_knee80"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--checkpoint", default="artifacts/checkpoints/checkpoint_12500")
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--out_root", default="runs/phase1")
    ap.add_argument("--noise_scale", type=float, default=1.0)
    args = ap.parse_args()

    from _env_builder import build_eval_bundle

    out = Path(args.out_root)
    out.mkdir(parents=True, exist_ok=True)
    for arm in args.arm:
        motion = f"Stroke50/TVC03/{arm}"
        bundle = build_eval_bundle(checkpoint_path=args.checkpoint, motion_path=motion,
                                  horizon=4000)
        geo = ref_geometry(bundle)
        (out / arm).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / arm / "reference.npz", **geo)
        print(f"{arm}: reference geometry saved ({len(geo['t'])} frames)")
        for seed in args.seeds:
            roll = rollout(bundle, seed, args.seconds, args.noise_scale)
            sub = substep_replay(bundle, roll)
            end = "fall" if roll["done"][-1] else "window_end"
            np.savez_compressed(out / arm / f"seed{seed}.npz", **{f"c_{k}": v for k, v in roll.items()},
                                **{f"s_{k}": v for k, v in sub.items()})
            print(f"{arm} seed {seed}: {len(roll['t'])} control steps, end={end} "
                  f"t_end={roll['t'][-1]:.2f}s, obs={roll['obs'].shape[1]}")
            del roll, sub
        del bundle
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
