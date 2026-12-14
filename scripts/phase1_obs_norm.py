"""Q4: does the frozen checkpoint's observation normaliser flatten the right-knee / slow-DOF signal?

Observation layout was resolved empirically (finite differences on the live env, not by guessing):

    base (1949 dims, identical for both arms)
      [0,5)        q_free          (FreeJointPosNoXY: root z + quat xyzw, no world x,y)
      [5,87)       q_all_pos (82)
      [87,93)      dq_free (6: world linear xyz + angular xyz -- world, not body frame)
      [93,175)     dq_all_vel (82)
      [175,1945)   5 x 354 muscle observations
      [1945,1949)  4 touch sensors
    GoalTrajMimic (469 dims)
      [1949,1997)  site rpos    (16 sites x 3, WORLD-frame offset p_site - p_pelvis_mimic;
                                  verified to 0.000000 against mj_forward, so the three
                                  components are world x/y/z, NOT body forward/lateral/up)
      [1997,2093)  site rangles (16 x 3 rotvec)
      [2093,2141)  site rvel    (16 x 3)
      [2141,2417)  trajectory goal (current ref rpos 48 + 4 lookahead x (3 + 6 + 48))
      [2417]       motion phase

Evidence: perturbing knee_angle_r by +0.1 rad changes only rpos dims 1991-1996 (sites 15,16 =
right_ankle/right_toes; the knee site sits on the hinge axis and does not move) plus rangles/rvel of
the distal sites; perturbing dq_free x/y changes dims 87/88; nothing past 2141 reacts to sim state,
confirming the goal block is open-loop reference data.

Frame caveat that matters for interpretation: the clip starts with the body yawed 1.331 rad (76 deg),
so a *world* y component is predominantly along-track and a world x component is predominantly
lateral.  Never label dims 87-89 or 1988-1990 as "lateral" without rotating into the body frame.

Usage: PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/phase1_obs_norm.py
"""
import json
import os

import numpy as np

from _env_builder import build_eval_bundle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CKPT = os.path.join(ROOT, "artifacts/checkpoints/checkpoint_12500")
MOTIONS = {"BWA6": "Stroke50/TVC03/BWA6", "BWA6_knee80": "Stroke50/TVC03/BWA6_knee80"}
SITE_NAMES = ['upper_body_mimic', 'head_mimic', 'left_shoulder_mimic', 'left_elbow_mimic',
              'left_hand_mimic', 'right_shoulder_mimic', 'right_elbow_mimic', 'right_hand_mimic',
              'left_hip_mimic', 'left_knee_mimic', 'left_ankle_mimic', 'left_toes_mimic',
              'right_hip_mimic', 'right_knee_mimic', 'right_ankle_mimic', 'right_toes_mimic']
RPOS0, RANG0, RVEL0 = 1949, 1997, 2093
KNEE_R_QALL = 5 + 59  # q_all_pos offset of knee_angle_r, verified by +0.1 rad perturbation


def block_dims(site):
    i = SITE_NAMES.index(site)
    return {"rpos": [RPOS0 + 3 * i + j for j in range(3)],
            "rangles": [RANG0 + 6 * i + j for j in range(6)],
            "rvel": [RVEL0 + 3 * i + j for j in range(3)]}


def report(arm, motion, window=(0.5, 2.0)):
    b = build_eval_bundle(checkpoint_path=CKPT, motion_path=motion)
    rs = b.agent_state.train_state.run_stats["RunningMeanStd_0"]
    mean = np.asarray(rs["mean"], float)
    std = np.sqrt(np.maximum(np.asarray(rs["var"], float), 1e-12))
    chunks = []
    for seed in range(8):
        z = np.load(os.path.join(ROOT, f"runs/phase1/{arm}/seed{seed}.npz"))
        obs, t = np.asarray(z["c_obs"], float), np.asarray(z["c_t"], float)
        chunks.append(obs[(t >= window[0]) & (t <= window[1])])
    obs = np.concatenate(chunks, axis=0)
    groups = {"dq_free(root vel)": list(range(87, 93)),
              "q_all(knee_angle_r)": [KNEE_R_QALL],
              "R knee rpos": block_dims("right_knee_mimic")["rpos"],
              "R knee rangles": block_dims("right_knee_mimic")["rangles"],
              "R knee rvel": block_dims("right_knee_mimic")["rvel"],
              "L knee rpos": block_dims("left_knee_mimic")["rpos"],
              "L knee rangles": block_dims("left_knee_mimic")["rangles"]}
    print(f"\n=== {arm} | {motion} | window {window[0]}-{window[1]} s | 8 seeds ===")
    print(f"{'group':22s} {'dim':>5s} {'raw p1':>9s} {'raw p99':>9s} {'raw rng':>8s} "
          f"{'z p1':>8s} {'z p99':>8s} {'z rng':>7s}")
    out = {}
    for name, dims in groups.items():
        for d in dims:
            raw = obs[:, d]
            rp1, rp99 = (float(v) for v in np.percentile(raw, [1, 99]))
            zz = (raw - mean[d]) / std[d]
            zp1, zp99 = (float(v) for v in np.percentile(zz, [1, 99]))
            out[f"{name}[{d}]"] = dict(dim=d, raw_p1=rp1, raw_p99=rp99, raw_range=rp99 - rp1,
                                       z_p1=zp1, z_p99=zp99, z_range=zp99 - zp1,
                                       mean=float(mean[d]), std=float(std[d]))
            print(f"{name:22s} {d:5d} {rp1:9.4f} {rp99:9.4f} {rp99-rp1:8.4f} "
                  f"{zp1:8.2f} {zp99:8.2f} {zp99-zp1:7.2f}")
    return out


if __name__ == "__main__":
    res = {arm: report(arm, motion) for arm, motion in MOTIONS.items()}
    path = os.path.join(ROOT, "runs/phase1/obs_norm.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("\nwrote", path)
