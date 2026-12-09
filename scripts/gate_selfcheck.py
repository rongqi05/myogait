#!/usr/bin/env python3
"""Pre-training checks for the optional single-joint tracking gate on MimicReward.

The gate, added to ``MimicReward`` in ``external/MuscleMimic``, multiplies the
non-negative imitation reward by

    factor = 1 - lambda * (1 - exp(-0.5 * ((q_sim - q_ref) / sigma)^2))

for one named hinge joint. With ``lambda == 0`` the code path is bit-identical to
the ungated reward (verified against a pre-patch rollout, see the report).

Four checks are run here, all on the frozen TVC03/BWA6 reference and the official
``checkpoint_12500``::

    analytic   factor table for controlled errors 0/+-10/+-30 deg
    identity   lambda=0 leaves the gate open and the reward accounting exact
    gate-on    lambda=0.15 actually closes the gate and the accounting still holds
    replay     apply the gate offline to an existing recorded replay, mark the
               biggest deductions and plot them against the right foot force

Run::

    PYTHONPATH=external/MuscleMimic:scripts .venv/bin/python scripts/gate_selfcheck.py \
        --out_dir runs/gate_selfcheck
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from _env_builder import build_eval_bundle, env_data, env_model

CHECKPOINT = "artifacts/checkpoints/checkpoint_12500"
MOTION = "Stroke50/TVC03/BWA6"
GATE_JOINT = "knee_angle_r"
SIGMA_DEG = 10.0
LAMBDA_B = 0.15

IMITATION_TERMS = (
    ("reward_qpos", "qpos_w_sum"),
    ("reward_qvel", "qvel_w_sum"),
    ("reward_root_pos", "root_pos_w_sum"),
    ("reward_root_vel", "root_vel_w_sum"),
    ("reward_rpos", "rpos_w_sum"),
    ("reward_rquat", "rquat_w_sum"),
    ("reward_rvel_rot", "rvel_w_sum"),
    ("reward_rvel_lin", "rvel_w_sum"),
)


def gate_factor(err_rad, lam: float, sigma_rad: float):
    return 1.0 - lam * (1.0 - np.exp(-0.5 * (np.asarray(err_rad) / sigma_rad) ** 2))


def analytic_check() -> dict:
    sigma_rad = np.deg2rad(SIGMA_DEG)
    rows = []
    for deg in (0.0, 1.0, 5.0, 10.0, 20.0, 30.0, 60.0):
        f = float(gate_factor(np.deg2rad(deg), LAMBDA_B, sigma_rad))
        rows.append({
            "error_deg": deg,
            "factor_left_sign": float(gate_factor(-np.deg2rad(deg), LAMBDA_B, sigma_rad)),
            "factor_right_sign": f,
        })
    table = {f"{r['error_deg']:.0f}": r for r in rows}
    checks = {
        "zero_is_open": abs(table["0"]["factor_right_sign"] - 1.0) < 1e-12,
        "ten_matches_0_941": abs(table["10"]["factor_right_sign"] - 0.941) < 2e-3,
        "thirty_matches_0_852": abs(table["30"]["factor_right_sign"] - 0.852) < 2e-3,
        "sign_symmetric": all(
            abs(r["factor_left_sign"] - r["factor_right_sign"]) < 1e-12 for r in rows
        ),
        "monotone_in_abs_error": all(
            rows[i + 1]["factor_right_sign"] < rows[i]["factor_right_sign"] for i in range(len(rows) - 1)
        ),
        "lambda_zero_is_identity": float(gate_factor(np.deg2rad(45.0), 0.0, sigma_rad)) == 1.0,
    }
    return {"rows": rows, "checks": checks, "all_pass": all(checks.values())}


def _rollout(checkpoint: str, motion: str, gate_lambda: float, n_steps: int, seed: int) -> dict:
    bundle = build_eval_bundle(
        checkpoint_path=checkpoint,
        motion_path=motion,
        reward_params_override={
            "joint_track_gate_joint": GATE_JOINT,
            "joint_track_gate_lambda": gate_lambda,
            "joint_track_gate_sigma_deg": SIGMA_DEG,
        },
    )
    env = bundle.env
    model, data = env_model(env), env_data(env)
    reward = env._reward_function
    if not hasattr(reward, "_joint_gate_qpos_in_ind"):
        raise SystemExit(
            "MimicReward has no joint_track_gate_* support: the patch was withdrawn from\n"
            "external/MuscleMimic. Re-apply it first:\n"
            "    bash patches/apply_mimic_gate.sh"
        )
    knee_addr = int(reward._qpos_ind[reward._joint_gate_qpos_in_ind])

    def act(ts, obs, rng):
        obs_b = jnp.atleast_2d(obs)
        y, updates = bundle.agent_conf.network.apply(
            {"params": ts.params, "run_stats": ts.run_stats}, obs_b, mutable=["run_stats"]
        )
        pi, _ = y
        a = pi.mode()
        return (a[0] if a.ndim > 1 else a), ts.replace(run_stats=updates["run_stats"])

    act = jax.jit(act)
    state = bundle.agent_state.train_state
    rng = jax.random.key(seed)
    obs = env.reset()

    rec = {k: [] for k in ("reward_total", "reward_mimic_original", "joint_gate_error_deg",
                           "joint_gate_factor", "penalty_total", "q_sim_deg", "q_ref_deg",
                           "reward_qpos", "reward_qvel", "reward_root_pos", "reward_root_vel",
                           "reward_rpos", "reward_rquat", "reward_rvel_rot", "reward_rvel_lin")}
    for _ in range(n_steps):
        rng, sub = jax.random.split(rng)
        a, state = act(state, obs, sub)
        obs, rwd, absorbing, done, info = env.step(jnp.atleast_2d(a))
        ref = env.th.get_current_traj_data(env._additional_carry, np)
        rec["reward_total"].append(float(rwd))
        for k in rec:
            if k in ("reward_total", "q_sim_deg", "q_ref_deg"):
                continue
            rec[k].append(float(info[k]))
        rec["q_sim_deg"].append(float(np.rad2deg(data.qpos[knee_addr])))
        rec["q_ref_deg"].append(float(np.rad2deg(ref.qpos[knee_addr])))
        if bool(done):
            break

    rec_out = {k: np.asarray(v) for k, v in rec.items()}
    carry = env._additional_carry
    return rec_out | {
        "weights": {
            "qpos_w_sum": float(reward._qpos_w_sum),
            # The reward reads these two from the carry, not from the reward object
            # (reward curriculum), so the evaluation env's own defaults apply here.
            "qvel_w_sum": float(np.ravel(carry.qvel_w_sum)[0]),
            "root_pos_w_sum": float(reward._root_pos_w_sum),
            "root_vel_w_sum": float(np.ravel(carry.root_vel_w_sum)[0]),
            "rpos_w_sum": float(reward._rpos_w_sum),
            "rquat_w_sum": float(reward._rquat_w_sum),
            "rvel_w_sum": float(reward._rvel_w_sum),
        }
    }


def _reconstructed_mimic(rec: dict) -> np.ndarray:
    """Rebuild the ungated imitation sum from the logged sub-terms."""
    w = rec["weights"]
    total = np.zeros_like(rec["reward_total"])
    for term, wname in IMITATION_TERMS:
        total = total + w[wname] * rec[term]
    return total


def identity_check(rec: dict) -> dict:
    """lambda=0: the gate must be open and the accounting must close exactly."""
    recon = _reconstructed_mimic(rec)
    mimic = rec["reward_mimic_original"]
    factor = rec["joint_gate_factor"]
    total = np.maximum(mimic * factor + rec["penalty_total"], 0.0)
    checks = {
        "factor_is_one": float(np.max(np.abs(factor - 1.0))) == 0.0,
        "error_is_zero": float(np.max(np.abs(rec["joint_gate_error_deg"]))) == 0.0,
        "mimic_equals_weighted_terms": float(np.max(np.abs(recon - mimic))) < 1e-5,
        "total_equals_clip_mimic_plus_penalty": float(np.max(np.abs(total - rec["reward_total"]))) < 1e-6,
    }
    return {
        "n_steps": int(len(total)),
        "weights": rec["weights"],
        "max_abs_recon_minus_mimic": float(np.max(np.abs(recon - mimic))),
        "max_abs_total_residual": float(np.max(np.abs(total - rec["reward_total"]))),
        "checks": checks,
        "all_pass": all(checks.values()),
    }


def gated_check(rec: dict) -> dict:
    """lambda=0.15: the factor must follow the logged error and the accounting hold."""
    sigma_rad = np.deg2rad(SIGMA_DEG)
    expect = gate_factor(np.deg2rad(rec["joint_gate_error_deg"]), LAMBDA_B, sigma_rad)
    total = np.maximum(rec["reward_mimic_original"] * rec["joint_gate_factor"] + rec["penalty_total"], 0.0)
    checks = {
        "factor_matches_formula": float(np.max(np.abs(expect - rec["joint_gate_factor"]))) < 1e-9,
        "gate_closes_somewhere": float(np.min(rec["joint_gate_factor"])) < 0.999,
        "factor_bounded": float(np.min(rec["joint_gate_factor"])) >= 1.0 - LAMBDA_B - 1e-9,
        "total_equals_clip_gated_plus_penalty": float(np.max(np.abs(total - rec["reward_total"]))) < 1e-6,
    }
    return {
        "n_steps": int(len(total)),
        "max_abs_factor_residual": float(np.max(np.abs(expect - rec["joint_gate_factor"]))),
        "factor_min": float(np.min(rec["joint_gate_factor"])),
        "factor_median": float(np.median(rec["joint_gate_factor"])),
        "frac_factor_below_0p99": float(np.mean(rec["joint_gate_factor"] < 0.99)),
        "checks": checks,
        "all_pass": all(checks.values()),
    }


def replay_check(npz_path: Path, out_dir: Path) -> dict:
    """Apply the gate offline to an existing replay and plot it against foot force."""
    d = np.load(npz_path)
    qpos, ref_qpos = d["qpos"], d["ref_qpos"]
    bundle = build_eval_bundle(checkpoint_path=CHECKPOINT, motion_path=MOTION)
    env = bundle.env
    model = env_model(env)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, GATE_JOINT)
    knee = int(model.jnt_qposadr[jid])

    err_deg = np.rad2deg(qpos[:, knee] - ref_qpos[:, knee])
    factor = gate_factor(np.deg2rad(err_deg), LAMBDA_B, np.deg2rad(SIGMA_DEG))
    force = d["contact_right_force"]
    t = d["time"] - d["time"][0]

    worst = np.argsort(-(1.0 - factor))[:5]
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_replay(t, np.rad2deg(ref_qpos[:, knee]), np.rad2deg(qpos[:, knee]), err_deg, force, factor,
                 worst, out_dir / "gate_offline_replay.png")
    return {
        "source": str(npz_path),
        "n_steps": int(len(t)),
        "duration_s": float(t[-1]),
        "mean_abs_error_deg": float(np.mean(np.abs(err_deg))),
        "max_abs_error_deg": float(np.max(np.abs(err_deg))),
        "mean_factor": float(np.mean(factor)),
        "frac_factor_below_0p99": float(np.mean(factor < 0.99)),
        "mean_mimic_loss_frac": float(np.mean(1.0 - factor)),
        "worst_frames": [
            {"step": int(i), "t_s": float(t[i]), "error_deg": float(err_deg[i]),
             "factor": float(factor[i]), "right_foot_force_n": float(force[i])}
            for i in worst
        ],
        "figure": str(out_dir / "gate_offline_replay.png"),
    }


def _plot_replay(t, ref_deg, sim_deg, err_deg, force, factor, worst, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    ax[0].plot(t, ref_deg, label="GMR reference knee_angle_r", lw=1.6)
    ax[0].plot(t, sim_deg, label="replay knee_angle_r", lw=1.2, alpha=0.85)
    ax[0].set_ylabel("knee angle (deg)")
    ax[0].legend(loc="upper right", fontsize=9)
    ax[0].set_title("Offline application of the right-knee gate to a recorded replay (lambda=0.15)")

    ax[1].plot(t, force, color="tab:red", lw=1.2)
    ax[1].set_ylabel("right foot\nvert. force (N)")

    ax[2].plot(t, err_deg, color="tab:purple", lw=1.2)
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_ylabel("error sim-ref (deg)")

    ax[3].plot(t, factor, color="tab:green", lw=1.4)
    ax[3].set_ylim(1.0 - LAMBDA_B - 0.01, 1.005)
    ax[3].set_ylabel("gate factor")
    ax[3].set_xlabel("time since episode start (s)")

    for i in worst:
        for a in ax:
            a.axvline(t[i], color="orange", lw=0.8, alpha=0.7)
    ax[3].legend(["factor", "largest 5 deductions"], loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--motion_path", default=MOTION)
    ap.add_argument("--out_dir", default="runs/gate_selfcheck")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay", default="runs/patient_import/Stroke50/TVC03/BWA6/stochastic/stochastic_seed1.npz")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {"checkpoint": args.checkpoint, "motion": args.motion_path,
                    "gate_joint": GATE_JOINT, "sigma_deg": SIGMA_DEG,
                    "lambda_a": 0.0, "lambda_b": LAMBDA_B}

    print("[1/4] analytic factor table", flush=True)
    report["analytic"] = analytic_check()
    print(json.dumps(report["analytic"]["checks"], indent=2))

    print("[2/4] identity check at lambda=0", flush=True)
    rec_a = _rollout(args.checkpoint, args.motion_path, 0.0, args.steps, args.seed)
    report["identity"] = identity_check(rec_a)
    print(json.dumps({k: v for k, v in report["identity"].items() if k != "checks"}, indent=2))

    print("[3/4] gated check at lambda=0.15", flush=True)
    rec_b = _rollout(args.checkpoint, args.motion_path, LAMBDA_B, args.steps, args.seed)
    report["gate_on"] = gated_check(rec_b)
    print(json.dumps({k: v for k, v in report["gate_on"].items() if k != "checks"}, indent=2))

    print("[4/4] offline replay", flush=True)
    report["replay"] = replay_check(Path(args.replay), out_dir)
    print(json.dumps(report["replay"], indent=2))

    report["all_pass"] = all(
        report[k]["all_pass"] for k in ("analytic", "identity", "gate_on")
    )
    (out_dir / "gate_selfcheck.json").write_text(json.dumps(report, indent=2))
    print(f"\nall_pass = {report['all_pass']}  ->  {out_dir / 'gate_selfcheck.json'}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
