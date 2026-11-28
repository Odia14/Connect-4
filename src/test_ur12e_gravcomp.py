"""Multi-pose controller validation: PD vs PD+gravity vs computed torque.

    python src/test_ur12e_gravcomp.py --model models/ur12e_pd_fixed.xml --mode all

Pass criterion per move (last 1.0 s of a 2.0 s hold):
    max |error| < 1e-3 rad  and  max |velocity| < 1e-3 rad/s  on all joints.
Writes results/gravcomp_<mode>.png (target vs actual, error, torque).
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

from robot_common import (HOME, TORQUE_LIMITS, ARMATURE, Arm,
                          configure_dynamics, min_jerk)

# Tool-down poses: q2 + q3 + q4 = -pi/2 keeps the tool axis vertical.
Q_FAR = np.array([0.0, -0.35, 0.60, -1.8208, -1.5708, 0.0])
Q_MID = np.array([0.4, -1.00, 1.20, -1.7708, -1.5708, 0.0])
Q_SIDE = np.array([1.2, -1.20, 1.40, -1.7708, -1.5708, 0.5])
SEQUENCE = [("far", Q_FAR), ("home", HOME), ("side", Q_SIDE),
            ("mid", Q_MID), ("home", HOME)]

# Starting gains - tune against the plots.
GAINS = {
    # tau = Kp e + Kd de                     (N*m/rad, N*m*s/rad)
    "pd":  (np.array([2000., 2500., 1500., 300., 150., 80.]),
            np.array([250., 250., 120., 15., 8., 4.])),
    # same gains + gravity/Coriolis feedforward
    "pdg": (np.array([2000., 2500., 1500., 300., 150., 80.]),
            np.array([250., 250., 120., 15., 8., 4.])),
    # tau = M (ddq_d + Kp e + Kd de) + bias    (1/s^2, 1/s) -> wn=20, zeta=1
    "ctc": (np.full(6, 400.0), np.full(6, 40.0)),
}


COMP_PASSIVE = True  # cancel joint damping/spring forces (qfrc_passive)


def check_passive(model, arm):
    """Confirm qfrc_passive is populated after mj_step1 (needed for the
    damping feedforward). Raises if the model has damping but it is not."""
    if not np.any(model.dof_damping[arm.vidx] > 0):
        return
    d2 = mujoco.MjData(model)
    d2.qvel[arm.vidx] = 0.1
    mujoco.mj_step1(model, d2)
    if not np.any(np.abs(d2.qfrc_passive[arm.vidx]) > 0):
        raise RuntimeError("model has joint damping but qfrc_passive is "
                           "empty after mj_step1; use mj_forward instead")
    print("[passive check OK] qfrc_passive is available after mj_step1")


def mass_matrix(model, data):
    """Dense nv x nv joint-space mass matrix, tolerant of MuJoCo versions.

    Older builds expose the sparse matrix as data.qM; yours reports only
    data.M. Accept either, and use mj_fullM only if the field is not
    already dense. Sanity-checked once so a wrong guess fails loudly.
    """
    src = np.asarray(data.qM if hasattr(data, "qM") else data.M)
    if src.ndim == 2 and src.shape == (model.nv, model.nv):
        M = src.copy()
    else:
        M = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, M)
    if not getattr(mass_matrix, "_checked", False):
        if not (np.allclose(M, M.T, atol=1e-9) and np.all(np.diag(M) > 0)):
            raise RuntimeError("mass matrix is not symmetric/positive "
                               "diagonal; data.M is not what I assumed")
        print(f"[mass matrix OK] diag = {np.round(np.diag(M), 4)}")
        mass_matrix._checked = True
    return M


def torque_command(model, data, arm, mode, q_d, dq_d, ddq_d):
    """Call after mj_step1 so qfrc_bias and qM match the current state."""
    Kp, Kd = GAINS[mode]
    e = q_d - data.qpos[arm.qidx]
    de = dq_d - data.qvel[arm.vidx]
    bias = data.qfrc_bias[arm.vidx]
    passive = data.qfrc_passive[arm.vidx] if COMP_PASSIVE else 0.0
    if mode == "pd":
        return Kp * e + Kd * de
    if mode == "pdg":
        return Kp * e + Kd * de + bias - passive
    M6 = mass_matrix(model, data)[np.ix_(arm.vidx, arm.vidx)]
    return M6 @ (ddq_d + Kp * e + Kd * de) + bias - passive


def run(model_path, mode, hold=2.0, dt=0.0005, show_plot=True):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep = dt
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    data = mujoco.MjData(model)
    arm = Arm(model)
    configure_dynamics(model, data, arm)
    if COMP_PASSIVE:
        check_passive(model, arm)
    arm.set_q(data, HOME)
    mujoco.mj_forward(model, data)

    log_t, log_q, log_qd, log_tau = [], [], [], []
    rows = []
    q_start = HOME.copy()
    max_contacts = 0
    boundaries = []
    for name, q_goal in SEQUENCE:
        move_T = max(1.5, 1.875 * np.max(np.abs(q_goal - q_start)) / 1.5)
        n_total = int(round((move_T + hold) / dt))
        n_last = int(round(1.0 / dt))
        err_hist, vel_hist, sq_err, sat = [], [], [], 0
        for k in range(n_total):
            t = k * dt
            q_d, dq_d, ddq_d = min_jerk(q_start, q_goal, t, move_T)
            mujoco.mj_step1(model, data)
            tau_raw = torque_command(model, data, arm, mode, q_d, dq_d, ddq_d)
            sat += int(np.any(np.abs(tau_raw) > TORQUE_LIMITS))
            data.ctrl[arm.aidx] = np.clip(tau_raw, -TORQUE_LIMITS,
                                          TORQUE_LIMITS)
            mujoco.mj_step2(model, data)
            max_contacts = max(max_contacts, data.ncon)

            err = q_d - data.qpos[arm.qidx]
            sq_err.append(np.mean(err**2))
            if k >= n_total - n_last:
                err_hist.append(np.abs(q_goal - data.qpos[arm.qidx]))
                vel_hist.append(np.abs(data.qvel[arm.vidx]))
            if k % 20 == 0:
                log_t.append(data.time)
                log_q.append(data.qpos[arm.qidx].copy())
                log_qd.append(q_d.copy())
                log_tau.append(tau_raw.copy())
            if not (np.all(np.isfinite(data.qpos)) and
                    np.max(np.abs(data.qvel[arm.vidx])) < 50.0):
                print(f"  [{mode}] UNSTABLE during move to '{name}'")
                return None
        e_max = np.max(err_hist)
        v_max = np.max(vel_hist)
        worst = int(np.argmax(np.max(err_hist, axis=0)))
        ok = e_max < 1e-3 and v_max < 1e-3
        rows.append((name, e_max, v_max, worst, np.sqrt(np.mean(sq_err)),
                     sat, ok))
        boundaries.append(data.time)
        q_start = q_goal.copy()

    print(f"\n=== mode: {mode} | dt={dt} | max contacts={max_contacts} ===")
    print(f"{'move':6s} {'final|e| rad':>13s} {'final|v|':>10s} "
          f"{'worst joint':>12s} {'rms track':>10s} {'sat steps':>9s}  result")
    for name, e, v, w, rms, sat, ok in rows:
        print(f"{name:6s} {e:13.2e} {v:10.2e} {w + 1:12d} {rms:10.2e} "
              f"{sat:9d}  {'PASS' if ok else 'FAIL'}")

    if show_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            t = np.array(log_t)
            q = np.array(log_q)
            qd = np.array(log_qd)
            tau = np.array(log_tau)
            fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
            for i in range(6):
                ax[0].plot(t, qd[:, i], "--", lw=0.8)
                ax[0].plot(t, q[:, i], lw=1.0, label=f"j{i + 1}")
                ax[1].plot(t, q[:, i] - qd[:, i], lw=1.0)
                ax[2].plot(t, tau[:, i], lw=1.0)
            ax[0].set_ylabel("joint angle [rad] (dashed = target)")
            ax[1].set_ylabel("tracking error [rad]")
            ax[2].set_ylabel("commanded torque [N m]")
            ax[2].set_xlabel("time [s]")
            for a in ax:
                for b in boundaries:
                    a.axvline(b, color="k", lw=0.3)
                a.grid(alpha=0.3)
            ax[0].legend(ncol=6, fontsize=8)
            ax[0].set_title(f"UR12e joint tracking, mode = {mode}")
            out = Path("results")
            out.mkdir(exist_ok=True)
            fig.tight_layout()
            fig.savefig(out / f"gravcomp_{mode}.png", dpi=130)
            plt.close(fig)
            print(f"  saved results/gravcomp_{mode}.png")
        except ImportError:
            print("  (matplotlib not installed; skipping plot)")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/ur12e_pd_fixed.xml")
    ap.add_argument("--mode", default="all",
                    choices=["pd", "pdg", "ctc", "all"])
    ap.add_argument("--dt", type=float, default=0.0005)
    ap.add_argument("--no-passive-comp", action="store_true",
                    help="do not cancel joint damping (to compare)")
    args = ap.parse_args()
    COMP_PASSIVE = not args.no_passive_comp
    modes = ["pd", "pdg", "ctc"] if args.mode == "all" else [args.mode]
    for m in modes:
        run(args.model, m, dt=args.dt)
