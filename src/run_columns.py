"""Drive the arm home -> (hover -> release -> hover) per column -> home in the
FULL scene with the computed-torque controller, logging contacts and tracking.

    python src/run_columns.py --cols 4,1,7
    python src/run_columns.py --cols 4 --viewer

Step 1 (kinematic precheck): every joint-space segment is sampled densely and
any contact along the straight-line joint path is reported. Step 2 (dynamics):
the segments are executed with min-jerk references and CTC.

Pass per segment: contact-free, final error < 2e-3 rad, no torque saturation.
Poses come from results/reach_sweep.csv (run reach_sweep.py first).
"""
import argparse
import csv
import time

import mujoco
import mujoco.viewer
import numpy as np

from robot_common import HOME, TORQUE_LIMITS, Arm, configure_dynamics, min_jerk
from test_ur12e_gravcomp import torque_command


def load_poses(path):
    poses = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            poses[(int(r["column"]), r["pose"])] = np.array(
                [float(r[f"q{i + 1}"]) for i in range(6)])
    return poses


def pairs_now(model, data):
    out = set()
    for i in range(data.ncon):
        c = data.contact[i]
        b1 = model.body(model.geom_bodyid[c.geom1]).name
        b2 = model.body(model.geom_bodyid[c.geom2]).name
        out.add(f"{b1}<->{b2}")
    return out


def precheck(model, data, arm, waypoints, n=80):
    """Contacts along the straight joint-space line of every segment."""
    print("\n=== kinematic path precheck (no dynamics) ===")
    clean = True
    for (n0, q0), (n1, q1) in zip(waypoints[:-1], waypoints[1:]):
        hits = set()
        for i in range(n + 1):
            arm.set_q(data, q0 + (q1 - q0) * (i / n))
            mujoco.mj_forward(model, data)
            hits |= pairs_now(model, data)
        status = "clear" if not hits else "CONTACT: " + ", ".join(sorted(hits))
        clean &= not hits
        print(f"  {n0:11s} -> {n1:11s}  {status}")
    return clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/connect4_ur10e_scene.xml")
    ap.add_argument("--csv", default="results/reach_sweep.csv")
    ap.add_argument("--cols", default="4,1,7")
    ap.add_argument("--dt", type=float, default=0.0005)
    ap.add_argument("--hold", type=float, default=0.4)
    ap.add_argument("--viewer", action="store_true")
    args = ap.parse_args()

    poses = load_poses(args.csv)
    cols = [int(c) for c in args.cols.split(",")]
    waypoints = [("home", HOME)]
    for c in cols:
        waypoints += [(f"c{c} hover", poses[(c, "hover")]),
                      (f"c{c} release", poses[(c, "release")]),
                      (f"c{c} hover", poses[(c, "hover")])]
    waypoints.append(("home", HOME))

    model = mujoco.MjModel.from_xml_path(args.model)
    model.opt.timestep = args.dt
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    data = mujoco.MjData(model)
    arm = Arm(model)
    configure_dynamics(model, data, arm)

    arm.set_q(data, HOME)
    mujoco.mj_forward(model, data)
    print(f"contacts at home before stepping: {sorted(pairs_now(model, data)) or '-'}")
    
    path_clean = precheck(model, data, arm, waypoints)

    if not path_clean:
        print("\nSTOP: One or more planned paths have contacts.")
        print("Dynamic simulation skipped.")
        return

    arm.set_q(data, HOME)
    mujoco.mj_forward(model, data)
    viewer = mujoco.viewer.launch_passive(model, data) if args.viewer else None


    print("\n=== dynamic run (computed torque) ===")
    print(f"{'segment':26s} {'T s':>5s} {'final|e|':>9s} {'peak tau/lim':>12s} "
          f"{'sat':>4s}  contacts                         result")
    all_ok = True
    for (n0, q0), (n1, q1) in zip(waypoints[:-1], waypoints[1:]):
        T = max(1.0, 1.875 * np.max(np.abs(q1 - q0)) / 1.5)
        n_total = int(round((T + args.hold) / args.dt))
        seg_pairs, sat, peak = set(), 0, 0.0
        for k in range(n_total):
            q_d, dq_d, ddq_d = min_jerk(q0, q1, k * args.dt, T)
            mujoco.mj_step1(model, data)
            tau = torque_command(model, data, arm, "ctc", q_d, dq_d, ddq_d)
            ratio = float(np.max(np.abs(tau) / TORQUE_LIMITS))
            peak = max(peak, ratio)
            sat += int(ratio > 1.0)
            data.ctrl[arm.aidx] = np.clip(tau, -TORQUE_LIMITS, TORQUE_LIMITS)
            mujoco.mj_step2(model, data)
            if data.ncon:
                seg_pairs |= pairs_now(model, data)
            if viewer is not None and k % 40 == 0:
                viewer.sync()
                time.sleep(args.dt * 40)
            if not (np.all(np.isfinite(data.qpos)) and
                    np.max(np.abs(data.qvel[arm.vidx])) < 50.0):
                print(f"UNSTABLE during {n0} -> {n1}")
                return
        err = float(np.max(np.abs(q1 - arm.q(data))))
        ok = (not seg_pairs) and err < 2e-3 and sat == 0
        all_ok &= ok
        cont = ",".join(sorted(seg_pairs)) or "-"
        print(f"{n0 + ' -> ' + n1:26s} {T:5.2f} {err:9.1e} {peak:12.2f} "
              f"{sat:4d}  {cont[:32]:32s} {'PASS' if ok else 'FAIL'}")

    print(f"\nkinematic path precheck: {'clean' if path_clean else 'HAD CONTACTS'}"
          f" | dynamic run: {'ALL PASS' if all_ok else 'SEE FAILURES'}")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
