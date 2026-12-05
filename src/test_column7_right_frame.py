"""Continuous Connect-4 demonstration with idealized token attachment.

Starts at pre-grasp; HOME approach is not yet collision-free.
The attachment and final board placement are virtual, not physical.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from robot_common import Arm, TORQUE_LIMITS, configure_dynamics, min_jerk
from run_columns import load_poses
from test_ur12e_gravcomp import torque_command

ap = argparse.ArgumentParser()
ap.add_argument("--viewer", action="store_true")
ap.add_argument(
    "--column",
    type=int,
    choices=range(1, 8),
    default=4,
    help="Connect-4 column (1-7)"
)
args = ap.parse_args()

if args.column == 1:
    raise SystemExit(
        "Column 1 alignment has not passed validation yet."
    )

m = mujoco.MjModel.from_xml_path(
    "models/connect4_ur10e_right_frame_test.xml"
)
m.opt.timestep = 0.0005
m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
d = mujoco.MjData(m)
arm = Arm(m)
configure_dynamics(m, d, arm)

q_pre = np.load("results/pickup_edge_pregrasp_q.npy")
q_grasp = np.load("results/pickup_edge_grasp_q.npy")
q_via = np.load("results/transport_waypoint_q.npy")
q_board = load_poses(
    "results/reach_sweep.csv"
)[(args.column, "hover")]
q_aligned = np.load(
    f"results/column{args.column}_aligned_hover_q.npy"
)
q_release = np.load(
    f"results/column{args.column}_release_q.npy"
)

site = m.site("grasp_site").id
joint = m.joint("red_token_freejoint")
qadr = int(joint.qposadr[0])
vadr = int(joint.dofadr[0])
token_body = int(joint.bodyid[0])
token_geom = m.geom("red_token_geom")

left_act = m.actuator("hande_left_control").id
right_act = m.actuator("hande_right_control").id

arm.set_q(d, q_pre)
d.ctrl[left_act] = 0.0
d.ctrl[right_act] = 0.0
mujoco.mj_forward(m, d)

viewer = mujoco.viewer.launch_passive(m, d) if args.viewer else None

if viewer is not None:
    with viewer.lock():
        viewer.cam.lookat[:] = [-0.25, -0.05, 1.05]
        viewer.cam.distance = 2.0
        viewer.cam.azimuth = 140
        viewer.cam.elevation = -20
    viewer.sync()

attached = False
rel_pos = None
rel_rot = None
original_quat = None
saturated = 0

def update_token():
    if not attached:
        return

    mujoco.mj_forward(m, d)

    R = d.site_xmat[site].reshape(3, 3).copy()
    p = d.site_xpos[site].copy()

    d.qpos[qadr:qadr+3] = p + R @ rel_pos

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(
        quat, (R @ rel_rot).reshape(9)
    )
    d.qpos[qadr+3:qadr+7] = quat
    d.qvel[vadr:vadr+6] = 0.0
    mujoco.mj_forward(m, d)

def step(qd, dqd, ddqd):
    global saturated

    mujoco.mj_step1(m, d)
    tau = torque_command(m, d, arm, "ctc", qd, dqd, ddqd)

    if np.any(np.abs(tau) > TORQUE_LIMITS):
        saturated += 1

    d.ctrl[arm.aidx] = np.clip(
        tau, -TORQUE_LIMITS, TORQUE_LIMITS
    )

    mujoco.mj_step2(m, d)
    update_token()

    if not np.all(np.isfinite(d.qpos)):
        raise RuntimeError("Non-finite simulation state")

def sync(k):
    if viewer is not None and k % 40 == 0:
        viewer.sync()
        time.sleep(m.opt.timestep * 40)

def move(label, target, duration=2.0):
    start = arm.q(d)
    print(f"\n=== {label} ===", flush=True)

    n = round((duration + 0.4) / m.opt.timestep)

    for k in range(n):
        qd, dqd, ddqd = min_jerk(
            start, target, k*m.opt.timestep, duration
        )
        step(qd, dqd, ddqd)
        sync(k)

    err = np.max(np.abs(arm.q(d) - target))
    print("Final joint error (rad):", round(err, 6))

    if err > 0.02:
        raise RuntimeError(f"{label}: excessive tracking error")

try:
    # Phase 1: settle token while holding the arm at pre-grasp.
    print("\n=== PHASE 1: PRE-GRASP ===")
    zero = np.zeros(6)

    for k in range(round(0.5 / m.opt.timestep)):
        step(q_pre, zero, zero)
        sync(k)

    # Phase 2: move down to the verified grasp configuration.
    move("PHASE 2: DESCEND TO TOKEN", q_grasp)

    # Phase 3: visual finger closure, followed by virtual attachment.
    print("\n=== PHASE 3: VIRTUAL GRASP ===")

    n = round(0.6 / m.opt.timestep)
    for k in range(n):
        u = (k+1)/n
        d.ctrl[left_act] = 0.0073*u
        d.ctrl[right_act] = 0.0073*u
        step(q_grasp, zero, zero)
        sync(k)

    mujoco.mj_forward(m, d)
    original_quat = d.qpos[qadr+3:qadr+7].copy()

    R = d.site_xmat[site].reshape(3, 3).copy()
    p = d.site_xpos[site].copy()
    token_p = d.xpos[token_body].copy()
    token_R = d.xmat[token_body].reshape(3, 3).copy()

    rel_pos = R.T @ (token_p-p)
    rel_rot = R.T @ token_R

    token_geom.contype = 0
    token_geom.conaffinity = 0
    attached = True

    print("Virtual attachment enabled.")

    # Phase 4: lift.
    move("PHASE 4: LIFT TOKEN", q_pre)

    # Phase 5: collision-checked transport route.
    move("PHASE 5A: TRANSPORT VIA WAYPOINT", q_via)
    move(f"PHASE 5B: MOVE ABOVE COLUMN {args.column}", q_board)

    # Rotate the wrist while safely above the board.
    move("PHASE 6: ALIGN TOKEN WITH BOARD", q_aligned)

    # Lower the carried token to the opening.
    move("PHASE 7: CONTROLLED DESCENT", q_release)

    print("\\n=== PHASE 8: GRAVITY RELEASE ===", flush=True)

    # Open fingers before enabling physical token contacts.
    # The token remains virtually attached during opening.
    n_open = round(0.6 / m.opt.timestep)
    for k in range(n_open):
        u = (k + 1) / n_open
        d.ctrl[left_act] = 0.0073 * (1-u)
        d.ctrl[right_act] = 0.0073 * (1-u)
        step(q_release, np.zeros(6), np.zeros(6))
        sync(k)

    # Stop virtual attachment. Enable physical contact.
    attached = False
    d.qvel[vadr:vadr+6] = 0.0
    token_geom.contype = 1
    token_geom.conaffinity = 1
    mujoco.mj_forward(m, d)

    released_at = d.geom_xpos[token_geom.id].copy()
    print("Token released at:", np.round(released_at, 5))

    # Hold robot still while the token falls under gravity.
    max_pen_mm = 0.0
    n_settle = round(1.5 / m.opt.timestep)

    for k in range(n_settle):
        step(q_release, np.zeros(6), np.zeros(6))

        for i in range(d.ncon):
            c = d.contact[i]
            if token_geom.id in (c.geom1, c.geom2):
                max_pen_mm = max(
                    max_pen_mm, max(0.0, -c.dist)*1000
                )

        if args.column == 7 and k % max(
            1, round(0.05 / m.opt.timestep)
        ) == 0:
            pos = d.geom_xpos[token_geom.id].copy()
            print(
                f"DROP_TRACE t={k*m.opt.timestep:.3f} "
                f"x={pos[0]:.5f} y={pos[1]:.5f} "
                f"z={pos[2]:.5f}",
                flush=True
            )

        if args.column == 7 and k % max(
            1, round(0.1 / m.opt.timestep)
        ) == 0:
            contacts = []
            for i in range(d.ncon):
                c = d.contact[i]
                if token_geom.id not in (c.geom1, c.geom2):
                    continue

                other = (
                    c.geom2 if c.geom1 == token_geom.id
                    else c.geom1
                )
                contacts.append(
                    (
                        m.geom(other).name,
                        round(c.dist*1000, 3)
                    )
                )

            print(
                f"CONTACT_TRACE t={k*m.opt.timestep:.2f} "
                f"x={d.geom_xpos[token_geom.id][0]:.5f} "
                f"contacts={contacts}",
                flush=True
            )

        sync(k)

    final_pos = d.geom_xpos[token_geom.id].copy()
    final_speed = np.linalg.norm(d.qvel[vadr:vadr+3])

    print("\\n=== GRAVITY PLACEMENT RESULT ===")
    print("Final token position:", np.round(final_pos, 5))
    print("Final token speed (m/s):", round(final_speed, 5))
    print("Maximum token penetration (mm):",
          round(max_pen_mm, 3))
    print("Torque-saturated steps:", saturated)

    success = (
        abs(
            final_pos[0] -
            (-0.435 + (args.column-1)*0.045)
        ) < 0.003
        and abs(final_pos[1]) < 0.004
        and 1.02 < final_pos[2] < 1.05
        and final_speed < 0.05
    )

    if success:
        print(f"PASS: Token settled in column {args.column} under gravity.")
    else:
        print("CHECK: Gravity placement failed.")

    # Retreat vertically using the validated IK endpoints.
    move("PHASE 9: EMPTY-GRIPPER RETREAT", q_aligned)
    print("\\nDemo complete.")
    if viewer is not None:
        print("Close the viewer to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.03)

finally:
    if viewer is not None:
        viewer.close()
