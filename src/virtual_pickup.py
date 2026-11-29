"""First virtual pickup: edge-grasp pose -> controlled lift.

The token is attached kinematically to the Hand-E.
This is NOT a validated contact-force grasp.
"""
import argparse
import time
import numpy as np
import mujoco
import mujoco.viewer

from robot_common import (
    Arm, TORQUE_LIMITS, configure_dynamics, min_jerk
)
from test_ur12e_gravcomp import torque_command

parser = argparse.ArgumentParser()
parser.add_argument("--viewer", action="store_true")
args = parser.parse_args()

m = mujoco.MjModel.from_xml_path(
    "models/connect4_ur10e_holder_physics.xml"
)
m.opt.timestep = 0.0005
m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

d = mujoco.MjData(m)
arm = Arm(m)
configure_dynamics(m, d, arm)

q_grasp = np.load("results/pickup_edge_grasp_q.npy")
q_lift = np.load("results/pickup_edge_pregrasp_q.npy")

sid = m.site("grasp_site").id
token_joint = m.joint("red_token_freejoint")
token_body = int(token_joint.bodyid[0])
token_geom = m.geom("red_token_geom")
qadr = int(token_joint.qposadr[0])
vadr = int(token_joint.dofadr[0])

left_act = m.actuator("hande_left_control").id
right_act = m.actuator("hande_right_control").id

arm.set_q(d, q_grasp)
d.ctrl[left_act] = 0.0
d.ctrl[right_act] = 0.0
mujoco.mj_forward(m, d)

def control_step(q_target, dq_target, ddq_target):
    mujoco.mj_step1(m, d)
    tau = torque_command(
        m, d, arm, "ctc",
        q_target, dq_target, ddq_target
    )
    d.ctrl[arm.aidx] = np.clip(
        tau, -TORQUE_LIMITS, TORQUE_LIMITS
    )
    mujoco.mj_step2(m, d)

# First let the token settle in its holder under gravity.
zeros = np.zeros(6)
for _ in range(int(0.5 / m.opt.timestep)):
    control_step(q_grasp, zeros, zeros)

mujoco.mj_forward(m, d)
token_start = d.xpos[token_body].copy()
grasp_start = d.site_xpos[sid].copy()

# Preserve the token pose relative to the grasp reference.
R_site = d.site_xmat[sid].reshape(3, 3).copy()
R_token = d.xmat[token_body].reshape(3, 3).copy()

relative_pos = R_site.T @ (token_start - grasp_start)
relative_rot = R_site.T @ R_token

print("\n=== VIRTUAL PICKUP ===")
print("Token start:", np.round(token_start, 4))
print("Grasp-site start:", np.round(grasp_start, 4))
print("Relative position:", np.round(relative_pos, 4))

# Disable token contacts WHILE virtually attached.
# This avoids counting an idealized attachment as physical gripping.
token_geom.contype = 0
token_geom.conaffinity = 0

def update_attached_token():
    mujoco.mj_forward(m, d)

    R = d.site_xmat[sid].reshape(3, 3).copy()
    p = d.site_xpos[sid].copy()

    new_pos = p + R @ relative_pos
    new_rot = R @ relative_rot

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, new_rot.reshape(9))

    d.qpos[qadr:qadr + 3] = new_pos
    d.qpos[qadr + 3:qadr + 7] = quat
    d.qvel[vadr:vadr + 6] = 0.0
    mujoco.mj_forward(m, d)

T = 2.0
hold = 0.4
steps = int((T + hold) / m.opt.timestep)

viewer = mujoco.viewer.launch_passive(m, d) if args.viewer else None

try:
    for i in range(steps):
        t = i * m.opt.timestep
        qd, dqd, ddqd = min_jerk(q_grasp, q_lift, t, T)

        # Visual finger closure. Token attachment remains virtual.
        progress = min(t / 0.5, 1.0)
        d.ctrl[left_act] = 0.0073 * progress
        d.ctrl[right_act] = 0.0073 * progress

        control_step(qd, dqd, ddqd)
        update_attached_token()

        if not np.all(np.isfinite(d.qpos)):
            raise RuntimeError("Simulation became unstable")

        if viewer is not None and i % 40 == 0:
            viewer.sync()
            time.sleep(m.opt.timestep * 40)

    token_end = d.xpos[token_body].copy()
    grasp_end = d.site_xpos[sid].copy()

    actual_relative = (
        d.site_xmat[sid].reshape(3, 3).T
        @ (token_end - grasp_end)
    )

    lift_mm = (token_end[2] - token_start[2]) * 1000
    relative_error_mm = (
        np.linalg.norm(actual_relative - relative_pos) * 1000
    )
    tracking_error = np.max(np.abs(arm.q(d) - q_lift))

    print("\n=== PICKUP RESULTS ===")
    print("Token end:", np.round(token_end, 4))
    print("Vertical lift (mm):", round(lift_mm, 2))
    print("Relative-position error (mm):",
          round(relative_error_mm, 5))
    print("Maximum arm joint error (rad):",
          round(tracking_error, 6))

    if (
        lift_mm > 60
        and relative_error_mm < 0.1
        and tracking_error < 0.02
    ):
        print("PASS: Virtual token pickup and lift completed.")
    else:
        print("CHECK: Pickup metrics need investigation.")

    if viewer is not None:
        print("Close the MuJoCo viewer to finish.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.03)

finally:
    if viewer is not None:
        viewer.close()
