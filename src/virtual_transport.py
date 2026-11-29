"""Computed-torque transport of a virtually attached Connect-4 token.

Starts at the saved pickup pre-grasp pose with the token already lifted.
Uses a collision-checked intermediate waypoint. Does not release the token.
"""
import argparse
import time
import numpy as np
import mujoco
import mujoco.viewer

from robot_common import Arm, TORQUE_LIMITS, configure_dynamics, min_jerk
from run_columns import load_poses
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
q_pickup = np.load("results/pickup_edge_pregrasp_q.npy")
q_via = np.load("results/transport_waypoint_q.npy")
q_goal = load_poses("results/reach_sweep.csv")[(4, "hover")]

site_id = m.site("grasp_site").id
joint = m.joint("red_token_freejoint")
qadr = int(joint.qposadr[0])
vadr = int(joint.dofadr[0])
body_id = int(joint.bodyid[0])
token_geom_id = m.geom("red_token_geom").id

# Construct the virtual attachment transform at the grasp pose.
arm.set_q(d, q_grasp)
d.qpos[qadr:qadr+3] = [-0.0502, -0.2, 0.7818]
mujoco.mj_forward(m, d)

R_grasp = d.site_xmat[site_id].reshape(3, 3).copy()
p_grasp = d.site_xpos[site_id].copy()
p_token = d.xpos[body_id].copy()
R_token = d.xmat[body_id].reshape(3, 3).copy()

relative_pos = R_grasp.T @ (p_token - p_grasp)
relative_rot = R_grasp.T @ R_token

# Virtual attachment: disable token collision response.
token_geom = m.geom(token_geom_id)
token_geom.contype = 0
token_geom.conaffinity = 0

def attach_update():
    mujoco.mj_forward(m, d)
    R = d.site_xmat[site_id].reshape(3, 3).copy()
    p = d.site_xpos[site_id].copy()

    d.qpos[qadr:qadr+3] = p + R @ relative_pos

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(
        quat, (R @ relative_rot).reshape(9)
    )
    d.qpos[qadr+3:qadr+7] = quat
    d.qvel[vadr:vadr+6] = 0.0
    mujoco.mj_forward(m, d)

# Begin at the previously verified lifted arm configuration.
arm.set_q(d, q_pickup)
attach_update()
token_start = d.xpos[body_id].copy()

for side in ("left", "right"):
    d.ctrl[m.actuator(f"hande_{side}_control").id] = 0.0073

viewer = mujoco.viewer.launch_passive(m, d) if args.viewer else None
worst_penetration_mm = 0.0
contact_pairs = set()
saturated_steps = 0

try:
    waypoints = [
        ("pickup -> waypoint", q_pickup, q_via),
        ("waypoint -> column 4", q_via, q_goal),
    ]

    for label, q0, q1 in waypoints:
        T = max(2.0, 1.875 * np.max(np.abs(q1-q0)) / 1.5)
        steps = int(round((T + 0.4) / m.opt.timestep))

        print(f"\nExecuting: {label} ({T:.2f} s motion)")

        for k in range(steps):
            t = k * m.opt.timestep
            qd, dqd, ddqd = min_jerk(q0, q1, t, T)

            mujoco.mj_step1(m, d)
            tau = torque_command(m, d, arm, "ctc",
                                 qd, dqd, ddqd)

            if np.any(np.abs(tau) > TORQUE_LIMITS):
                saturated_steps += 1

            d.ctrl[arm.aidx] = np.clip(
                tau, -TORQUE_LIMITS, TORQUE_LIMITS
            )
            mujoco.mj_step2(m, d)
            attach_update()

            if not np.all(np.isfinite(d.qpos)):
                raise RuntimeError("Non-finite simulation state")

            for i in range(d.ncon):
                c = d.contact[i]
                if c.dist < -1e-4:
                    depth = -c.dist * 1000
                    worst_penetration_mm = max(
                        worst_penetration_mm, depth
                    )
                    if depth > 1.0:
                        b1 = m.body(
                            int(m.geom_bodyid[c.geom1])
                        ).name
                        b2 = m.body(
                            int(m.geom_bodyid[c.geom2])
                        ).name
                        contact_pairs.add(tuple(sorted((b1, b2))))
                        raise RuntimeError(
                            f"Unsafe penetration {depth:.2f} mm: "
                            f"{b1} <-> {b2}"
                        )

            if viewer is not None and k % 40 == 0:
                viewer.sync()
                time.sleep(m.opt.timestep * 40)

        error = np.max(np.abs(arm.q(d) - q1))
        print("Final joint error (rad):", round(error, 6))

    token_end = d.xpos[body_id].copy()
    print("\n=== VIRTUAL TRANSPORT RESULT ===")
    print("Token start:", np.round(token_start, 4))
    print("Token end:", np.round(token_end, 4))
    print("Grasp site end:",
          np.round(d.site_xpos[site_id], 4))
    print("Worst sampled penetration (mm):",
          round(worst_penetration_mm, 4))
    print("Torque-saturated steps:", saturated_steps)
    print("Token still virtually attached: YES")

    if (
        np.max(np.abs(arm.q(d) - q_goal)) < 0.02
        and saturated_steps == 0
        and worst_penetration_mm < 1.0
    ):
        print("PASS: Virtual transport to column 4 hover.")
    else:
        print("CHECK: Transport needs further validation.")

    if viewer is not None:
        print("Close the viewer to finish.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.03)

finally:
    if viewer is not None:
        viewer.close()
