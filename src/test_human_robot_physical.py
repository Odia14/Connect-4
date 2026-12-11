"""Test a human gravity drop followed by a robot placement."""

import mujoco
import numpy as np

from connect4_physical_controller import PhysicalConnect4Controller

robot = PhysicalConnect4Controller()

RED = [0.9, 0.1, 0.1, 1.0]
YELLOW = [1.0, 0.85, 0.0, 1.0]

# HUMAN MOVE: activate one token from the physical pool.
print("\n===== HUMAN: COLUMN 4, ROW 1 =====", flush=True)

piece = robot.pool[robot.next_piece]
robot.next_piece += 1

q = piece["q"]
v = piece["v"]
gid = piece["geom"]

# Copy the original token's upright orientation.
quat = robot.token_start[3:7].copy()

robot.d.qpos[q:q+3] = [-0.300, 0.0, 1.315]
robot.d.qpos[q+3:q+7] = quat
robot.d.qvel[v:v+6] = 0.0

robot.m.geom_contype[gid] = 1
robot.m.geom_conaffinity[gid] = 1
robot.m.geom_rgba[gid] = RED
robot.m.body_gravcomp[piece["body"]] = 0

mujoco.mj_forward(robot.m, robot.d)

# Simulate gravity while holding the UR10e at pre-grasp.
robot.hold(robot.q_pre, 1.5)

human_pos = robot.d.geom_xpos[gid].copy()

print("Human token settled:", np.round(human_pos, 5))

if not (
    abs(human_pos[0] + 0.300) < 0.005
    and abs(human_pos[2] - 1.038) < 0.008
):
    raise RuntimeError("Human token failed to settle")

# ROBOT MOVE: actual UR10e trajectory and physical release.
print("\n===== ROBOT: COLUMN 4, ROW 2 =====", flush=True)

robot_piece = robot.place_physical(
    column=4,
    row=1,
    color=YELLOW
)

mujoco.mj_forward(robot.m, robot.d)

p1 = robot.d.geom_xpos[gid].copy()
p2 = robot.d.geom_xpos[robot_piece["geom"]].copy()

separation = (p2[2] - p1[2]) * 1000

print("\n===== FINAL HUMAN + ROBOT RESULT =====")
print("Human token:", np.round(p1, 5))
print("Robot token:", np.round(p2, 5))
print("Vertical separation (mm):", round(separation, 3))
print("Torque-saturated steps:", robot.saturated)

if not 35 < separation < 45:
    raise RuntimeError("Human-robot physical stack failed")

if robot.saturated != 0:
    raise RuntimeError("Torque saturation detected")

print("\nPASS: Human and robot tokens physically stacked.")
