"""Two robot moves, same column, persistent physical tokens."""

import mujoco
import numpy as np

from connect4_physical_controller import PhysicalConnect4Controller

robot = PhysicalConnect4Controller()

print("\n===== FIRST ROBOT PLACEMENT =====")
first = robot.place_physical(4, 0)

print("\n===== SECOND ROBOT PLACEMENT =====")
second = robot.place_physical(4, 1)

mujoco.mj_forward(robot.m, robot.d)

p1 = robot.d.geom_xpos[first["geom"]].copy()
p2 = robot.d.geom_xpos[second["geom"]].copy()

separation = (p2[2] - p1[2]) * 1000

print("\n=== FINAL TWO-MOVE ROBOT TEST ===")
print("First token:", np.round(p1, 5))
print("Second token:", np.round(p2, 5))
print("Vertical separation (mm):", round(separation, 3))
print("Torque-saturated steps:", robot.saturated)

if not 35 < separation < 45:
    raise RuntimeError("Physical stacking separation failed")

if robot.saturated:
    raise RuntimeError("Torque saturation detected")

print("\nPASS: Two robot moves formed a physical stack.")
