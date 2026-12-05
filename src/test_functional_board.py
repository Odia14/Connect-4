"""Build a functional board variant and test one gravity drop."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

SOURCE = Path("models/connect4_ur10e_holder_physics.xml")
OUTPUT = Path("models/connect4_ur10e_functional_board.xml")

# --- Create a separate board model ---
tree = ET.parse(SOURCE)
root = tree.getroot()

board = root.find(".//body[@name='connect4_board']")
if board is None:
    raise RuntimeError("Board body not found")

top = board.find("./geom[@name='top_frame']")
if top is None:
    raise RuntimeError("Top frame not found")

# Remove the solid bar covering the entry.
board.remove(top)

# Seven columns, separated by six thin dividers.
for i in range(6):
    x = -0.1125 + 0.045 * i

    ET.SubElement(board, "geom", {
        "name": f"column_divider_{i}",
        "type": "box",
        "pos": f"{x:.6f} 0 0",
        "size": "0.001 0.007 0.145",
        "rgba": "0.2 0.4 0.8 0.8",
        "contype": "1",
        "conaffinity": "1",
    })

# Front and back walls guide the upright disk.
for name, y in (
    ("channel_front", -0.009),
    ("channel_back", 0.009),
):
    ET.SubElement(board, "geom", {
        "name": name,
        "type": "box",
        "pos": f"0 {y:.6f} 0",
        "size": "0.1675 0.002 0.145",
        "rgba": "0.2 0.5 0.9 0.12",
        "contype": "1",
        "conaffinity": "1",
    })

tree.write(OUTPUT, encoding="unicode")
print("Created:", OUTPUT)

# --- Load model and prepare token ---
m = mujoco.MjModel.from_xml_path(str(OUTPUT))
d = mujoco.MjData(m)

joint = m.joint("red_token_freejoint")
qadr = int(joint.qposadr[0])
vadr = int(joint.dofadr[0])

# Preserve the original upright token orientation.
original_quat = d.qpos[qadr+3:qadr+7].copy()

# Column 4 = index 3 in the seven-column board.
start = np.array([-0.3, 0.0, 1.335])

d.qpos[qadr:qadr+3] = start
d.qpos[qadr+3:qadr+7] = original_quat
d.qvel[:] = 0.0

mujoco.mj_forward(m, d)

print("\n=== GRAVITY DROP TEST ===")
print("Initial token:", np.round(d.qpos[qadr:qadr+3], 5))
print("Token quaternion:", np.round(original_quat, 5))

dt = m.opt.timestep
duration = 2.0
samples = []

for step in range(round(duration / dt)):
    mujoco.mj_step(m, d)

    if step % max(1, round(0.1 / dt)) == 0:
        p = d.qpos[qadr:qadr+3].copy()
        samples.append(p)

final = d.qpos[qadr:qadr+3].copy()
speed = np.linalg.norm(d.qvel[vadr:vadr+3])

print("\nTime samples:")
for i, p in enumerate(samples):
    print(f"{i*0.1:4.1f}s  {np.round(p, 4)}")

print("\nFinal token center:", np.round(final, 5))
print("Final linear speed (m/s):", round(speed, 5))

# Check whether the token stayed in column 4 and settled.
x_error = abs(final[0] - (-0.3))
y_error = abs(final[1])
z_error = abs(final[2] - 1.035)

print("X error (mm):", round(x_error*1000, 3))
print("Y error (mm):", round(y_error*1000, 3))
print("Height error from expected bottom (mm):",
      round(z_error*1000, 3))

if (
    x_error < 0.003
    and y_error < 0.006
    and z_error < 0.012
    and speed < 0.05
):
    print("\nPASS: Token settled in column 4.")
else:
    print("\nCHECK: Token did not settle as expected.")
