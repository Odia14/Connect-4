"""Test an improved Connect-4 channel geometry."""
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

SOURCE = Path("models/connect4_ur10e_functional_board.xml")
OUTPUT = Path("models/connect4_ur10e_functional_board_v2.xml")

tree = ET.parse(SOURCE)
root = tree.getroot()

board = root.find(".//body[@name='connect4_board']")
assert board is not None

# Adjust guide walls: inner surfaces at +/- 6 mm.
for name, y in (
    ("channel_front", -0.008),
    ("channel_back", 0.008),
):
    wall = board.find(f"./geom[@name='{name}']")
    assert wall is not None

    wall.set("pos", f"0 {y:.6f} -0.005")
    wall.set("size", "0.1675 0.002 0.155")

# Replace the narrow bottom bar with a full-depth support.
bottom = board.find("./geom[@name='bottom_frame']")
assert bottom is not None
bottom.set("pos", "0 0 -0.140")
bottom.set("size", "0.1675 0.016 0.008")

# Lower collision timestep for better contact resolution.
option = root.find("option")
if option is None:
    option = ET.SubElement(root, "option")
option.set("timestep", "0.0005")

tree.write(OUTPUT, encoding="unicode")
print("Created:", OUTPUT)

m = mujoco.MjModel.from_xml_path(str(OUTPUT))
d = mujoco.MjData(m)

j = m.joint("red_token_freejoint")
qa = int(j.qposadr[0])
va = int(j.dofadr[0])

# Start 20 mm above the original top surface.
d.qpos[qa:qa+3] = [-0.3, 0.0, 1.315]
d.qvel[:] = 0.0

mujoco.mj_forward(m, d)

print("\n=== BOARD V2 GRAVITY TEST ===")
print("Timestep:", m.opt.timestep)
print("Initial position:", d.qpos[qa:qa+3])

for step in range(round(1.5/m.opt.timestep)):
    mujoco.mj_step(m, d)

    if step % round(0.1/m.opt.timestep) == 0:
        print(
            f"t={d.time:.2f} "
            f"token={np.round(d.qpos[qa:qa+3],4)}"
        )

final = d.qpos[qa:qa+3]
speed = np.linalg.norm(d.qvel[va:va+3])

print("\nFinal position:", np.round(final,5))
print("Final speed:", round(speed,5), "m/s")

if (
    abs(final[0] + 0.3) < 0.003
    and abs(final[1]) < 0.004
    and 1.02 < final[2] < 1.05
    and speed < 0.05
):
    print("PASS: Gravity-driven token placement.")
else:
    print("CHECK: Token placement still requires adjustment.")
