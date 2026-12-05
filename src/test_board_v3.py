"""Experiment with bottom-frame contact and lower token release."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

source = Path("models/connect4_ur10e_functional_board_v2.xml")
output = Path("models/connect4_ur10e_functional_board_v3.xml")

tree = ET.parse(source)
root = tree.getroot()
board = root.find(".//body[@name='connect4_board']")
bottom = board.find("./geom[@name='bottom_frame']")

# Firmer normal-contact response.
bottom.set("solref", "0.005 1")
bottom.set("solimp", "0.95 0.99 0.001")
bottom.set("friction", "1 0.005 0.0001")

tree.write(output, encoding="unicode")
print("Created:", output)

m = mujoco.MjModel.from_xml_path(str(output))
d = mujoco.MjData(m)

j = m.joint("red_token_freejoint")
qa = int(j.qposadr[0])
va = int(j.dofadr[0])
gid = m.geom("red_token_geom").id

for start_z in [1.315, 1.305]:
    mujoco.mj_resetData(m, d)

    d.qpos[qa:qa+3] = [-0.3, 0, start_z]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)

    max_pen = 0.0
    worst_time = 0.0

    for k in range(round(1.5/m.opt.timestep)):
        mujoco.mj_step(m, d)

        for i in range(d.ncon):
            c = d.contact[i]
            if gid in (c.geom1, c.geom2):
                pen = max(0, -c.dist)*1000
                if pen > max_pen:
                    max_pen = pen
                    worst_time = d.time

    pos = d.qpos[qa:qa+3].copy()
    speed = np.linalg.norm(d.qvel[va:va+3])

    print(f"\n=== START Z = {start_z:.3f} m ===")
    print("Final position:", np.round(pos, 5))
    print("Final speed:", round(speed, 5), "m/s")
    print("Maximum penetration:",
          round(max_pen, 3), "mm")
    print("Worst-contact time:",
          round(worst_time, 4), "s")
    print("Settled in column:",
          abs(pos[0]+0.3)<0.003
          and abs(pos[1])<0.004
          and 1.02<pos[2]<1.05
          and speed<0.05)
