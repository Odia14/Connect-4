"""Test two freely falling Connect-4 tokens in one column."""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

SOURCE = Path("models/connect4_ur10e_persistent_game.xml")
OUTPUT = Path("models/connect4_stiff_stacking_test.xml")

tree = ET.parse(SOURCE)
root = tree.getroot()

# Find the existing physical token's body.
parent = None
original = None

for candidate in root.iter("body"):
    if candidate.find(
        "./freejoint[@name='red_token_freejoint']"
    ) is not None:
        original = candidate
        break

if original is None:
    raise RuntimeError("Original physical token body not found")

for candidate in root.iter():
    if original in list(candidate):
        parent = candidate
        break

if parent is None:
    raise RuntimeError("Token parent not found")

# Duplicate the original dynamic body and all its geometry.
second = deepcopy(original)

for element in second.iter():
    if "name" in element.attrib:
        element.set("name", element.get("name") + "_second")

second_geom = second.find(
    ".//geom[@name='red_token_geom_second']"
)

if second_geom is None:
    raise RuntimeError("Second token geom not found")

second_geom.set("rgba", "1 0.85 0 1")
parent.append(second)

# Narrow the front-to-back channel:
# wall centers at +/- 6.2 mm, each with 2 mm half-thickness.
# Internal faces: +/- 4.2 mm.
# Total channel width: 8.4 mm.
board = root.find(".//body[@name='connect4_board']")
if board is None:
    raise RuntimeError("Board not found")

front = board.find("./geom[@name='channel_front']")
back = board.find("./geom[@name='channel_back']")

if front is None or back is None:
    raise RuntimeError("Channel guide walls not found")

front.set("pos", "0 -0.0062 -0.005")
back.set("pos", "0 0.0062 -0.005")

# Stiffen contacts on the two tokens and board guides.
# These parameters are only for this isolated experiment.
for name in (
    "red_token_geom",
    "red_token_geom_second",
    "channel_front",
    "channel_back",
    "bottom_frame",
):
    geom = root.find(f".//geom[@name='{name}']")
    if geom is None:
        raise RuntimeError(f"Missing geom: {name}")

    geom.set("solref", "0.002 1")
    geom.set("solimp", "0.99 0.999 0.0001")
    geom.set("friction", "1 0.005 0.0001")

tree.write(OUTPUT, encoding="unicode")

m = mujoco.MjModel.from_xml_path(str(OUTPUT))
m.opt.timestep = 0.0002
m.opt.iterations = 200
m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

d = mujoco.MjData(m)

j1 = m.joint("red_token_freejoint")
j2 = m.joint("red_token_freejoint_second")

g1 = m.geom("red_token_geom").id
g2 = m.geom("red_token_geom_second").id

q1 = int(j1.qposadr[0])
q2 = int(j2.qposadr[0])

v1 = int(j1.dofadr[0])
v2 = int(j2.dofadr[0])

# Preserve the source token's upright quaternion.
orientation = d.qpos[q1+3:q1+7].copy()

# Put robot at its known pre-grasp configuration.
from robot_common import Arm

arm = Arm(m)
q_pre = np.load("results/pickup_edge_pregrasp_q.npy")
arm.set_q(d, q_pre)

arm_dofs = np.array([
    int(m.joint(name).dofadr[0])
    for name in (
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    )
])

def set_token(qadr, vadr, pos):
    d.qpos[qadr:qadr+3] = pos
    d.qpos[qadr+3:qadr+7] = orientation
    d.qvel[vadr:vadr+6] = 0

def run(duration):
    count = round(duration / m.opt.timestep)
    for _ in range(count):
        # Hold the robot fixed for this board-only experiment.
        arm.set_q(d, q_pre)
        d.qvel[arm_dofs] = 0
        mujoco.mj_step(m, d)

def position(gid):
    mujoco.mj_forward(m, d)
    return d.geom_xpos[gid].copy()

# First token falls into the empty column.
set_token(q1, v1, [-0.300, 0, 1.315])

# Park the second token away and disable its contacts.
set_token(q2, v2, [-0.300, 0, 2.0])
m.geom_contype[g2] = 0
m.geom_conaffinity[g2] = 0

mujoco.mj_forward(m, d)

print("\n=== FIRST TOKEN: GRAVITY DROP ===", flush=True)
run(1.5)

bottom_before = position(g1)
print("Bottom token:", np.round(bottom_before, 5))

# Now drop the second token into the occupied column.
set_token(q2, v2, [-0.300, 0, 1.315])
m.geom_contype[g2] = 1
m.geom_conaffinity[g2] = 1

mujoco.mj_forward(m, d)

print("\n=== SECOND TOKEN: STACKING DROP ===", flush=True)

max_pen = 0.0
token_contacts = 0
trace_interval = round(0.1 / m.opt.timestep)

steps = round(2.0 / m.opt.timestep)

for k in range(steps):
    arm.set_q(d, q_pre)
    d.qvel[arm_dofs] = 0
    mujoco.mj_step(m, d)

    for i in range(d.ncon):
        c = d.contact[i]
        if {c.geom1, c.geom2} == {g1, g2}:
            token_contacts += 1
            max_pen = max(max_pen, max(0, -c.dist)*1000)

    if k % trace_interval == 0:
        a = d.geom_xpos[g1].copy()
        b = d.geom_xpos[g2].copy()
        print(
            f"t={k*m.opt.timestep:.2f} "
            f"bottom_z={a[2]:.5f} "
            f"upper_z={b[2]:.5f} "
            f"dz={b[2]-a[2]:.5f}"
        )

bottom = position(g1)
upper = position(g2)

separation = upper[2] - bottom[2]
speed1 = np.linalg.norm(d.qvel[v1:v1+3])
speed2 = np.linalg.norm(d.qvel[v2:v2+3])

print("\n=== FINAL STACKING RESULT ===")
print("Bottom position:", np.round(bottom, 5))
print("Upper position:", np.round(upper, 5))
print("Vertical separation (mm):", round(separation*1000, 3))
print("Bottom speed (m/s):", round(speed1, 6))
print("Upper speed (m/s):", round(speed2, 6))
print("Token-to-token contacts:", token_contacts)
print("Max token-token penetration (mm):", round(max_pen, 3))

stack_ok = (
    token_contacts > 0
    and 0.035 < separation < 0.045
    and abs(bottom[0] + 0.300) < 0.005
    and abs(upper[0] + 0.300) < 0.005
    and speed1 < 0.02
    and speed2 < 0.02
)

print(
    "\nRESULT:",
    "PASS: Two-token stack formed"
    if stack_ok else
    "CHECK: Physical stacking needs adjustment"
)

print("Test model:", OUTPUT)
