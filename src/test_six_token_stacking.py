"""Three physical Connect-4 tokens, stacked sequentially."""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robot_common import Arm

SOURCE = Path("models/connect4_stiff_stacking_test.xml")
OUTPUT = Path("models/connect4_six_token_test.xml")

tree = ET.parse(SOURCE)
root = tree.getroot()

original = next(
    b for b in root.iter("body")
    if b.find("./freejoint[@name='red_token_freejoint']")
    is not None
)

parent = next(
    p for p in root.iter()
    if original in list(p)
)

third = deepcopy(original)

for elem in third.iter():
    if "name" in elem.attrib:
        elem.set("name", elem.get("name") + "_third")

third_geom = third.find(
    ".//geom[@name='red_token_geom_third']"
)

if third_geom is None:
    raise RuntimeError("Third token geometry not found")

third_geom.set("rgba", "0.9 0.1 0.1 1")
parent.append(third)

# Add fourth, fifth and sixth tokens.
for number in (4, 5, 6):
    extra = deepcopy(original)

    suffix = f"_token{number}"
    for elem in extra.iter():
        if "name" in elem.attrib:
            elem.set("name", elem.get("name") + suffix)

    parent.append(extra)


tree.write(OUTPUT, encoding="unicode")

m = mujoco.MjModel.from_xml_path(str(OUTPUT))
m.opt.timestep = 0.0002
m.opt.iterations = 200
m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

d = mujoco.MjData(m)

tokens = []

for suffix in ("", "_second", "_third", "_token4", "_token5", "_token6"):
    joint = m.joint(f"red_token_freejoint{suffix}")
    geom = m.geom(f"red_token_geom{suffix}")

    tokens.append({
        "q": int(joint.qposadr[0]),
        "v": int(joint.dofadr[0]),
        "geom": geom.id,
        "name": suffix or "_first",
    })

orientation = d.qpos[
    tokens[0]["q"]+3:tokens[0]["q"]+7
].copy()

arm = Arm(m)
q_pre = np.load("results/pickup_edge_pregrasp_q.npy")
arm.set_q(d, q_pre)

arm_dofs = [
    int(m.joint(name).dofadr[0])
    for name in (
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    )
]

def set_token(token, pos):
    q = token["q"]
    v = token["v"]

    d.qpos[q:q+3] = pos
    d.qpos[q+3:q+7] = orientation
    d.qvel[v:v+6] = 0.0

def step_for(seconds):
    for _ in range(round(seconds/m.opt.timestep)):
        arm.set_q(d, q_pre)
        d.qvel[arm_dofs] = 0.0
        mujoco.mj_step(m, d)

def report(label):
    mujoco.mj_forward(m, d)

    print(f"\n=== {label} ===")

    positions = [
        d.geom_xpos[t["geom"]].copy()
        for t in tokens
    ]

    for i, (t, pos) in enumerate(zip(tokens, positions), 1):
        speed = np.linalg.norm(
            d.qvel[t["v"]:t["v"]+3]
        )

        print(
            f"Token {i}: "
            f"pos={np.round(pos, 5)}, "
            f"speed={speed:.6f}"
        )

    for i in range(len(tokens)-1):
        dz = (
            positions[i+1][2] -
            positions[i][2]
        ) * 1000

        print(
            f"Separation {i+1}->{i+2}: "
            f"{dz:.3f} mm"
        )

    return positions

# Initialize every token, but activate them one by one.
for t in tokens:
    set_token(t, [-0.3, 0, 2.0])
    m.geom_contype[t["geom"]] = 0
    m.geom_conaffinity[t["geom"]] = 0

for i, t in enumerate(tokens):
    set_token(t, [-0.3, 0, 1.315])

    m.geom_contype[t["geom"]] = 1
    m.geom_conaffinity[t["geom"]] = 1

    mujoco.mj_forward(m, d)

    print(f"\nDropping token {i+1}...", flush=True)
    step_for(2.0)

    report(f"AFTER TOKEN {i+1}")

positions = report("FINAL SIX-TOKEN STACK")

z = [p[2] for p in positions]
separations = [
    (z[i+1]-z[i])*1000
    for i in range(len(tokens)-1)
]

speeds = [
    np.linalg.norm(
        d.qvel[t["v"]:t["v"]+3]
    )
    for t in tokens
]

success = (
    all(35 < dz < 45 for dz in separations)
    and all(v < 0.02 for v in speeds)
)

print(
    "\nRESULT:",
    "PASS: Six physical tokens stacked"
    if success else
    "CHECK: Six-token stacking needs adjustment"
)
print("Test model:", OUTPUT)
