"""Validate two physical game tokens in the persistent board."""

import mujoco
import numpy as np

from robot_common import Arm

MODEL = "models/connect4_ur10e_physical_game.xml"

m = mujoco.MjModel.from_xml_path(MODEL)
m.opt.timestep = 0.0002
m.opt.iterations = 200
m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

d = mujoco.MjData(m)

# All tokens were compiled with collision capability.
# Disable inactive pieces at runtime, before simulation.
for index in range(42):
    gid = m.geom(f"red_token_geom_piece{index:02d}").id
    m.geom_contype[gid] = 0
    m.geom_conaffinity[gid] = 0

print("Initialized 42 inactive tokens.")

# Hold the robot at its validated pre-grasp configuration.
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

# Prevent the original pickup token from interfering.
pickup = m.geom("red_token_geom")
pickup.contype = 0
pickup.conaffinity = 0
pickup.rgba[3] = 0

tokens = []

for i in (0, 1):
    suffix = f"_piece{i:02d}"
    joint = m.joint("red_token_freejoint" + suffix)
    geom = m.geom("red_token_geom" + suffix)

    tokens.append({
        "q": int(joint.qposadr[0]),
        "v": int(joint.dofadr[0]),
        "geom": geom.id,
    })

orientation = d.qpos[
    tokens[0]["q"]+3:tokens[0]["q"]+7
].copy()

def step_sim(seconds):
    n = round(seconds / m.opt.timestep)

    for _ in range(n):
        # Keep the robot stationary during this physics test.
        arm.set_q(d, q_pre)
        d.qvel[arm_dofs] = 0
        mujoco.mj_step(m, d)

        if _ % max(1, round(0.1/m.opt.timestep)) == 0:
            active = [
                i for i in range(d.ncon)
                if any(
                    token["geom"] in (
                        d.contact[i].geom1,
                        d.contact[i].geom2
                    )
                    for token in tokens
                )
            ]

            print(
                f"TRACE t={_*m.opt.timestep:.2f} "
                f"contacts={len(active)} "
                f"z0={d.geom_xpos[tokens[0]['geom']][2]:.4f}",
                flush=True
            )

def position(gid):
    mujoco.mj_forward(m, d)
    return d.geom_xpos[gid].copy()

def activate(token, color):
    q = token["q"]
    v = token["v"]
    gid = token["geom"]

    # Spawn above the center of column 4.
    d.qpos[q:q+3] = [-0.300, 0.0, 1.315]
    d.qpos[q+3:q+7] = orientation
    d.qvel[v:v+6] = 0.0

    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1
    m.geom_rgba[gid] = color

    # Disable gravity compensation for this token.
    body_id = int(m.geom_bodyid[gid])
    m.body_gravcomp[body_id] = 0

    mujoco.mj_forward(m, d)

    print(
        "ACTIVATE:",
        m.geom(gid).name,
        "contype=", m.geom_contype[gid],
        "conaffinity=", m.geom_conaffinity[gid],
        "gravcomp=", m.body_gravcomp[body_id],
        "position=", np.round(d.geom_xpos[gid], 5)
    )

print("\n=== PHYSICAL GAME TOKEN TEST ===")

activate(tokens[0], [0.9, 0.1, 0.1, 1])
step_sim(2.0)

print("Token 1 settled:", np.round(position(tokens[0]["geom"]), 5))

activate(tokens[1], [1.0, 0.85, 0.0, 1])
step_sim(2.0)

p1 = position(tokens[0]["geom"])
p2 = position(tokens[1]["geom"])

v1 = np.linalg.norm(
    d.qvel[tokens[0]["v"]:tokens[0]["v"]+3]
)
v2 = np.linalg.norm(
    d.qvel[tokens[1]["v"]:tokens[1]["v"]+3]
)

separation = (p2[2]-p1[2])*1000

print("\n=== TWO-TOKEN GAME MODEL RESULT ===")
print("Bottom token:", np.round(p1, 5))
print("Upper token:", np.round(p2, 5))
print("Vertical separation:", round(separation, 3), "mm")
print("Bottom speed:", round(v1, 6), "m/s")
print("Upper speed:", round(v2, 6), "m/s")

success = (
    35 < separation < 45
    and abs(p1[0]+0.300) < 0.005
    and abs(p2[0]+0.300) < 0.005
    and v1 < 0.02
    and v2 < 0.02
)

print(
    "\nRESULT:",
    "PASS: Physical game-token stacking works"
    if success else
    "CHECK: Physical token activation needs adjustment"
)
