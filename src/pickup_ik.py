
"""Solve the UR10e's first pre-grasp pose using full 6D IK."""

import numpy as np
import mujoco

from robot_common import HOME, Arm

MODEL = "models/connect4_ur10e_holder_physics.xml"

m = mujoco.MjModel.from_xml_path(MODEL)
d = mujoco.MjData(m)
arm = Arm(m)

sid = m.site("grasp_site").id

arm.set_q(d, HOME)
mujoco.mj_forward(m, d)

# Desired pre-grasp position.
token = d.geom("red_token_geom").xpos.copy()
target = token + np.array([0.0, 0.0, 0.10])

# Rotate the HOME gripper frame 90 degrees around world Z.
R_home = d.site_xmat[sid].reshape(3, 3).copy()

# Edge grip: preserve the HOME gripper orientation.
# Fingers close along world X, across the token diameter.
# Gripper remains pointing downward.
R_target = R_home.copy()


jacp = np.zeros((3, m.nv))
jacr = np.zeros((3, m.nv))

def orientation_error(current, desired):
    # World-frame rotation error for Jacobian-based IK.
    return 0.5 * (
        np.cross(current[:, 0], desired[:, 0]) +
        np.cross(current[:, 1], desired[:, 1]) +
        np.cross(current[:, 2], desired[:, 2])
    )

def solve(q_start):
    q = q_start.copy()

    for iteration in range(1000):
        arm.set_q(d, q)
        mujoco.mj_forward(m, d)

        position = d.site_xpos[sid]
        rotation = d.site_xmat[sid].reshape(3, 3)

        ep = target - position
        er = orientation_error(rotation, R_target)

        if np.linalg.norm(ep) < 0.001 and np.linalg.norm(er) < 0.01:
            return q, True

        mujoco.mj_jacSite(m, d, jacp, jacr, sid)

        J = np.vstack([
            jacp[:, arm.vidx],
            jacr[:, arm.vidx]
        ])

        error = np.concatenate([ep, er])

        damping = 0.05
        dq = J.T @ np.linalg.solve(
            J @ J.T + damping**2 * np.eye(6),
            error
        )

        # Limit the joint change per iteration.
        dq = np.clip(dq, -0.15, 0.15)

        q = np.clip(q + dq, arm.lo, arm.hi)

    return q, False

# Try HOME and multiple alternative initial configurations.
rng = np.random.default_rng(42)
seeds = [HOME.copy()]

for pan in [-np.pi, -np.pi/2, 0, np.pi/2, np.pi]:
    q = HOME.copy()
    q[0] = pan
    seeds.append(q)

for _ in range(30):
    seeds.append(np.clip(
        HOME + rng.normal(0, 0.8, 6),
        arm.lo,
        arm.hi
    ))

solutions = []

for seed in seeds:
    q, success = solve(seed)
    if not success:
        continue

    arm.set_q(d, q)
    mujoco.mj_forward(m, d)

    # Do not accept a pose with unwanted contacts.
    if d.ncon > 0:
        continue

    solutions.append(q)

if not solutions:
    print("NO COLLISION-FREE PRE-GRASP SOLUTION FOUND")
    raise SystemExit(1)

# Prefer a solution near HOME.
best = min(
    solutions,
    key=lambda q: np.linalg.norm(q - HOME)
)

arm.set_q(d, best)
mujoco.mj_forward(m, d)

pos_error = np.linalg.norm(
    target - d.site_xpos[sid]
)

print("\n=== PICKUP IK RESULT ===")
print("Target:", np.round(target, 4))
print("Achieved:", np.round(d.site_xpos[sid], 4))
print("Position error (mm):", pos_error * 1000)
print("Joint angles (deg):", np.round(np.degrees(best), 2))
print("Contacts:", d.ncon)
print("PASS: Collision-free pre-grasp IK solution found.")


np.save("results/pickup_edge_pregrasp_q.npy", best)
print("Saved: results/pickup_edge_pregrasp_q.npy")

