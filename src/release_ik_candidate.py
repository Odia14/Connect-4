"""Find and validate a candidate column-4 release pose."""
import mujoco
import numpy as np
from robot_common import Arm

m = mujoco.MjModel.from_xml_path(
    "models/connect4_ur10e_functional_board_v3.xml"
)
d = mujoco.MjData(m)
arm = Arm(m)

q0 = np.load("results/column4_aligned_hover_q.npy")
sid = m.site("grasp_site").id
target = np.array([-0.30006, 0.00082, 1.33323])

joint_names = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
dof_indices = [
    int(m.joint(name).dofadr[0])
    for name in joint_names
]

q = q0.copy()
lam = 0.03
rot_weight = 0.5

arm.set_q(d, q0)
mujoco.mj_forward(m, d)
R_target = d.site_xmat[sid].reshape(3, 3).copy()

for iteration in range(500):
    arm.set_q(d, q)
    mujoco.mj_forward(m, d)

    p_now = d.site_xpos[sid].copy()
    R_now = d.site_xmat[sid].reshape(3, 3).copy()

    pos_error = target - p_now

    # Rotation error expressed in world coordinates.
    R_err = R_target @ R_now.T
    rotation_error = 0.5 * np.array([
        R_err[2,1] - R_err[1,2],
        R_err[0,2] - R_err[2,0],
        R_err[1,0] - R_err[0,1],
    ])

    if (
        np.linalg.norm(pos_error) < 0.0005
        and np.linalg.norm(rotation_error) < np.radians(1)
    ):
        break

    Jp = np.zeros((3, m.nv))
    Jr = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, Jp, Jr, sid)

    J = np.vstack([
        Jp[:, dof_indices],
        rot_weight * Jr[:, dof_indices]
    ])

    e = np.hstack([
        pos_error,
        rot_weight * rotation_error
    ])

    dq = J.T @ np.linalg.solve(
        J @ J.T + lam**2 * np.eye(6), e
    )

    q = np.clip(
        q + np.clip(dq, -0.05, 0.05),
        arm.lo,
        arm.hi
    )

arm.set_q(d, q)
mujoco.mj_forward(m, d)

achieved = d.site_xpos[sid].copy()
pos_error = np.linalg.norm(target - achieved)

R_final = d.site_xmat[sid].reshape(3, 3).copy()

arm.set_q(d, q0)
mujoco.mj_forward(m, d)
R_initial = d.site_xmat[sid].reshape(3, 3).copy()

R_delta = R_initial.T @ R_final
angle = np.degrees(np.arccos(
    np.clip((np.trace(R_delta) - 1)/2, -1, 1)
))

hits = {}

for alpha in np.linspace(0, 1, 301):
    qi = (1-alpha)*q0 + alpha*q
    arm.set_q(d, qi)
    mujoco.mj_forward(m, d)

    for i in range(d.ncon):
        c = d.contact[i]
        if c.dist < -1e-5:
            a = m.body(int(m.geom_bodyid[c.geom1])).name
            b = m.body(int(m.geom_bodyid[c.geom2])).name
            pair = tuple(sorted((a, b)))
            hits[pair] = max(
                hits.get(pair, 0), -c.dist*1000
            )

print("\n=== RELEASE IK RESULT ===")
print("Iterations:", iteration + 1)
print("Target:", target)
print("Achieved:", np.round(achieved, 5))
print("Position error (mm):", round(pos_error*1000, 3))
print("Orientation change (deg):", round(angle, 3))
print("Joint angles (deg):", np.round(np.degrees(q), 2))
print("Penetrating contacts:", hits)

if pos_error < 0.001 and angle < 3 and not hits:
    np.save("results/column4_release_candidate_q.npy", q)
    print("\nPASS: Release candidate saved.")
else:
    print("\nCHECK: Release candidate needs refinement.")
