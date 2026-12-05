"""Generate candidate aligned hover/release poses for 7 columns.

Kinematic validation only. Does not execute robot motion.
"""
from pathlib import Path
import mujoco
import numpy as np

from robot_common import Arm
from run_columns import load_poses

MODEL = "models/connect4_ur10e_final_board.xml"
m = mujoco.MjModel.from_xml_path(MODEL)
d = mujoco.MjData(m)
arm = Arm(m)

poses = load_poses("results/reach_sweep.csv")

sid = m.site("grasp_site").id
gid = m.geom("red_token_geom").id
token_joint = m.joint("red_token_freejoint")
qa = int(token_joint.qposadr[0])
va = int(token_joint.dofadr[0])
bid = int(token_joint.bodyid[0])

names = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

dofs = [int(m.joint(n).dofadr[0]) for n in names]

# Calibrate rigid attachment at pickup.
q_pick = np.load("results/pickup_edge_grasp_q.npy")
arm.set_q(d, q_pick)
mujoco.mj_forward(m, d)

R_pick = d.site_xmat[sid].reshape(3, 3).copy()
p_pick = d.site_xpos[sid].copy()
rel_p = R_pick.T @ (d.xpos[bid] - p_pick)
rel_R = (
    R_pick.T @ d.xmat[bid].reshape(3, 3)
)

def set_attached(q):
    arm.set_q(d, q)
    mujoco.mj_forward(m, d)

    R = d.site_xmat[sid].reshape(3, 3).copy()
    p = d.site_xpos[sid].copy()

    body_R = R @ rel_R
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, body_R.reshape(9))

    d.qpos[qa:qa+3] = p + R @ rel_p
    d.qpos[qa+3:qa+7] = quat
    d.qvel[va:va+6] = 0
    mujoco.mj_forward(m, d)

    return d.geom_xpos[gid].copy(), \
           d.geom_xmat[gid].reshape(3, 3)[:, 2].copy()

def collision_check(q_start, q_end):
    worst = {}
    for a in np.linspace(0, 1, 201):
        q = (1-a)*q_start + a*q_end
        set_attached(q)

        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= -1e-5:
                continue

            g1 = m.geom(c.geom1).name or "unnamed"
            g2 = m.geom(c.geom2).name or "unnamed"

            # Check board collisions, including carried token.
            b1 = m.body(int(m.geom_bodyid[c.geom1])).name
            b2 = m.body(int(m.geom_bodyid[c.geom2])).name
            if "connect4_board" not in (b1, b2):
                continue

            key = tuple(sorted((g1, g2)))
            worst[key] = max(
                worst.get(key, 0.0),
                -c.dist*1000
            )
    return worst

def solve_release(q_start, site_target):
    arm.set_q(d, q_start)
    mujoco.mj_forward(m, d)

    R_target = d.site_xmat[sid].reshape(3, 3).copy()
    q = q_start.copy()

    for iteration in range(500):
        arm.set_q(d, q)
        mujoco.mj_forward(m, d)

        p = d.site_xpos[sid].copy()
        R = d.site_xmat[sid].reshape(3, 3).copy()

        ep = site_target - p
        Re = R_target @ R.T
        er = 0.5*np.array([
            Re[2,1]-Re[1,2],
            Re[0,2]-Re[2,0],
            Re[1,0]-Re[0,1],
        ])

        if np.linalg.norm(ep) < 0.0005 \
           and np.linalg.norm(er) < np.radians(1):
            break

        Jp = np.zeros((3, m.nv))
        Jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, Jp, Jr, sid)

        J = np.vstack([
            Jp[:, dofs],
            0.5 * Jr[:, dofs]
        ])
        e = np.hstack([ep, 0.5*er])

        dq = J.T @ np.linalg.solve(
            J @ J.T + 0.03**2*np.eye(6), e
        )

        q = np.clip(
            q + np.clip(dq, -0.05, 0.05),
            arm.lo, arm.hi
        )

    arm.set_q(d, q)
    mujoco.mj_forward(m, d)

    pos_error = np.linalg.norm(
        site_target - d.site_xpos[sid]
    )

    R = d.site_xmat[sid].reshape(3, 3)
    R_delta = R_target.T @ R
    angle = np.degrees(np.arccos(
        np.clip((np.trace(R_delta)-1)/2, -1, 1)
    ))
    return q, pos_error, angle

Path("results").mkdir(exist_ok=True)

print("=== ALL-COLUMN RELEASE CANDIDATES ===")

for col in range(1, 8):
    q_hover = poses[(col, "hover")].copy()

    # Same wrist branch used for working column 4.
    q_aligned = q_hover.copy()
    q_aligned[5] += np.radians(75)

    if np.any(q_aligned < arm.lo) \
       or np.any(q_aligned > arm.hi):
        print(f"Column {col}: joint-limit failure")
        continue

    token_hover, normal_hover = set_attached(q_aligned)

    desired = np.array([
        -0.435 + (col-1)*0.045,
        0.0,
        1.315
    ])

    R = d.site_xmat[sid].reshape(3, 3).copy()
    offset = R @ rel_p
    site_target = desired - offset

    q_release, error, rotation = solve_release(
        q_aligned, site_target
    )

    token_release, normal_release = set_attached(q_release)

    align_error = np.degrees(np.arccos(
        np.clip(abs(normal_release[1]), 0, 1)
    ))

    xy_error = np.linalg.norm(
        token_release[:2]-desired[:2]
    )*1000

    # Check wrist alignment and descent separately.
    hits_align = collision_check(q_hover, q_aligned)
    hits_descent = collision_check(q_aligned, q_release)

    print(f"\nCOLUMN {col}")
    print("Release token:", np.round(token_release, 4))
    print("Position error (mm):", round(error*1000, 3))
    print("Orientation drift (deg):", round(rotation, 3))
    print("Token alignment (deg):", round(align_error, 3))
    print("Token XY error (mm):", round(xy_error, 3))
    print("Wrist-path board collisions:", hits_align)
    print("Descent board collisions:", hits_descent)

    passed = (
        error < 0.001
        and rotation < 3
        and align_error < 3
        and xy_error < 1
        and not hits_align
        and not hits_descent
    )

    if passed:
        np.save(
            f"results/column{col}_aligned_hover_q.npy",
            q_aligned
        )
        np.save(
            f"results/column{col}_release_q.npy",
            q_release
        )
        print("PASS: Candidate configurations saved.")
    else:
        print("CHECK: Candidate not approved.")

print("\nAll-column survey complete.")
