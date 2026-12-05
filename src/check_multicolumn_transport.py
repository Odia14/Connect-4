"""Check transport paths to candidate column hover poses."""
import mujoco
import numpy as np

from robot_common import Arm
from run_columns import load_poses

m = mujoco.MjModel.from_xml_path(
    "models/connect4_ur10e_final_board.xml"
)
d = mujoco.MjData(m)
arm = Arm(m)

poses = load_poses("results/reach_sweep.csv")

q_pick = np.load("results/pickup_edge_grasp_q.npy")
q_pre = np.load("results/pickup_edge_pregrasp_q.npy")
q_via = np.load("results/transport_waypoint_q.npy")

sid = m.site("grasp_site").id
joint = m.joint("red_token_freejoint")
qa = int(joint.qposadr[0])
va = int(joint.dofadr[0])
bid = int(joint.bodyid[0])

arm.set_q(d, q_pick)
mujoco.mj_forward(m, d)

R0 = d.site_xmat[sid].reshape(3,3).copy()
p0 = d.site_xpos[sid].copy()
rel_p = R0.T @ (d.xpos[bid]-p0)
rel_R = R0.T @ d.xmat[bid].reshape(3,3)

def set_attached(q):
    arm.set_q(d, q)
    mujoco.mj_forward(m, d)

    R = d.site_xmat[sid].reshape(3,3)
    p = d.site_xpos[sid]

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(
        quat, (R @ rel_R).reshape(9)
    )

    d.qpos[qa:qa+3] = p + R @ rel_p
    d.qpos[qa+3:qa+7] = quat
    d.qvel[va:va+6] = 0
    mujoco.mj_forward(m, d)

def check(q0,q1):
    worst = {}

    for a in np.linspace(0,1,301):
        set_attached((1-a)*q0+a*q1)

        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= -1e-5:
                continue

            g1 = m.geom(c.geom1).name or "unnamed"
            g2 = m.geom(c.geom2).name or "unnamed"

            # Ignore token/finger contact due to idealized attachment.
            names = {g1,g2}
            if (
                "red_token_geom" in names
                and any("hande_" in n for n in names)
            ):
                continue

            # Exclude resting token-holder contact if present.
            if (
                "red_token_geom" in names
                and any("holder" in n for n in names)
            ):
                continue

            pair = tuple(sorted((g1,g2)))
            worst[pair] = max(
                worst.get(pair,0),-c.dist*1000
            )

    return worst

print("=== MULTICOLUMN TRANSPORT VALIDATION ===")

first_leg = check(q_pre, q_via)
print("Pickup -> waypoint:", first_leg)

for col in range(1,8):
    aligned_file = f"results/column{col}_aligned_hover_q.npy"

    if col == 4:
        q_aligned = np.load(
            "results/column4_aligned_hover_q.npy"
        )
    else:
        try:
            q_aligned = np.load(aligned_file)
        except FileNotFoundError:
            print(f"Column {col}: aligned pose missing")
            continue

    q_hover = poses[(col,"hover")]

    second_leg = check(q_via,q_hover)
    third_leg = check(q_hover,q_aligned)

    ok = not first_leg and not second_leg and not third_leg

    print(f"\nColumn {col}")
    print("Waypoint -> hover:", second_leg)
    print("Hover -> aligned:", third_leg)
    print("Result:", "CLEAR" if ok else "COLLISION")

print("\nValidation complete.")
