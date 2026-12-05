"""Survey token orientation at all seven board hover poses."""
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

sid = m.site("grasp_site").id
gid = m.geom("red_token_geom").id

q_pick = np.load("results/pickup_edge_grasp_q.npy")

arm.set_q(d, q_pick)
mujoco.mj_forward(m, d)

R_pick = d.site_xmat[sid].reshape(3,3).copy()
p_pick = d.site_xpos[sid].copy()
p_token = d.geom_xpos[gid].copy()
R_token = d.geom_xmat[gid].reshape(3,3).copy()

rel_pos = R_pick.T @ (p_token - p_pick)
rel_rot = R_pick.T @ R_token

print("=== SEVEN-COLUMN ALIGNMENT SURVEY ===")

for col in range(1,8):
    q_hover = poses[(col, "hover")]

    best = None

    for angle in np.arange(-180,181,5):
        q = q_hover.copy()
        q[5] += np.radians(angle)

        if np.any(q < arm.lo) or np.any(q > arm.hi):
            continue

        arm.set_q(d,q)
        mujoco.mj_forward(m,d)

        R = d.site_xmat[sid].reshape(3,3)
        p = d.site_xpos[sid]

        token = p + R @ rel_pos
        normal = (R @ rel_rot)[:,2]

        alignment_error = np.degrees(np.arccos(
            np.clip(abs(normal[1]),0,1)
        ))

        target_x = -0.435 + (col-1)*0.045
        xy_error = np.linalg.norm(
            token[:2]-[target_x,0]
        )

        score = alignment_error + 100*xy_error

        if best is None or score < best["score"]:
            best = {
                "score":score,
                "angle":angle,
                "alignment":alignment_error,
                "xy":xy_error,
                "token":token.copy(),
                "q":q.copy(),
            }

    if best is None:
        print(f"Column {col}: No valid wrist candidate")
        continue

    print(
        f"Column {col}: "
        f"wrist={best['angle']:+4d} deg | "
        f"alignment={best['alignment']:.2f} deg | "
        f"XY error={best['xy']*1000:.2f} mm | "
        f"token={np.round(best['token'],4)}"
    )

print("\nSurvey complete. No poses saved.")
