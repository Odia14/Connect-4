"""Check virtual token clearance during descent."""
import mujoco
import numpy as np
from robot_common import Arm

m = mujoco.MjModel.from_xml_path(
    "models/connect4_ur10e_functional_board_v3.xml"
)
d = mujoco.MjData(m)
arm = Arm(m)

q_pick = np.load("results/pickup_edge_grasp_q.npy")
q_hover = np.load("results/column4_aligned_hover_q.npy")
q_release = np.load("results/column4_release_candidate_q.npy")

sid = m.site("grasp_site").id
gid = m.geom("red_token_geom").id
joint = m.joint("red_token_freejoint")
qa = int(joint.qposadr[0])
va = int(joint.dofadr[0])
bid = int(joint.bodyid[0])

arm.set_q(d, q_pick)
mujoco.mj_forward(m, d)

R0 = d.site_xmat[sid].reshape(3,3).copy()
p0 = d.site_xpos[sid].copy()
token_p0 = d.xpos[bid].copy()
token_R0 = d.xmat[bid].reshape(3,3).copy()

relative_p = R0.T @ (token_p0-p0)
relative_R = R0.T @ token_R0

hits = {}
release_position = None
release_normal = None

for alpha in np.linspace(0,1,301):
    q = (1-alpha)*q_hover + alpha*q_release
    arm.set_q(d,q)
    mujoco.mj_forward(m,d)

    R = d.site_xmat[sid].reshape(3,3)
    p = d.site_xpos[sid]

    d.qpos[qa:qa+3] = p + R @ relative_p

    quat = np.zeros(4)
    mujoco.mju_mat2Quat(
        quat,(R @ relative_R).reshape(9)
    )
    d.qpos[qa+3:qa+7] = quat
    d.qvel[va:va+6] = 0

    mujoco.mj_forward(m,d)

    if alpha == 1:
        release_position = d.geom_xpos[gid].copy()
        release_normal = d.geom_xmat[gid].reshape(3,3)[:,2].copy()

    for i in range(d.ncon):
        c = d.contact[i]

        if gid not in (c.geom1,c.geom2):
            continue

        other = c.geom2 if c.geom1 == gid else c.geom1
        body = m.body(int(m.geom_bodyid[other])).name

        if body != "connect4_board":
            continue

        if c.dist < -1e-5:
            name = m.geom(other).name
            hits[name] = max(hits.get(name,0),-c.dist*1000)

print("\n=== TOKEN DESCENT VALIDATION ===")
print("Release token position:",
      np.round(release_position,5))
print("Release token normal:",
      np.round(release_normal,5))
print("Board penetrations (mm):",hits)

if not hits:
    print("PASS: No detected token-board penetrations.")
else:
    print("CHECK: Token intersects the board.")
