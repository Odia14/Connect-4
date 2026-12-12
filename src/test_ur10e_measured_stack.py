import numpy as np
import mujoco

PATH = "models/connect4_ur10e_real_aligned.xml"
m = mujoco.MjModel.from_xml_path(PATH)
d = mujoco.MjData(m)

names = [
    "red_token_geom_piece00",
    "red_token_geom_piece01",
]

# Disable unused pool-token contacts.
for i in range(m.ngeom):
    name = m.geom(i).name or ""
    if name.startswith("red_token_geom_piece"):
        m.geom_contype[i] = 0
        m.geom_conaffinity[i] = 0

tokens = []

for name in names:
    gid = m.geom(name).id
    bid = int(m.geom_bodyid[gid])
    jid = int(m.body_jntadr[bid])

    assert jid >= 0, f"{name} has no joint"
    assert m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE

    adr = int(m.jnt_qposadr[jid])
    vadr = int(m.jnt_dofadr[jid])

    # Enable gravity and contacts for released tokens.
    m.body_gravcomp[bid] = 0.0
    m.geom_contype[gid] = 1
    m.geom_conaffinity[gid] = 1

    tokens.append((name, gid, adr, vadr))

board_id = m.body("connect4_board").id
mujoco.mj_forward(m, d)

center = d.xpos[board_id].copy()
top = center[2] + 0.106

# Center column: x = board center, y = board midplane.
# Drop sequentially rather than inserting overlapping tokens.
def put(token, z):
    _, _, adr, vadr = token
    d.qpos[adr:adr+3] = [center[0], center[1], z]
    d.qvel[vadr:vadr+6] = 0

# Keep unused tokens at their original noncontact state.
# Move the selected tokens into the test column.
put(tokens[0], top + 0.045)
put(tokens[1], top + 0.18)

# Temporarily park the second token without contacts.
gid2 = tokens[1][1]
m.geom_contype[gid2] = 0
m.geom_conaffinity[gid2] = 0

mujoco.mj_forward(m, d)

def advance(seconds):
    for _ in range(round(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)

advance(1.2)

first_z = float(d.geom_xpos[tokens[0][1], 2])

# Activate and release the second token.
m.geom_contype[gid2] = 1
m.geom_conaffinity[gid2] = 1
put(tokens[1], top + 0.08)
mujoco.mj_forward(m, d)
advance(1.2)

print("\n=== MEASURED BOARD STACK TEST ===")
print("Model:", PATH)
print("Simulation timestep:", m.opt.timestep)
print("First token Z after initial settling:", round(first_z, 5))

for name, gid, adr, vadr in tokens:
    pos = d.geom_xpos[gid]
    vel = d.qvel[vadr:vadr+6]
    normal = d.geom_xmat[gid].reshape(3, 3)[:, 2]
    print(
        name,
        "position:", np.round(pos, 5),
        "speed:", round(float(np.linalg.norm(vel)), 5),
        "axis:", np.round(normal, 3)
    )

z1 = float(d.geom_xpos[tokens[0][1], 2])
z2 = float(d.geom_xpos[tokens[1][1], 2])

print("Final center separation (mm):",
      round(abs(z2-z1)*1000, 3))
print("Nominal chip diameter (mm): 30.32")
print("Measured row pitch (mm): 33.0")
print("Final token heights above tabletop (m):",
      round(z1-0.750, 4), round(z2-0.750, 4))
