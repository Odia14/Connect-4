
import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(
    "models/ur12e_controlled.xml"
)

home = np.array([
    0.0, -1.5708, 1.5708,
    -1.5708, -1.5708, 0.0
])

data = mujoco.MjData(model)
data.qpos[:6] = home
data.ctrl[:] = home
mujoco.mj_forward(model, data)

# Identify and temporarily disable the specific
# shoulder-world collision geometry pairs.
affected_geoms = set()

for i in range(data.ncon):
    contact = data.contact[i]
    g1, g2 = contact.geom1, contact.geom2

    b1 = model.body(model.geom_bodyid[g1]).name
    b2 = model.body(model.geom_bodyid[g2]).name

    if {b1, b2} == {"world", "shoulder_link"}:
        # Disable the shoulder-side geometry for this test.
        shoulder_geom = (
            g1 if b1 == "shoulder_link" else g2
        )
        affected_geoms.add(shoulder_geom)

for geom_id in affected_geoms:
    model.geom_contype[geom_id] = 0
    model.geom_conaffinity[geom_id] = 0

print("Temporarily disabled geoms:", sorted(affected_geoms))

# Gravity compensation for the robot bodies.
model.body_gravcomp[1:] = 1.0

# Add joint damping.
model.dof_damping[:] = 20.0

# Reset simulation with the modified settings.
data = mujoco.MjData(model)
data.qpos[:6] = home
data.ctrl[:] = home
mujoco.mj_forward(model, data)

target = home.copy()
target[0] = 0.15

# Simulate four seconds.
steps = round(4.0 / model.opt.timestep)

for _ in range(steps):
    alpha = min(data.time / 2.0, 1.0)
    data.ctrl[:] = home + alpha * (target - home)
    mujoco.mj_step(model, data)

print("\n=== MODIFIED MOTION TEST ===")
print("Shoulder target:", target[0])
print("Actual shoulder:", data.qpos[0])
print("Tracking error:", abs(data.qpos[0] - target[0]))
print("Final joint positions:", np.round(data.qpos[:6], 4))
print("Final joint velocities:", np.round(data.qvel[:6], 4))
print("Final contact count:", data.ncon)

