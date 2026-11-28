
import time
import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = "models/ur12e_controlled.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)

home = np.array([
    0.0, -1.5708, 1.5708,
    -1.5708, -1.5708, 0.0
])

# Apply the settings from our successful diagnostic.
model.body_gravcomp[1:] = 1.0
model.dof_damping[:] = 20.0

# Identify the problematic contact at home.
data = mujoco.MjData(model)
data.qpos[:6] = home
data.ctrl[:] = home
mujoco.mj_forward(model, data)

affected_geoms = set()

for i in range(data.ncon):
    contact = data.contact[i]

    for geom_id in (contact.geom1, contact.geom2):
        body_id = model.geom_bodyid[geom_id]
        body_name = model.body(body_id).name

        if body_name == "shoulder_link":
            affected_geoms.add(geom_id)

# Disable only the identified geometry for this test.
for geom_id in affected_geoms:
    model.geom_contype[geom_id] = 0
    model.geom_conaffinity[geom_id] = 0

print("Disabled geometries:", sorted(affected_geoms))

# Reset simulation.
data = mujoco.MjData(model)
data.qpos[:6] = home
data.ctrl[:] = home
mujoco.mj_forward(model, data)

target = home.copy()
target[0] += 0.15

print("Initial shoulder angle:", home[0])
print("Target shoulder angle:", target[0])

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running() and data.time < 6.0:
        start = time.time()

        alpha = min(data.time / 2.0, 1.0)
        data.ctrl[:] = home + alpha * (target - home)

        mujoco.mj_step(model, data)
        viewer.sync()

        remaining = model.opt.timestep - (
            time.time() - start
        )

        if remaining > 0:
            time.sleep(remaining)

print("\n=== FINAL RESULTS ===")
print("Shoulder target:", target[0])
print("Actual shoulder:", data.qpos[0])
print("Tracking error:", abs(data.qpos[0] - target[0]))
print("Joint positions:", np.round(data.qpos[:6], 4))
print("Joint velocities:", np.round(data.qvel[:6], 4))
