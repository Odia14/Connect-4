
import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(
    "models/ur12e_controlled.xml"
)
data = mujoco.MjData(model)

home = np.array([
    0.0, -1.5708, 1.5708,
    -1.5708, -1.5708, 0.0
])

data.qpos[:6] = home
data.ctrl[:] = home

mujoco.mj_forward(model, data)

target = home.copy()
target[0] += 0.15

print("Initial shoulder:", data.qpos[0])
print("Target shoulder:", target[0])

# Run without opening the viewer.
for step in range(7000):
    t = data.time
    alpha = min(t / 2.0, 1.0)

    data.ctrl[:] = home + alpha * (target - home)
    mujoco.mj_step(model, data)

print("\nFinal shoulder:", data.qpos[0])
print("Tracking error:", abs(data.qpos[0] - target[0]))

print("\nFinal joint positions:")
print(data.qpos[:6])

print("\nActuator forces:")
print(data.actuator_force)
