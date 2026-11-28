
import time
import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = (
    "/home/odia/robot_connect4/mujoco_menagerie/"
    "universal_robots_ur10e/scene.xml"
)

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

# Initialize the robot at its home configuration.
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)
else:
    mujoco.mj_resetData(model, data)

mujoco.mj_forward(model, data)

# Save the initial actuator targets.
initial_ctrl = data.ctrl.copy()
target_ctrl = initial_ctrl.copy()

# Command a small shoulder-pan movement.
target_ctrl[0] += 0.15

# Respect actuator control limits.
if model.actuator_ctrllimited[0]:
    low, high = model.actuator_ctrlrange[0]
    target_ctrl[0] = np.clip(target_ctrl[0], low, high)

print("Initial target:", initial_ctrl[0])
print("New target:", target_ctrl[0])

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running() and data.time < 7.0:
        start = time.time()

        # Smoothly change position target over two seconds.
        progress = min(data.time / 2.0, 1.0)
        data.ctrl[:] = (
            initial_ctrl
            + progress * (target_ctrl - initial_ctrl)
        )

        mujoco.mj_step(model, data)
        viewer.sync()

        elapsed = time.time() - start
        sleep_time = model.opt.timestep - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)

print("Simulation complete.")
print("Final joint positions:", data.qpos)
