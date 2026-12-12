
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

MODEL_PATH = (
    str(Path(__file__).resolve().parent.parent / "models") + "/"
    "ur12e_controlled.xml"
)

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

# Start from a defined joint configuration.
home = np.array([
    0.0,
    -1.5708,
    1.5708,
    -1.5708,
    -1.5708,
    0.0
])

joint_names = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint"
]

joint_indices = [
    model.jnt_qposadr[
        mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, name
        )
    ]
    for name in joint_names
]

for i, idx in enumerate(joint_indices):
    data.qpos[idx] = home[i]

data.ctrl[:] = home
mujoco.mj_forward(model, data)

target = home.copy()
target[0] += 0.15

print("Initial shoulder target:", home[0])
print("Final shoulder target:", target[0])

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running() and data.time < 7.0:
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

print("\nFinal joint positions:")
for name, idx in zip(joint_names, joint_indices):
    print(f"{name}: {data.qpos[idx]:.4f} rad")

print(
    "\nShoulder tracking error:",
    abs(data.qpos[joint_indices[0]] - target[0]),
    "rad"
)
