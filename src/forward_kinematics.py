
import mujoco
import numpy as np

MODEL_PATH = (
    "/home/odia/robot_connect4/mujoco_menagerie/"
    "universal_robots_ur10e/scene.xml"
)

# Load robot model
model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

# Initialize robot at home configuration
if model.nkey > 0:
    mujoco.mj_resetDataKeyframe(model, data, 0)
else:
    mujoco.mj_resetData(model, data)

mujoco.mj_forward(model, data)

# Identify end-effector site
site_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_SITE,
    "attachment_site"
)

# Read initial end-effector position
initial_position = data.site_xpos[site_id].copy()
initial_rotation = data.site_xmat[site_id].reshape(3, 3).copy()

print("=== INITIAL END-EFFECTOR POSE ===")
print("Position (meters):", initial_position)
print("Rotation matrix:\n", initial_rotation)

# Change shoulder-pan joint angle by 0.15 radians
joint_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    "shoulder_pan_joint"
)

qpos_index = model.jnt_qposadr[joint_id]
data.qpos[qpos_index] += 0.15

# Recompute forward kinematics after changing joint position
mujoco.mj_forward(model, data)

new_position = data.site_xpos[site_id].copy()
new_rotation = data.site_xmat[site_id].reshape(3, 3).copy()

print("\n=== NEW END-EFFECTOR POSE ===")
print("Position (meters):", new_position)
print("Rotation matrix:\n", new_rotation)

print("\n=== POSITION CHANGE ===")
print("Delta XYZ (meters):", new_position - initial_position)
print(
    "Displacement magnitude (meters):",
    np.linalg.norm(new_position - initial_position)
)
