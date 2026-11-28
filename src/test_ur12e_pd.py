
import mujoco
import numpy as np

# ==========================================
# UR12e PD CONTROL TEST
# ==========================================

MODEL_PATH = "models/ur12e_pd.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)

# Use a smaller timestep and implicit integrator.
model.opt.timestep = 0.0005
model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

data = mujoco.MjData(model)

# ==========================================
# JOINT CONFIGURATION
# ==========================================

joint_names = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

joint_ids = [
    mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name
    )
    for name in joint_names
]

qidx = np.array([
    model.jnt_qposadr[j] for j in joint_ids
])

vidx = np.array([
    model.jnt_dofadr[j] for j in joint_ids
])

# Initial robot configuration (radians).
home = np.array([
    0.0,
    -1.5708,
    1.5708,
    -1.5708,
    -1.5708,
    0.0
])

# Target: move shoulder pan by 0.15 rad.
target = home.copy()
target[0] = 0.15

# ==========================================
# PD CONTROLLER SETTINGS
# ==========================================

# Conservative initial gains.
# These are experimental values.
Kp = np.array([
    100.0,
    140.0,
    120.0,
    20.0,
    10.0,
    5.0
])

Kd = np.array([
    25.0,
    35.0,
    25.0,
    3.0,
    1.5,
    0.6
])

# Provisional torque limits (N*m).
torque_limits = np.array([
    150.0,
    150.0,
    100.0,
    40.0,
    40.0,
    30.0
])

# ==========================================
# INITIALIZE SIMULATION
# ==========================================

data.qpos[qidx] = home
data.qvel[vidx] = 0.0

mujoco.mj_forward(model, data)

print("=== UR12e PD CONTROL TEST ===")
print("Timestep:", model.opt.timestep)
print("Integrator:", model.opt.integrator)
print("Gravity:", model.opt.gravity)
print("Actuators:", model.nu)
print("Initial joints:", data.qpos[qidx])

# ==========================================
# TRAJECTORY PARAMETERS
# ==========================================

movement_duration = 2.5
total_duration = 6.0

steps = int(total_duration / model.opt.timestep)

max_velocity = np.zeros(6)
max_torque = np.zeros(6)
max_contacts = 0

unstable = False

# ==========================================
# SIMULATION LOOP
# ==========================================

for step in range(steps):

    t = data.time

    # Smooth cubic trajectory.
    s = np.clip(
        t / movement_duration,
        0.0,
        1.0
    )

    alpha = 3.0 * s**2 - 2.0 * s**3

    # Desired position.
    q_des = home + alpha * (target - home)

    # Desired velocity.
    if t < movement_duration:
        alpha_dot = (
            6.0 * s * (1.0 - s)
            / movement_duration
        )
    else:
        alpha_dot = 0.0

    dq_des = alpha_dot * (target - home)

    # Current robot state.
    q = data.qpos[qidx].copy()
    dq = data.qvel[vidx].copy()

    # PD torque controller.
    position_error = q_des - q
    velocity_error = dq_des - dq

    torque = (
        Kp * position_error
        + Kd * velocity_error
    )

    # Apply torque limits.
    torque = np.clip(
        torque,
        -torque_limits,
        torque_limits
    )

    data.ctrl[:] = torque

    # Advance simulation.
    mujoco.mj_step(model, data)

    # Collect diagnostic information.
    max_velocity = np.maximum(
        max_velocity,
        np.abs(data.qvel[vidx])
    )

    max_torque = np.maximum(
        max_torque,
        np.abs(torque)
    )

    max_contacts = max(
        max_contacts,
        data.ncon
    )

    # Stop simulation if unstable.
    if (
        not np.all(np.isfinite(data.qpos))
        or not np.all(np.isfinite(data.qvel))
        or np.max(np.abs(data.qvel[vidx])) > 20.0
    ):
        print("\nWARNING: Instability detected!")
        print("Time:", data.time)
        print("Joint velocities:", data.qvel[vidx])

        unstable = True
        break

# ==========================================
# FINAL RESULTS
# ==========================================

print("\n=== FINAL PD CONTROL RESULTS ===")

print("Simulation time:", round(data.time, 4))
print("Instability detected:", unstable)
print("Maximum simultaneous contacts:", max_contacts)

print("\nJoint tracking results:")

for i, name in enumerate(joint_names):

    actual = data.qpos[qidx[i]]
    desired = target[i]
    error = desired - actual
    velocity = data.qvel[vidx[i]]

    print(f"\n{name}")
    print(f"  Target: {desired:.4f} rad")
    print(f"  Actual: {actual:.4f} rad")
    print(f"  Error: {error:.4f} rad")
    print(f"  Velocity: {velocity:.4f} rad/s")

print("\nMaximum joint velocities (rad/s):")
print(np.round(max_velocity, 4))

print("\nMaximum commanded torques (N*m):")
print(np.round(max_torque, 4))

print("\nFinal actuator commands (N*m):")
print(np.round(data.ctrl, 4))

print("\n=== TEST COMPLETE ===")
