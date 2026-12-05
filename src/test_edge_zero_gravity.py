import mujoco
import numpy as np
from robot_common import Arm

MODEL = "models/connect4_ur10e_holder_physics.xml"
m = mujoco.MjModel.from_xml_path(MODEL)
# Experiment: stiffer position control on the Hand-E fingers.
# Changes only this simulation run, not the XML model.
for name in ("hande_left_control", "hande_right_control"):
    a = m.actuator(name).id
    m.actuator_gainprm[a, 0] = 1200.0
    m.actuator_biasprm[a, 1] = -1200.0

# Diagnostic only: disable collision with the token.
# The original XML model is unchanged.
token_geom = m.geom("red_token_geom")
token_geom.contype = 0
token_geom.conaffinity = 0

# Diagnostic: remove gravity to isolate its contribution.
m.opt.gravity[:] = 0.0

d = mujoco.MjData(m)

q = np.load("results/pickup_edge_grasp_q.npy")
arm = Arm(m)
arm.set_q(d, q)

# Verify the first six joints are the robot arm.
arm_joints = list(range(6))
assert all(
    m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
    for j in arm_joints
)

arm_qadr = [int(m.jnt_qposadr[j]) for j in arm_joints]
arm_vadr = [int(m.jnt_dofadr[j]) for j in arm_joints]

left_act = m.actuator("hande_left_control").id
right_act = m.actuator("hande_right_control").id

token_id = m.geom("red_token_geom").id
left_pad = m.geom("hande_left_pad").id
right_pad = m.geom("hande_right_pad").id

def hold_arm():
    # Kinematic arm fixation for this isolated gripper test.
    # This is NOT a dynamic robot-arm control test.
    for k, (qa, va) in enumerate(zip(arm_qadr, arm_vadr)):
        d.qpos[qa] = q[k]
        d.qvel[va] = 0.0

def step():
    hold_arm()
    mujoco.mj_step(m, d)
    hold_arm()

def report(label):
    mujoco.mj_forward(m, d)
    print(f"\n=== {label} ===")
    print("Token center:", np.round(d.geom_xpos[token_id], 5))

    found = {"left": [], "right": []}
    for i in range(d.ncon):
        c = d.contact[i]
        pair = {c.geom1, c.geom2}
        for side, pad in (("left", left_pad), ("right", right_pad)):
            if pair == {pad, token_id}:
                found[side].append(round(c.dist * 1000, 3))

    for side in ("left", "right"):
        print(f"{side} pad-token distances (mm):", found[side])

    for side in ("left", "right"):
        joint = m.joint(f"hande_{side}_joint")
        actual = d.qpos[joint.qposadr[0]] * 1000
        print(f"{side} finger travel: {actual:.3f} mm")

    return all(found.values())

d.ctrl[left_act] = 0
d.ctrl[right_act] = 0

# Let the token settle into the holder.
for _ in range(round(1.0 / m.opt.timestep)):
    step()

mujoco.mj_forward(m, d)
settled = d.geom_xpos[token_id].copy()
report("AFTER SETTLING")

# Gradually close to 7.5 mm per finger over 1 second.
steps = round(1.0 / m.opt.timestep)
for i in range(steps):
    target = 0.0075 * (i + 1) / steps
    d.ctrl[left_act] = target
    d.ctrl[right_act] = target
    step()

# Hold the commanded closure for another 0.5 seconds.
for _ in range(round(0.5 / m.opt.timestep)):
    step()

both = report("AFTER DYNAMIC CLOSURE")

print("\n=== FINGER FORCE DIAGNOSTICS ===")

for side in ("left", "right"):
    joint = m.joint(f"hande_{side}_joint")
    act = m.actuator(f"hande_{side}_control")

    qadr = joint.qposadr[0]
    vadr = joint.dofadr[0]

    print(f"\n{side.upper()} FINGER")
    print("Position (mm):", round(d.qpos[qadr] * 1000, 3))
    print("Velocity (mm/s):", round(d.qvel[vadr] * 1000, 3))
    print("Control target (mm):", round(d.ctrl[act.id] * 1000, 3))
    print("Actuator force (N):", round(d.actuator_force[act.id], 4))
    print("Joint constraint force (N):",
          round(d.qfrc_constraint[vadr], 4))

print("\n=== ALL REMAINING CONTACTS ===")
mujoco.mj_forward(m, d)

for i in range(d.ncon):
    c = d.contact[i]
    g1 = m.geom(c.geom1).name or f"unnamed_{c.geom1}"
    g2 = m.geom(c.geom2).name or f"unnamed_{c.geom2}"

    print(
        g1, "<->", g2,
        "| distance (mm):", round(c.dist * 1000, 3)
    )

movement = np.linalg.norm(d.geom_xpos[token_id] - settled) * 1000

print("\nToken displacement during closure (mm):",
      round(movement, 3))
print("Both pads contacting token:", both)

if both:
    print("RESULT: Two-sided dynamic contact achieved.")
else:
    print("RESULT: Two-sided dynamic contact not achieved.")

print("\n=== JOINT FORCE BALANCE ===")

mujoco.mj_forward(m, d)

for side in ("left", "right"):
    j = m.joint(f"hande_{side}_joint")
    a = m.actuator(f"hande_{side}_control")
    v = j.dofadr[0]

    print(f"\n{side.upper()}")
    print("Actuator force:", round(d.actuator_force[a.id], 5))
    print("Applied generalized force:",
          round(d.qfrc_actuator[v], 5))
    print("Gravity/Coriolis bias:",
          round(d.qfrc_bias[v], 5))
    print("Passive force:",
          round(d.qfrc_passive[v], 5))
    print("Constraint force:",
          round(d.qfrc_constraint[v], 5))
    print("Joint acceleration:",
          round(d.qacc[v], 5))
