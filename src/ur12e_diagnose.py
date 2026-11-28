import mujoco
import numpy as np

MODEL_PATH = "models/ur12e_controlled.xml"

home = np.array([
    0.0, -1.5708, 1.5708,
    -1.5708, -1.5708, 0.0
])


def run_test(name, disable_gravity, disable_contacts):
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)

    if disable_gravity:
        model.opt.gravity[:] = 0.0

    if disable_contacts:
        model.opt.disableflags |= int(
            mujoco.mjtDisableBit.mjDSBL_CONTACT
        )

    data = mujoco.MjData(model)
    data.qpos[:6] = home
    data.ctrl[:] = home
    mujoco.mj_forward(model, data)

    target = home.copy()
    target[0] = 0.15

    steps = round(4.0 / model.opt.timestep)
    max_contacts = 0

    for _ in range(steps):
        alpha = min(data.time / 2.0, 1.0)
        data.ctrl[:] = home + alpha * (target - home)
        mujoco.mj_step(model, data)
        max_contacts = max(max_contacts, data.ncon)

    error = abs(data.qpos[0] - target[0])

    print(f"\n=== {name} ===")
    print(f"Shoulder: {data.qpos[0]:.5f} rad")
    print(f"Tracking error: {error:.5f} rad")
    print(f"Maximum simultaneous contacts: {max_contacts}")
    print("Joint positions:", np.round(data.qpos[:6], 4))


run_test("Normal simulation", False, False)
run_test("Gravity disabled", True, False)
run_test("Contacts disabled", False, True)
run_test("Both disabled", True, True)
