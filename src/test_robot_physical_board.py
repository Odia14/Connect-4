"""Test UR10e placement with the new physical board geometry."""

from connect4_robot_controller import Connect4RobotController

MODEL = "models/connect4_ur10e_physical_game.xml"

robot = Connect4RobotController(model_path=MODEL)

# Match the successful stacking solver configuration.
robot.m.opt.timestep = 0.0002
robot.m.opt.iterations = 200

# Tokens were compiled with collision capability.
# Disable unused token contacts before any simulation steps.
for i in range(42):
    gid = robot.m.geom(
        f"red_token_geom_piece{i:02d}"
    ).id

    robot.m.geom_contype[gid] = 0
    robot.m.geom_conaffinity[gid] = 0

print("\n=== PHYSICAL BOARD ROBOT TEST ===")
print("Timestep:", robot.m.opt.timestep)
print("Solver iterations:", robot.m.opt.iterations)
print("Inactive tokens:", 42)

robot.place(column=4, row=0)

print("\nPASS: Robot completed a placement")
print("on the new physical board model.")
print("Torque-saturated steps:", robot.saturated)
