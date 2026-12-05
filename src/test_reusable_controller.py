"""Test two consecutive robot placements in one MuJoCo simulation."""

from connect4_robot_controller import Connect4RobotController

robot = Connect4RobotController()

print("\n===== FIRST ROBOT MOVE =====")
robot.place(column=2, row=0)

print("\n===== SECOND ROBOT MOVE =====")
robot.place(column=4, row=0)

print("\n===== FINAL TOKEN VISIBILITY =====")

for col in (2, 4):
    gid = robot.m.geom(f"game_token_r0_c{col-1}").id
    rgba = robot.m.geom_rgba[gid]
    print(f"Column {col}: RGBA = {rgba}")

    if rgba[3] < 0.9:
        raise RuntimeError(
            f"Column {col} token not visible"
        )

print("\nPASS: Two persistent robot moves completed.")
