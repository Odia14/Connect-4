
"""Connect the Connect-4 game engine to MuJoCo.

This is a kinematic visualization:
- Game engine determines legal moves and rows.
- MuJoCo displays red/yellow tokens.
- No physical dropping or robot movement yet.
"""

import time

import mujoco
import mujoco.viewer

from game_engine import Connect4, HUMAN, ROBOT
from robot_common import Arm, HOME


MODEL = "models/connect4_ur12e_game.xml"

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)

game = Connect4()

# Keep the UR12e in its HOME configuration.
Arm(model).set_q(data, HOME)
mujoco.mj_forward(model, data)

# Colors for the two players.
COLORS = {
    HUMAN: [0.9, 0.1, 0.1, 1.0],   # Red
    ROBOT: [1.0, 0.85, 0.0, 1.0],  # Yellow
}


def place_token(column):
    """Play a legal move and display its token in MuJoCo."""

    player = game.current_player
    row = game.play(column)

    geom_name = f"game_token_r{row}_c{column}"
    geom_id = model.geom(geom_name).id

    # Reveal the token and give it the player's color.
    model.geom_rgba[geom_id] = COLORS[player]

    print(
        f"Player {player} placed token "
        f"at column {column}, row {row}"
    )

    return row


# Hide the separate physical token during this demonstration.
# It belongs to the earlier grasping experiment.
model.geom_rgba[
    model.geom("red_token_geom").id, 3
] = 0.0

print("=== Connect-4 MuJoCo demonstration ===")
print("Columns: 0 through 6")
print("Human = red, Robot = yellow")

with mujoco.viewer.launch_passive(model, data) as viewer:

    # Focus the camera on the board.
    viewer.cam.lookat[:] = data.body("connect4_board").xpos
    viewer.cam.distance = 0.8
    viewer.cam.azimuth = 90
    viewer.cam.elevation = 0

    viewer.sync()
    time.sleep(1)

    # Four alternating moves in the same column.
    for column in [3, 3, 3, 3]:

        place_token(column)
        game.display()

        viewer.sync()
        time.sleep(1.5)

    print("\nDemonstration completed.")

    # Leave the viewer open for inspection.
    while viewer.is_running():
        viewer.sync()
        time.sleep(0.05)
