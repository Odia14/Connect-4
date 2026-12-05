
"""Interactive human-versus-AI Connect-4 in MuJoCo.

Human enters the column played in the terminal.
Robot chooses a column using alpha-beta minimax.

For now, tokens are placed kinematically.
Robot arm movement will be integrated later.
"""

import queue
import threading
import time

import mujoco
import mujoco.viewer

from game_engine import Connect4, HUMAN, ROBOT, best_robot_move
from robot_common import Arm, HOME

MODEL = "models/connect4_ur10e_persistent_game.xml"
AI_DEPTH = 4

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)

game = Connect4()

# Position the UR10e at HOME.
Arm(model).set_q(data, __import__("numpy").load("results/pickup_edge_pregrasp_q.npy"))
mujoco.mj_forward(model, data)

COLORS = {
    HUMAN: [0.9, 0.1, 0.1, 1.0],   # Red
    ROBOT: [1.0, 0.85, 0.0, 1.0],  # Yellow
}

# Hide the separate token used in the grasp experiment.
model.geom_rgba[
    model.geom("red_token_geom").id, 3
] = 0.0

# Read terminal input without freezing the MuJoCo viewer.
moves = queue.Queue()
request_input = threading.Event()
shutdown = threading.Event()


def terminal_reader():
    while True:
        request_input.wait()
        request_input.clear()

        if shutdown.is_set():
            break

        try:
            entry = input("\nYour move (0-6, or q to quit): ")
        except EOFError:
            entry = "q"

        moves.put(entry.strip())


def place_token(column):
    """Apply one legal move and show the token in MuJoCo."""
    player = game.current_player
    row = game.play(column)

    geom_name = f"game_token_r{row}_c{column}"
    geom_id = model.geom(geom_name).id

    model.geom_rgba[geom_id] = COLORS[player]

    name = "Human" if player == HUMAN else "Robot"

    print(f"{name} placed a token in column {column}, row {row}")
    return row


def report_result():
    winner = game.winner()

    if winner == HUMAN:
        print("\nGAME OVER: Human wins!")
    elif winner == ROBOT:
        print("\nGAME OVER: Robot wins!")
    elif game.is_draw():
        print("\nGAME OVER: Draw!")
    else:
        return False

    game.display()
    print("Close the MuJoCo viewer to exit.")
    return True


def human_turn(entry):
    """Validate the human's entered column."""
    if entry.lower() == "q":
        return "quit"

    try:
        column = int(entry)
    except ValueError:
        print("Invalid input. Enter a column from 0 to 6.")
        return "retry"

    if column not in game.legal_moves():
        print("That column is unavailable. Try another.")
        return "retry"

    place_token(column)
    game.display()
    return "played"


def robot_turn():
    """Choose and play the robot's move."""
    print("\nRobot is thinking...")

    column = best_robot_move(game, depth=AI_DEPTH)

    if column is None:
        return

    print(f"Robot selected column {column}")
    place_token(column)
    game.display()


input_thread = threading.Thread(
    target=terminal_reader,
    daemon=True
)
input_thread.start()

print("\n=== CONNECT-4: HUMAN VS ROBOT ===")
print("Human: RED (X)")
print("Robot: YELLOW (O)")
print("Columns: 0 through 6")
print("Enter q to quit.")

game.display()

finished = False
request_input.set()

# Record threads before launching MuJoCo's passive viewer.
threads_before_viewer = set(threading.enumerate())

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.lookat[:] = data.body("connect4_board").xpos
    viewer.cam.distance = 0.8
    viewer.cam.azimuth = 90
    viewer.cam.elevation = 0

    while viewer.is_running():

        if not finished:
            try:
                entry = moves.get_nowait()
            except queue.Empty:
                entry = None

            if entry is not None:
                result = human_turn(entry)

                if result == "quit":
                    print("Game ended by user.")
                    break

                if result == "retry":
                    request_input.set()

                elif result == "played":
                    viewer.sync()

                    if report_result():
                        finished = True
                    else:
                        robot_turn()
                        viewer.sync()

                        if report_result():
                            finished = True
                        else:
                            request_input.set()

        viewer.sync()
        time.sleep(0.05)

shutdown.set()
request_input.set()
input_thread.join(timeout=2.0)

print("Input thread alive:", input_thread.is_alive())
# The viewer context requests shutdown, but on Linux its
# rendering thread may still be cleaning up GLFW.
# Wait for viewer-created threads before interpreter exit.
viewer_threads = [
    t for t in threading.enumerate()
    if t not in threads_before_viewer
    and t is not threading.current_thread()
]

for t in viewer_threads:
    print(f"Waiting for viewer thread: {t.name}", flush=True)
    t.join(timeout=10.0)

remaining = [t.name for t in viewer_threads if t.is_alive()]
if remaining:
    print("WARNING: Viewer threads still running:", remaining)
else:
    print("Viewer threads stopped cleanly.")

print("Simulation closed.")
