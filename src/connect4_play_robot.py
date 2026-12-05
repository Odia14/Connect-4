"""Human vs UR10e Connect-4 with persistent MuJoCo simulation.

Human pieces: visual-only.
Robot: simulated manipulation, virtual grasp and gravity release
for bottom-row placements; visual stacking for higher rows.
"""

import argparse
import queue
import threading
import time

import mujoco.viewer

from connect4_robot_controller import Connect4RobotController
from game_engine import Connect4, HUMAN, ROBOT, best_robot_move


HUMAN_COLOR = [0.9, 0.1, 0.1, 1.0]
AI_COLOR = [1.0, 0.85, 0.0, 1.0]


def next_row(game, column):
    for row in range(6):
        if game.board[row][column] == 0:
            return row
    raise ValueError("Column full")


def set_visual_token(robot, row, column, color):
    name = f"game_token_r{row}_c{column}"
    gid = robot.m.geom(name).id
    robot.m.geom_rgba[gid] = color


def show_game(game):
    print()
    game.display()
    print(flush=True)


def game_over(game):
    winner = game.winner()

    if winner == HUMAN:
        print("\nGAME OVER: HUMAN WINS!", flush=True)
        return True

    if winner == ROBOT:
        print("\nGAME OVER: UR10e WINS!", flush=True)
        return True

    if game.is_draw():
        print("\nGAME OVER: DRAW!", flush=True)
        return True

    return False


def play_human(game, robot, physical_column):
    """Apply and visualize a human move."""
    if physical_column not in range(1, 8):
        print("Choose a column from 1 to 7.")
        return False

    col = physical_column - 1

    if col not in game.legal_moves():
        print("That column is full.")
        return False

    row = game.play(col)
    set_visual_token(robot, row, col, HUMAN_COLOR)

    print(
        f"\nHUMAN: Column {physical_column}, row {row+1}",
        flush=True
    )
    show_game(game)
    return True


def play_ai(game, robot, viewer=None):
    """Choose a minimax move and execute its robot trajectory."""
    ai_col = best_robot_move(game, depth=4)

    if ai_col is None:
        return

    if ai_col not in game.legal_moves():
        raise RuntimeError("AI selected an illegal move")

    row = next_row(game, ai_col)
    physical_col = ai_col + 1

    print(
        f"\nAI SELECTED COLUMN {physical_col}, ROW {row+1}",
        flush=True
    )

    # Execute physical robot motion before committing game state.
    robot.place(
        column=physical_col,
        row=row,
        player_color=AI_COLOR
    )

    actual_row = game.play(ai_col)
    if actual_row != row:
        raise RuntimeError("Game and robot rows disagree")

    print(
        f"\nUR10e COMPLETED COLUMN {physical_col}, "
        f"ROW {row+1}",
        flush=True
    )
    show_game(game)

    if viewer is not None:
        viewer.sync()


def process_move(entry, game, robot, viewer=None):
    entry = entry.strip().lower()

    if entry == "q":
        return "quit"

    try:
        column = int(entry)
    except ValueError:
        print("Enter 1-7 or q.")
        return "retry"

    if not play_human(game, robot, column):
        return "retry"

    if viewer is not None:
        viewer.sync()

    if game_over(game):
        return "finished"

    play_ai(game, robot, viewer)

    if game_over(game):
        return "finished"

    return "continue"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--viewer", action="store_true",
        help="Play with a persistent MuJoCo viewer"
    )
    parser.add_argument(
        "--moves", default=None,
        help="Comma-separated human moves for automated testing"
    )
    args = parser.parse_args()

    robot = Connect4RobotController()
    game = Connect4()

    print("\n=== CONNECT-4: HUMAN VS UR10e ===")
    print("HUMAN: RED (X)")
    print("ROBOT: YELLOW (O)")
    print("Columns: 1-7")
    print("Enter q to quit.")
    show_game(game)

    # Automated test: no keyboard thread required.
    if args.moves is not None and not args.viewer:
        for entry in args.moves.split(","):
            outcome = process_move(entry, game, robot)
            if outcome in ("quit", "finished"):
                break
            if outcome == "retry":
                raise RuntimeError(
                    f"Invalid scripted move: {entry}"
                )
        print("\nAutomated game test complete.")
        return

    if not args.viewer:
        while not game_over(game):
            try:
                entry = input("\nYour move (1-7, q): ")
            except EOFError:
                break

            if process_move(entry, game, robot) in (
                "quit", "finished"
            ):
                break

        print("Game closed.")
        return

    # Read terminal input without blocking viewer updates.
    moves = queue.Queue()
    request_input = threading.Event()
    shutdown = threading.Event()

    def terminal_reader():
        while not shutdown.is_set():
            request_input.wait()
            request_input.clear()

            if shutdown.is_set():
                break

            try:
                entry = input("\nYour move (1-7, q): ")
            except EOFError:
                entry = "q"

            moves.put(entry.strip())

            if entry.strip().lower() == "q":
                break

    input_thread = threading.Thread(
        target=terminal_reader,
        daemon=True
    )
    input_thread.start()

    # Keep the viewer-thread shutdown fix from our earlier test.
    threads_before_viewer = set(threading.enumerate())

    finished = False
    request_input.set()

    try:
        with mujoco.viewer.launch_passive(
            robot.m, robot.d
        ) as viewer:
            robot.viewer = viewer

            with viewer.lock():
                viewer.cam.lookat[:] = [-0.25, -0.05, 1.05]
                viewer.cam.distance = 1.8
                viewer.cam.azimuth = 140
                viewer.cam.elevation = -15

            viewer.sync()

            while viewer.is_running():
                try:
                    entry = moves.get_nowait()
                except queue.Empty:
                    entry = None

                if entry is not None and not finished:
                    outcome = process_move(
                        entry, game, robot, viewer
                    )

                    if outcome == "quit":
                        print("User ended the game.")
                        break

                    if outcome == "finished":
                        finished = True
                        print("Close viewer or enter q to exit.")

                    elif outcome == "retry":
                        request_input.set()

                    else:
                        request_input.set()

                viewer.sync()
                time.sleep(0.05)

    finally:
        shutdown.set()
        request_input.set()

        input_thread.join(timeout=2.0)

        # MuJoCo's rendering thread may outlive viewer.close().
        viewer_threads = [
            t for t in threading.enumerate()
            if t not in threads_before_viewer
            and t is not threading.current_thread()
        ]

        for t in viewer_threads:
            t.join(timeout=10.0)

        print(
            "Viewer threads remaining:",
            [t.name for t in viewer_threads if t.is_alive()]
        )
        print("Simulation closed.")


if __name__ == "__main__":
    main()
