"""Interactive Connect-4 with physical tokens and MuJoCo viewer."""

import argparse
import threading

import mujoco.viewer

from game_engine import Connect4
from connect4_physical_controller import PhysicalConnect4Controller
from connect4_play_physical import run_turn, show_board


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--moves",
        help="Comma-separated human columns for automated playback",
    )
    args = parser.parse_args()

    game = Connect4()
    robot = PhysicalConnect4Controller()

    threads_before = set(threading.enumerate())

    with mujoco.viewer.launch_passive(robot.m, robot.d) as viewer:
        robot.viewer = viewer
        viewer.sync()

        print("\n=== PHYSICAL CONNECT-4 VIEWER ===")
        print("Human: RED | Robot: YELLOW")
        show_board(game)

        try:
            if args.moves:
                for value in args.moves.split(","):
                    if not viewer.is_running():
                        break
                    if run_turn(game, robot, int(value)):
                        break
            else:
                while viewer.is_running():
                    raw = input(
                        "\nChoose column 1-7 (or q to quit): "
                    ).strip()

                    if raw.lower() == "q":
                        break

                    try:
                        column = int(raw)
                        if run_turn(game, robot, column):
                            break
                    except ValueError as exc:
                        print("Invalid move:", exc)

            print("\nGame finished. Press Enter to close viewer.")
            if viewer.is_running():
                input()

        finally:
            robot.viewer = None

    for thread in threading.enumerate():
        if (
            thread not in threads_before
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=10)

    print("Viewer closed.")


if __name__ == "__main__":
    main()
