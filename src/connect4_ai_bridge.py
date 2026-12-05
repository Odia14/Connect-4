"""Connect-4 AI to UR10e single-turn integration test."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from game_engine import Connect4, HUMAN, ROBOT, best_robot_move


ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = ROOT / "src" / "validate_final_board.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the UR10e placement simulation"
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Show the MuJoCo viewer (requires --execute)"
    )
    args = parser.parse_args()

    game = Connect4()

    print("\n=== HUMAN VS UR10e: INTEGRATION TEST ===")
    print("Columns are numbered 1 through 7.\n")
    game.display()

    while True:
        raw = input("\nChoose your column (1-7): ").strip()

        try:
            human_column = int(raw)
        except ValueError:
            print("Enter an integer from 1 to 7.")
            continue

        if human_column not in range(1, 8):
            print("Column must be between 1 and 7.")
            continue

        if human_column - 1 not in game.legal_moves():
            print("That column is full.")
            continue

        break

    human_row = game.play(human_column - 1)

    print(
        f"\nHuman plays column {human_column}, "
        f"row {human_row + 1}."
    )
    game.display()

    if game.winner() == HUMAN or game.is_draw():
        print("Game finished.")
        return

    ai_col = best_robot_move(game, depth=4)

    if ai_col is None:
        print("AI found no available move.")
        return

    physical_col = ai_col + 1

    print("\n=== AI DECISION ===")
    print("AI internal column:", ai_col)
    print("UR10e physical column:", physical_col)

    if args.execute:
        if not CONTROLLER.exists():
            raise FileNotFoundError(CONTROLLER)

        command = [
            sys.executable,
            str(CONTROLLER),
            "--column",
            str(physical_col)
        ]

        if args.viewer:
            command.append("--viewer")

        env = os.environ.copy()
        env["ARM"] = "ur10e"
        env["PYTHONPATH"] = str(ROOT / "src")

        print("\n=== EXECUTING UR10e MOVEMENT ===", flush=True)

        subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            check=True
        )

    else:
        print("\nDRY RUN: Robot motion not executed.")

    robot_row = game.play(ai_col)

    print(
        f"\nRobot plays column {physical_col}, "
        f"row {robot_row + 1}."
    )

    print("\n=== UPDATED GAME BOARD ===")
    game.display()

    print("\nSingle-turn integration test complete.")
    print(
        "Note: Persistent multi-token simulation "
        "is not implemented yet."
    )


if __name__ == "__main__":
    main()
