"""Connect-4 with minimax and persistent physical MuJoCo tokens."""

import argparse
import threading
import mujoco.viewer
import mujoco
import numpy as np

from game_engine import Connect4, best_robot_move
from connect4_physical_controller import PhysicalConnect4Controller

RED = [0.9, 0.1, 0.1, 1.0]
YELLOW = [1.0, 0.85, 0.0, 1.0]

X_CENTER = -0.435
SPACING = 0.045
RELEASE_Z = 1.315
BOTTOM_Z = 1.038
ROW_SPACING = 0.040


def winner_of(game):
    result = game.winner
    return result() if callable(result) else result


def show_board(game):
    result = game.display()
    if result is not None:
        print(result)


def human_drop(robot, column, row):
    """Activate a red dynamic body and simulate its fall."""
    if robot.next_piece >= len(robot.pool):
        raise RuntimeError("Token pool exhausted")

    piece = robot.pool[robot.next_piece]
    q, v, gid = piece["q"], piece["v"], piece["geom"]

    x = X_CENTER + (column - 1) * SPACING

    robot.d.qpos[q:q+3] = [x, 0.0, RELEASE_Z]
    robot.d.qpos[q+3:q+7] = robot.token_start[3:7]
    robot.d.qvel[v:v+6] = 0

    robot.m.geom_contype[gid] = 1
    robot.m.geom_conaffinity[gid] = 1
    robot.m.geom_rgba[gid] = RED
    robot.m.body_gravcomp[piece["body"]] = 0

    mujoco.mj_forward(robot.m, robot.d)
    robot.hold(robot.q_pre, 1.5)
    mujoco.mj_forward(robot.m, robot.d)

    pos = robot.d.geom_xpos[gid].copy()
    speed = np.linalg.norm(robot.d.qvel[v:v+3])
    expected_z = BOTTOM_Z + row * ROW_SPACING

    print(
        f"Human physical token: {np.round(pos, 5)} "
        f"speed={speed:.6f} m/s",
        flush=True
    )

    if (
        abs(pos[0]-x) >= 0.005
        or abs(pos[2]-expected_z) >= 0.008
        or speed >= 0.02
    ):
        raise RuntimeError(
            f"Human placement did not settle in column {column}, "
            f"row {row+1}"
        )

    robot.next_piece += 1
    print("PASS: Red token physically settled.", flush=True)


def run_turn(game, robot, human_column):
    """Complete one human turn and, if needed, one AI turn."""
    legal = game.legal_moves()
    if human_column - 1 not in legal:
        raise ValueError("Selected column is full or invalid")

    human_row = game.play(human_column - 1)

    print(
        f"\nHUMAN: column {human_column}, row {human_row+1}",
        flush=True
    )
    human_drop(robot, human_column, human_row)
    show_board(game)

    if winner_of(game):
        print("GAME OVER: Human wins!")
        return True
    if game.is_draw():
        print("GAME OVER: Draw!")
        return True

    ai_col = best_robot_move(game, depth=4)
    ai_row = game.play(ai_col)

    print(
        f"\nAI: column {ai_col+1}, row {ai_row+1}",
        flush=True
    )

    robot.place_physical(
        column=ai_col+1,
        row=ai_row,
        color=YELLOW
    )
    show_board(game)

    if winner_of(game):
        print("GAME OVER: Robot wins!")
        return True
    if game.is_draw():
        print("GAME OVER: Draw!")
        return True

    return False



def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--moves", default=None)
    args = parser.parse_args()

    game = Connect4()
    robot = PhysicalConnect4Controller()

    print("\n=== PHYSICAL CONNECT-4 ===", flush=True)
    print("Human: RED | Robot: YELLOW", flush=True)
    show_board(game)

    if args.moves:
        moves = [int(v) for v in args.moves.split(",")]
        for column in moves:
            if run_turn(game, robot, column):
                break
    else:
        while True:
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

    print("\nPhysical game session finished.", flush=True)


if __name__ == "__main__":
    main()
