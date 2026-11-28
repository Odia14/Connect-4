
"""Unit tests for the Connect-4 game engine."""

import unittest

from game_engine import (
    Connect4, HUMAN, ROBOT, ROWS, COLS,
    best_robot_move
)


class TestConnect4(unittest.TestCase):

    def test_initial_board(self):
        game = Connect4()
        self.assertEqual(len(game.board), ROWS)
        self.assertEqual(len(game.board[0]), COLS)
        self.assertEqual(game.legal_moves(), list(range(7)))
        self.assertEqual(game.current_player, HUMAN)

    def test_gravity_and_turns(self):
        game = Connect4()
        self.assertEqual(game.play(3), 0)
        self.assertEqual(game.board[0][3], HUMAN)
        self.assertEqual(game.current_player, ROBOT)

        self.assertEqual(game.play(3), 1)
        self.assertEqual(game.board[1][3], ROBOT)
        self.assertEqual(game.current_player, HUMAN)

    def test_full_column(self):
        game = Connect4()
        for _ in range(6):
            game.play(0)

        self.assertNotIn(0, game.legal_moves())

        with self.assertRaises(ValueError):
            game.play(0)

    def test_invalid_columns(self):
        for value in (-1, 7, 2.5, "3", True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    Connect4().play(value)

    def test_horizontal_win(self):
        game = Connect4()

        for c in range(4):
            game.board[0][c] = HUMAN

        self.assertEqual(game.winner(), HUMAN)

    def test_vertical_win(self):
        game = Connect4()

        for r in range(4):
            game.board[r][2] = ROBOT

        self.assertEqual(game.winner(), ROBOT)

    def test_diagonal_rising_win(self):
        game = Connect4()

        for i in range(4):
            game.board[i][i] = HUMAN

        self.assertEqual(game.winner(), HUMAN)

    def test_diagonal_falling_win(self):
        game = Connect4()

        for i in range(4):
            game.board[3-i][i] = ROBOT

        self.assertEqual(game.winner(), ROBOT)

    def test_game_over_rejects_moves(self):
        game = Connect4()

        for c in range(4):
            game.board[0][c] = HUMAN

        with self.assertRaises(ValueError):
            game.play(5)

    def test_draw_detection(self):
        game = Connect4()

        # Full board with no four consecutive pieces.
        pattern = [
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
            [1, 1, 2, 2, 1, 1, 2],
            [2, 2, 1, 1, 2, 2, 1],
        ]
        game.board = pattern

        self.assertEqual(game.winner(), 0)
        self.assertTrue(game.is_draw())

    def test_ai_takes_win(self):
        game = Connect4()

        for c in (0, 1, 2):
            game.board[0][c] = ROBOT

        game.current_player = ROBOT

        self.assertEqual(best_robot_move(game), 3)

    def test_ai_blocks_win(self):
        game = Connect4()

        for c in (0, 1, 2):
            game.board[0][c] = HUMAN

        game.current_player = ROBOT

        self.assertEqual(best_robot_move(game), 3)


if __name__ == "__main__":
    unittest.main()

