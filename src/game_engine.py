
"""Connect-4 rules and alpha-beta minimax AI.

Board: 6 rows x 7 columns.
Row 0 is the bottom row.
0 = empty, 1 = human, 2 = robot.
"""

import math

ROWS = 6
COLS = 7
EMPTY = 0
HUMAN = 1
ROBOT = 2


class Connect4:
    def __init__(self):
        self.board = [[EMPTY for _ in range(COLS)] for _ in range(ROWS)]
        self.current_player = HUMAN

    def legal_moves(self):
        return [c for c in range(COLS) if self.board[ROWS - 1][c] == EMPTY]

    def play(self, col):
        if not isinstance(col, int) or isinstance(col, bool):
            raise ValueError("Column must be an integer")
        if col not in self.legal_moves():
            raise ValueError(f"Illegal move: column {col}")

        if self.winner() or self.is_draw():
            raise ValueError("Game is already finished")

        player = self.current_player
        for row in range(ROWS):
            if self.board[row][col] == EMPTY:
                self.board[row][col] = player
                self.current_player = HUMAN if player == ROBOT else ROBOT
                return row

        raise RuntimeError("Unexpected full column")

    def winner(self):
        for r in range(ROWS):
            for c in range(COLS):
                p = self.board[r][c]
                if p == EMPTY:
                    continue
                for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    rr = r + 3 * dr
                    cc = c + 3 * dc
                    if 0 <= rr < ROWS and 0 <= cc < COLS:
                        if all(
                            self.board[r + k * dr][c + k * dc] == p
                            for k in range(4)
                        ):
                            return p
        return EMPTY

    def is_draw(self):
        return self.winner() == EMPTY and not self.legal_moves()

    def display(self):
        for row in reversed(self.board):
            print(" ".join(".XO"[v] for v in row))
        print("0 1 2 3 4 5 6")


def score_window(window, player):
    opponent = HUMAN if player == ROBOT else ROBOT
    mine = window.count(player)
    theirs = window.count(opponent)
    blanks = window.count(EMPTY)

    if mine == 4:
        return 100000
    if theirs == 4:
        return -100000
    if mine == 3 and blanks == 1:
        return 100
    if mine == 2 and blanks == 2:
        return 10
    if theirs == 3 and blanks == 1:
        return -120
    if theirs == 2 and blanks == 2:
        return -12
    return 0


def evaluate(board, player):
    score = 3 * sum(board[r][COLS // 2] == player for r in range(ROWS))

    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
                rr, cc = r + 3 * dr, c + 3 * dc
                if 0 <= rr < ROWS and 0 <= cc < COLS:
                    window = [board[r + k * dr][c + k * dc] for k in range(4)]
                    score += score_window(window, player)

    return score


def available(board):
    return [c for c in range(COLS) if board[ROWS - 1][c] == EMPTY]


def drop_copy(board, col, player):
    result = [row.copy() for row in board]
    for row in range(ROWS):
        if result[row][col] == EMPTY:
            result[row][col] = player
            return result
    raise ValueError("Column full")


def check_winner(board):
    game = Connect4()
    game.board = board
    return game.winner()


def minimax(board, depth, alpha, beta, maximizing):
    legal = available(board)
    winner = check_winner(board)

    if winner == ROBOT:
        return None, 1_000_000 + depth
    if winner == HUMAN:
        return None, -1_000_000 - depth
    if not legal:
        return None, 0
    if depth == 0:
        return None, evaluate(board, ROBOT)

    ordered = sorted(legal, key=lambda c: abs(c - 3))

    if maximizing:
        best_score = -math.inf
        best_col = ordered[0]
        for col in ordered:
            _, value = minimax(
                drop_copy(board, col, ROBOT),
                depth - 1, alpha, beta, False
            )
            if value > best_score:
                best_score, best_col = value, col
            alpha = max(alpha, best_score)
            if alpha >= beta:
                break
        return best_col, best_score

    best_score = math.inf
    best_col = ordered[0]
    for col in ordered:
        _, value = minimax(
            drop_copy(board, col, HUMAN),
            depth - 1, alpha, beta, True
        )
        if value < best_score:
            best_score, best_col = value, col
        beta = min(beta, best_score)
        if alpha >= beta:
            break
    return best_col, best_score


def best_robot_move(game, depth=4):
    if game.winner() or game.is_draw():
        return None
    col, _ = minimax(game.board, depth, -math.inf, math.inf, True)
    return col
