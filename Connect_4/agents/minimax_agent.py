from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import List, Tuple

import numpy as np

from config import COLS, CONNECT_N, ROWS
from game import Connect4Board, EMPTY, PLAYER_ONE, PLAYER_TWO


def _opponent(player: int) -> int:
    return PLAYER_TWO if player == PLAYER_ONE else PLAYER_ONE


def _evaluate_window(window: List[int], player: int) -> float:
    opp = _opponent(player)
    score = 0.0
    count_player = window.count(player)
    count_opp = window.count(opp)
    count_empty = window.count(EMPTY)
    if count_player == 4:
        score += 1000.0
    elif count_player == 3 and count_empty == 1:
        score += 20.0
    elif count_player == 2 and count_empty == 2:
        score += 4.0
    if count_opp == 3 and count_empty == 1:
        score -= 15.0
    if count_opp == 4:
        score -= 1000.0
    return score


def heuristic_score(board: Connect4Board, player: int) -> float:
    grid = board.grid
    score = 0.0
    center = list(grid[:, COLS // 2])
    score += center.count(player) * 6.0
    for row in range(ROWS):
        for col in range(COLS - 3):
            score += _evaluate_window(list(grid[row, col : col + CONNECT_N]), player)
    for col in range(COLS):
        for row in range(ROWS - 3):
            score += _evaluate_window(list(grid[row : row + CONNECT_N, col]), player)
    for row in range(ROWS - 3):
        for col in range(COLS - 3):
            score += _evaluate_window([int(grid[row + i, col + i]) for i in range(CONNECT_N)], player)
    for row in range(ROWS - 3):
        for col in range(3, COLS):
            score += _evaluate_window([int(grid[row + i, col - i]) for i in range(CONNECT_N)], player)
    return score


class MinimaxAgent:
    def __init__(self, depth: int = 2) -> None:
        self.depth = depth

    def choose_move(self, board: Connect4Board, current_player: int = PLAYER_ONE, **_: object) -> int:
        legal = board.legal_moves()
        if not legal:
            raise RuntimeError("No legal moves available")
        best_move = legal[0]
        best_score = -inf
        for move in legal:
            child = board.clone()
            child.drop_piece(move, current_player)
            score = self._negamax(child, self.depth - 1, _opponent(current_player), current_player, -inf, inf)
            if score > best_score:
                best_score = score
                best_move = move
        return best_move

    def _negamax(
        self,
        board: Connect4Board,
        depth: int,
        player_to_move: int,
        root_player: int,
        alpha: float,
        beta: float,
    ) -> float:
        winner = board.winner()
        if winner != EMPTY:
            return 10000.0 if winner == root_player else -10000.0
        if board.is_full():
            return 0.0
        if depth <= 0:
            return heuristic_score(board, root_player) - heuristic_score(board, _opponent(root_player))

        value = -inf
        for move in board.legal_moves():
            child = board.clone()
            child.drop_piece(move, player_to_move)
            score = -self._negamax(child, depth - 1, _opponent(player_to_move), root_player, -beta, -alpha)
            value = max(value, score)
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return value
