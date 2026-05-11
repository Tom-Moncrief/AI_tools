from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from config import COLS, CONNECT_N, ROWS


EMPTY = 0
PLAYER_ONE = 1
PLAYER_TWO = 2


@dataclass
class Connect4Board:
    grid: np.ndarray

    @classmethod
    def new(cls) -> "Connect4Board":
        return cls(np.zeros((ROWS, COLS), dtype=np.int8))

    @classmethod
    def from_array(cls, array: np.ndarray) -> "Connect4Board":
        grid = np.asarray(array, dtype=np.int8).copy()
        if grid.shape != (ROWS, COLS):
            raise ValueError(f"Expected board shape {(ROWS, COLS)}, got {grid.shape}")
        return cls(grid)

    def clone(self) -> "Connect4Board":
        return Connect4Board(self.grid.copy())

    def legal_moves(self) -> List[int]:
        return [c for c in range(COLS) if self.grid[0, c] == EMPTY]

    def is_legal(self, col: int) -> bool:
        return 0 <= col < COLS and self.grid[0, col] == EMPTY

    def drop_piece(self, col: int, player: int) -> int:
        if not self.is_legal(col):
            raise ValueError(f"Illegal move: column {col}")
        for row in range(ROWS - 1, -1, -1):
            if self.grid[row, col] == EMPTY:
                self.grid[row, col] = player
                return row
        raise RuntimeError("Failed to place piece in a legal column")

    def is_full(self) -> bool:
        return not any(self.grid[0, c] == EMPTY for c in range(COLS))

    def winner(self) -> int:
        grid = self.grid
        for row in range(ROWS):
            for col in range(COLS):
                player = grid[row, col]
                if player == EMPTY:
                    continue
                if col + CONNECT_N <= COLS and np.all(grid[row, col : col + CONNECT_N] == player):
                    return int(player)
                if row + CONNECT_N <= ROWS and np.all(grid[row : row + CONNECT_N, col] == player):
                    return int(player)
                if row + CONNECT_N <= ROWS and col + CONNECT_N <= COLS:
                    if all(grid[row + i, col + i] == player for i in range(CONNECT_N)):
                        return int(player)
                if row + CONNECT_N <= ROWS and col - CONNECT_N + 1 >= 0:
                    if all(grid[row + i, col - i] == player for i in range(CONNECT_N)):
                        return int(player)
        return EMPTY

    def is_terminal(self) -> bool:
        return self.winner() != EMPTY or self.is_full()

    def outcome_value(self, perspective_player: int) -> float:
        winner = self.winner()
        if winner == EMPTY:
            return 0.0
        if winner == perspective_player:
            return 1.0
        return -1.0

    def to_array(self) -> np.ndarray:
        return self.grid.copy()

    def __str__(self) -> str:
        symbols = {EMPTY: ".", PLAYER_ONE: "X", PLAYER_TWO: "O"}
        rows = [" ".join(symbols[int(v)] for v in row) for row in self.grid]
        footer = " ".join(str(i) for i in range(COLS))
        return "\n".join(rows + [footer])


class Connect4Game:
    def __init__(self) -> None:
        self.board = Connect4Board.new()
        self.current_player = PLAYER_ONE
        self.move_count = 0

    def reset(self) -> None:
        self.board = Connect4Board.new()
        self.current_player = PLAYER_ONE
        self.move_count = 0

    def legal_moves(self) -> List[int]:
        return self.board.legal_moves()

    def step(self, col: int) -> int:
        if not self.board.is_legal(col):
            raise ValueError(f"Illegal move {col}")
        self.board.drop_piece(col, self.current_player)
        self.move_count += 1
        winner = self.board.winner()
        if winner == EMPTY and not self.board.is_full():
            self.current_player = PLAYER_TWO if self.current_player == PLAYER_ONE else PLAYER_ONE
        return winner

    def is_done(self) -> bool:
        return self.board.is_terminal()

    def result(self) -> int:
        return self.board.winner()

    def clone(self) -> "Connect4Game":
        clone = Connect4Game()
        clone.board = self.board.clone()
        clone.current_player = self.current_player
        clone.move_count = self.move_count
        return clone
