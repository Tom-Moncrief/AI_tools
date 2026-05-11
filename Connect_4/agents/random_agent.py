from __future__ import annotations

import random

from game import Connect4Board


class RandomAgent:
    def choose_move(self, board: Connect4Board, **_: object) -> int:
        legal = board.legal_moves()
        if not legal:
            raise RuntimeError("No legal moves available")
        return random.choice(legal)
