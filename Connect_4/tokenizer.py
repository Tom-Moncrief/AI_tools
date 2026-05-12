from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch

from config import COLS, DEFAULT_CONTEXT_LEN, ROWS
from game import Connect4Board


@dataclass
class EncodedContext:
    board_tokens: torch.LongTensor
    action_tokens: torch.LongTensor
    step_mask: torch.BoolTensor


class BoardTokenizer:
    def __init__(self, rows: int = ROWS, cols: int = COLS, context_len: int = DEFAULT_CONTEXT_LEN) -> None:
        self.rows = rows
        self.cols = cols
        self.context_len = context_len
        self.board_tokens = rows * cols

    def board_to_tokens(self, board: Connect4Board | np.ndarray) -> torch.LongTensor:
        grid = board.grid if isinstance(board, Connect4Board) else np.asarray(board, dtype=np.int64)
        return torch.as_tensor(grid.reshape(-1), dtype=torch.long)

    def tokens_to_board(self, tokens: torch.LongTensor | Sequence[int]) -> Connect4Board:
        array = torch.as_tensor(tokens, dtype=torch.long).view(self.rows, self.cols).cpu().numpy().astype(np.int8)
        return Connect4Board.from_array(array)

    def encode_context(
        self,
        boards: Sequence[Connect4Board | np.ndarray],
        actions: Sequence[int],
        context_len: int | None = None,
    ) -> EncodedContext:
        context_len = context_len or self.context_len
        if len(boards) == 0:
            raise ValueError("At least one board is required")
        if len(actions) == len(boards):
            if len(actions) > 0 and actions[-1] != 0:
                raise ValueError("Expected a terminal placeholder action when boards and actions are the same length")
            actions = actions[:-1]
        elif len(actions) != len(boards) - 1:
            raise ValueError("Expected boards to contain one more entry than actions")

        board_tokens = [self.board_to_tokens(board) for board in boards[-context_len:]]
        action_tokens = [0] + list(actions[-(context_len - 1) :]) if context_len > 0 else []
        step_count = len(board_tokens)
        step_mask = torch.ones(step_count, dtype=torch.bool)

        if step_count < context_len:
            pad_steps = context_len - step_count
            pad_board = torch.zeros((pad_steps, self.rows * self.cols), dtype=torch.long)
            board_tokens = [*pad_board] + board_tokens
            action_tokens = [0] * pad_steps + action_tokens
            step_mask = torch.cat([torch.zeros(pad_steps, dtype=torch.bool), step_mask], dim=0)
        else:
            board_tokens = board_tokens[-context_len:]
            action_tokens = action_tokens[-context_len:]
            step_mask = step_mask[-context_len:]

        board_tensor = torch.stack([torch.as_tensor(t, dtype=torch.long) for t in board_tokens], dim=0)
        action_tensor = torch.as_tensor(action_tokens, dtype=torch.long)
        return EncodedContext(board_tokens=board_tensor, action_tokens=action_tensor, step_mask=step_mask)

    def batch_encode_contexts(
        self,
        items: Sequence[Tuple[Sequence[Connect4Board | np.ndarray], Sequence[int]]],
        context_len: int | None = None,
    ) -> EncodedContext:
        encoded = [self.encode_context(boards, actions, context_len=context_len) for boards, actions in items]
        return EncodedContext(
            board_tokens=torch.stack([item.board_tokens for item in encoded], dim=0),
            action_tokens=torch.stack([item.action_tokens for item in encoded], dim=0),
            step_mask=torch.stack([item.step_mask for item in encoded], dim=0),
        )

    def decode_board_batch(self, board_logits: torch.Tensor) -> List[Connect4Board]:
        tokens = board_logits.argmax(dim=-1)
        return [self.tokens_to_board(sample) for sample in tokens]
