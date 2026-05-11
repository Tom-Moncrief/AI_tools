from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
import torch

from config import DEFAULT_CONTEXT_LEN
from game import Connect4Board, Connect4Game, PLAYER_ONE, PLAYER_TWO
from tokenizer import BoardTokenizer


@dataclass
class Trajectory:
    boards: List[np.ndarray]
    actions: List[int]
    players: List[int]
    winner: int


def play_game(agent_one, agent_two, max_moves: int = 42, seed: int | None = None) -> Trajectory:
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)
    game = Connect4Game()
    boards = [game.board.to_array()]
    actions: List[int] = []
    players: List[int] = []
    while not game.is_done() and len(actions) < max_moves:
        board = game.board.clone()
        player = game.current_player
        agent = agent_one if player == PLAYER_ONE else agent_two
        history_boards = boards.copy()
        history_actions = actions.copy()
        try:
            move = agent.choose_move(board, board_history=history_boards, action_history=history_actions, current_player=player)
        except TypeError:
            move = agent.choose_move(board, current_player=player)
        if move not in board.legal_moves():
            move = board.legal_moves()[0]
        actions.append(int(move))
        players.append(player)
        game.step(int(move))
        boards.append(game.board.to_array())
    return Trajectory(boards=boards, actions=actions, players=players, winner=game.result())


def build_samples(
    trajectories: Sequence[Trajectory],
    tokenizer: BoardTokenizer,
    context_len: int = DEFAULT_CONTEXT_LEN,
    future_steps: int = 3,
) -> List[dict]:
    samples: List[dict] = []
    for traj in trajectories:
        move_count = len(traj.actions)
        for t in range(move_count):
            start = max(0, t - context_len + 1)
            boards = traj.boards[start : t + 1]
            actions = traj.actions[start:t]
            if len(boards) < context_len:
                pad = context_len - len(boards)
                boards = [np.zeros((tokenizer.rows, tokenizer.cols), dtype=np.int8) for _ in range(pad)] + boards
                actions = [0] * pad + actions
            boards = boards[-context_len:]
            actions = actions[-max(0, context_len - 1):]
            target_next_board = traj.boards[t + 1]
            target_move = traj.actions[t]
            target_future = traj.boards[t + 1 : t + 1 + future_steps]
            if len(target_future) < future_steps:
                target_future = [traj.boards[-1] for _ in range(future_steps - len(target_future))] + target_future
            current_player = traj.players[t]
            value = 0.0
            if traj.winner != 0:
                value = 1.0 if traj.winner == current_player else -1.0
            samples.append(
                {
                    "boards": boards,
                    "actions": actions,
                    "target_next_board": target_next_board,
                    "target_move": target_move,
                    "target_value": value,
                    "target_future": target_future,
                }
            )
    return samples


class Connect4Dataset(torch.utils.data.Dataset):
    def __init__(self, samples: Sequence[dict], tokenizer: BoardTokenizer) -> None:
        self.samples = list(samples)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        encoded = self.tokenizer.encode_context(sample["boards"], sample["actions"], context_len=self.tokenizer.context_len)
        return {
            "board_tokens": encoded.board_tokens,
            "action_tokens": encoded.action_tokens,
            "step_mask": encoded.step_mask,
            "target_next_board": torch.as_tensor(sample["target_next_board"].reshape(-1), dtype=torch.long),
            "target_move": torch.as_tensor(sample["target_move"], dtype=torch.long),
            "target_value": torch.as_tensor(sample["target_value"], dtype=torch.float32),
            "target_future": torch.as_tensor(np.stack(sample["target_future"], axis=0).reshape(len(sample["target_future"]), -1), dtype=torch.long),
        }
