from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch

from config import COLS
from game import Connect4Board, PLAYER_ONE, PLAYER_TWO
from model import TransformerWorldModel
from tokenizer import BoardTokenizer
from .transformer_agent import AgentAnalysis, TransformerPolicyAgent


class ImaginationAgent:
    def __init__(
        self,
        policy_agent: TransformerPolicyAgent,
        tokenizer: BoardTokenizer | None = None,
    ) -> None:
        self.policy_agent = policy_agent
        self.model = policy_agent.model
        self.tokenizer = tokenizer or policy_agent.tokenizer

    @torch.no_grad()
    def evaluate_moves(
        self,
        board: Connect4Board,
        board_history: Sequence[np.ndarray] | None = None,
        action_history: Sequence[int] | None = None,
        current_player: int | None = None,
    ) -> List[AgentAnalysis]:
        analysis = self.policy_agent.analyze(board, board_history, action_history)
        policy = analysis["policy"].detach().cpu()
        player_to_move = current_player
        if player_to_move is None:
            player_to_move = PLAYER_ONE if len(action_history or []) % 2 == 0 else PLAYER_TWO
        candidates: List[AgentAnalysis] = []
        for move in board.legal_moves():
            child = board.clone()
            child.drop_piece(move, player_to_move)
            child_history_boards = list(board_history or [board.to_array()]) + [child.to_array()]
            child_history_actions = list(action_history or []) + [move]
            child_analysis = self.policy_agent.analyze(
                child,
                child_history_boards,
                child_history_actions,
            )
            future_logits = child_analysis["future_board_logits"].detach().cpu()
            future_boards = self._decode_future_boards(future_logits, child)
            policy_prob = float(policy[move].item())
            confidence = self._confidence_from_logits(future_logits)
            candidate_value = float(child_analysis["value"].detach().cpu().item())
            candidates.append(
                AgentAnalysis(
                    move=move,
                    policy_prob=policy_prob,
                    value=candidate_value,
                    confidence=confidence,
                    future_boards=future_boards,
                    policy_entropy=float(child_analysis["entropy"].item()),
                )
            )
        candidates.sort(key=lambda item: (item.value + item.policy_prob + item.confidence), reverse=True)
        return candidates[:3]

    def _confidence_from_logits(self, future_logits: torch.Tensor) -> float:
        probs = torch.softmax(future_logits, dim=-1)
        entropy = -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(dim=-1).mean().item()
        max_entropy = np.log(3.0)
        conf = 1.0 - min(1.0, entropy / max_entropy)
        return float(conf)

    def _decode_future_boards(self, future_logits: torch.Tensor, first_board: Connect4Board) -> List[np.ndarray]:
        boards: List[np.ndarray] = []
        current = first_board.clone()
        future_steps = min(future_logits.shape[0], 3)
        for step in range(future_steps):
            decoded = torch.argmax(future_logits[step], dim=-1).view(current.grid.shape).cpu().numpy().astype(np.int8)
            boards.append(decoded)
            current = Connect4Board.from_array(decoded)
        return boards

    def choose_move(self, board: Connect4Board, board_history=None, action_history=None, **kwargs: object) -> int:
        candidates = self.evaluate_moves(
            board,
            board_history,
            action_history,
            current_player=kwargs.get("current_player"),
        )
        if not candidates:
            legal = board.legal_moves()
            return int(legal[0])
        return int(candidates[0].move)
