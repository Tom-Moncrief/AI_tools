from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from config import COLS, ModelConfig, RuntimeConfig, get_device
from game import Connect4Board
from model import TransformerWorldModel
from tokenizer import BoardTokenizer


@dataclass
class AgentAnalysis:
    move: int
    policy_prob: float
    value: float
    confidence: float
    future_boards: List[np.ndarray]
    policy_entropy: float


class TransformerPolicyAgent:
    def __init__(
        self,
        model: TransformerWorldModel | None = None,
        tokenizer: BoardTokenizer | None = None,
        checkpoint_path: Path | None = None,
        device: torch.device | None = None,
        model_config: ModelConfig | None = None,
        runtime_config: RuntimeConfig | None = None,
    ) -> None:
        self.model_config = model_config or ModelConfig()
        self.runtime_config = runtime_config or RuntimeConfig()
        self.device = device or get_device()
        self.tokenizer = tokenizer or BoardTokenizer(context_len=self.model_config.context_len)
        self.model = model or TransformerWorldModel(self.model_config)
        self.model.to(self.device)
        self.model.eval()
        self.checkpoint_path = checkpoint_path or self.runtime_config.checkpoint_path
        self._warned_missing_checkpoint = False
        self.load_checkpoint(self.checkpoint_path)

    def load_checkpoint(self, path: Path) -> None:
        if not path.exists():
            if not self._warned_missing_checkpoint:
                print(f"[FutureLab Connect4] No checkpoint found at {path}. Using random transformer weights.")
                self._warned_missing_checkpoint = True
            return
        payload = torch.load(path, map_location=self.device)
        state_dict = payload.get("model_state_dict", payload)
        self.model.load_state_dict(state_dict, strict=False)
        print(f"[FutureLab Connect4] Loaded checkpoint from {path}")

    def _prepare_inputs(
        self,
        board: Connect4Board,
        board_history: Sequence[np.ndarray] | None = None,
        action_history: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        boards = list(board_history or [])
        actions = list(action_history or [])
        if not boards:
            boards = [board.to_array()]
        if len(boards) < len(actions) + 1:
            pad_count = len(actions) + 1 - len(boards)
            boards = [board.to_array() for _ in range(pad_count)] + boards
        if len(boards) > len(actions) + 1:
            boards = boards[-(len(actions) + 1) :]
        if len(actions) > len(boards) - 1:
            actions = actions[-(len(boards) - 1) :]
        if len(boards) != len(actions) + 1:
            boards = [board.to_array()]
            actions = []
        encoded = self.tokenizer.encode_context(boards, actions, context_len=self.model_config.context_len)
        board_tokens = encoded.board_tokens.unsqueeze(0).to(self.device)
        action_tokens = encoded.action_tokens.unsqueeze(0).to(self.device)
        step_mask = encoded.step_mask.unsqueeze(0).to(self.device)
        return board_tokens, action_tokens, step_mask

    @torch.no_grad()
    def analyze(
        self,
        board: Connect4Board,
        board_history: Sequence[np.ndarray] | None = None,
        action_history: Sequence[int] | None = None,
    ) -> Dict[str, torch.Tensor]:
        board_tokens, action_tokens, step_mask = self._prepare_inputs(board, board_history, action_history)
        output = self.model(board_tokens, action_tokens, step_mask=step_mask)
        policy = torch.softmax(output.policy_logits, dim=-1).squeeze(0)
        legal_moves = board.legal_moves()
        legal_mask = torch.zeros(COLS, device=self.device, dtype=torch.bool)
        legal_mask[legal_moves] = True
        masked_policy = policy.clone()
        masked_policy[~legal_mask] = 0.0
        if masked_policy.sum() > 0:
            masked_policy = masked_policy / masked_policy.sum()
        entropy = -(masked_policy.clamp_min(1e-8) * masked_policy.clamp_min(1e-8).log()).sum()
        return {
            "policy": masked_policy,
            "value": output.value.squeeze(0),
            "next_board_logits": output.next_board_logits.squeeze(0),
            "future_board_logits": output.future_board_logits.squeeze(0),
            "entropy": entropy,
            "legal_moves": torch.as_tensor(legal_moves, device=self.device),
        }

    @torch.no_grad()
    def choose_move(
        self,
        board: Connect4Board,
        board_history: Sequence[np.ndarray] | None = None,
        action_history: Sequence[int] | None = None,
        **_: object,
    ) -> int:
        analysis = self.analyze(board, board_history, action_history)
        policy = analysis["policy"].detach().cpu()
        move = int(torch.argmax(policy).item())
        if move not in board.legal_moves():
            legal = board.legal_moves()
            move = int(legal[0])
        return move

    @torch.no_grad()
    def policy_value(self, board: Connect4Board, board_history=None, action_history=None) -> tuple[torch.Tensor, torch.Tensor]:
        analysis = self.analyze(board, board_history, action_history)
        return analysis["policy"].detach().cpu(), analysis["value"].detach().cpu()
