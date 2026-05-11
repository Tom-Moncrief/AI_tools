from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn

from config import COLS, ModelConfig, ROWS


@dataclass
class WorldModelOutput:
    next_board_logits: torch.Tensor
    policy_logits: torch.Tensor
    value: torch.Tensor
    future_board_logits: torch.Tensor
    hidden: torch.Tensor


class TransformerWorldModel(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.rows = self.config.rows
        self.cols = self.config.cols
        self.context_len = self.config.context_len
        self.future_steps = self.config.future_steps
        self.board_vocab = 3
        self.action_vocab = self.cols + 1
        self.tokens_per_step = self.rows * self.cols + 1

        self.board_embed = nn.Embedding(self.board_vocab, self.config.d_model)
        self.action_embed = nn.Embedding(self.action_vocab, self.config.d_model)
        self.cell_pos_embed = nn.Parameter(torch.zeros(1, self.rows * self.cols, self.config.d_model))
        self.step_pos_embed = nn.Parameter(torch.zeros(1, self.context_len, self.config.d_model))
        self.action_pos_embed = nn.Parameter(torch.zeros(1, 1, self.config.d_model))

        ff_dim = self.config.d_model * self.config.ff_mult
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.d_model,
            nhead=self.config.n_heads,
            dim_feedforward=ff_dim,
            dropout=self.config.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        try:
            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=self.config.n_layers,
                enable_nested_tensor=False,
            )
        except TypeError:
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.config.n_layers)
        self.norm = nn.LayerNorm(self.config.d_model)
        self.next_board_head = nn.Linear(self.config.d_model, self.rows * self.cols * 3)
        self.policy_head = nn.Linear(self.config.d_model, self.cols)
        self.value_head = nn.Linear(self.config.d_model, 1)
        self.future_board_head = nn.Linear(self.config.d_model, self.future_steps * self.rows * self.cols * 3)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.cell_pos_embed, std=0.02)
        nn.init.normal_(self.step_pos_embed, std=0.02)
        nn.init.normal_(self.action_pos_embed, std=0.02)

    def _build_embeddings(
        self,
        board_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if board_tokens.dim() != 3:
            raise ValueError("board_tokens must have shape [batch, steps, cells]")
        batch, steps, cells = board_tokens.shape
        if steps > self.context_len:
            board_tokens = board_tokens[:, -self.context_len :, :]
            action_tokens = action_tokens[:, -self.context_len :]
            steps = self.context_len

        board_emb = self.board_embed(board_tokens)
        board_emb = board_emb + self.cell_pos_embed.unsqueeze(1) + self.step_pos_embed[:, :steps, :].unsqueeze(2)

        action_emb = self.action_embed(action_tokens.clamp(min=0, max=self.action_vocab - 1))
        action_emb = action_emb.unsqueeze(2) + self.action_pos_embed.unsqueeze(1) + self.step_pos_embed[:, :steps, :].unsqueeze(2)

        tokens = torch.cat([board_emb, action_emb], dim=2)
        tokens = tokens.reshape(batch, steps * self.tokens_per_step, self.config.d_model)
        if step_mask is None:
            return tokens
        token_mask = step_mask.repeat_interleave(self.tokens_per_step, dim=1)
        tokens = tokens.masked_fill(~token_mask.unsqueeze(-1), 0.0)
        return tokens

    def forward(
        self,
        board_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
    ) -> WorldModelOutput:
        x = self._build_embeddings(board_tokens, action_tokens, step_mask=step_mask)
        if step_mask is not None:
            token_mask = ~step_mask.repeat_interleave(self.tokens_per_step, dim=1)
        else:
            token_mask = None
        x = self.encoder(x, src_key_padding_mask=token_mask)
        x = self.norm(x)
        pooled = x[:, -1, :]
        next_board_logits = self.next_board_head(pooled).view(-1, self.rows * self.cols, 3)
        policy_logits = self.policy_head(pooled)
        value = torch.tanh(self.value_head(pooled)).squeeze(-1)
        future_board_logits = self.future_board_head(pooled).view(-1, self.future_steps, self.rows * self.cols, 3)
        return WorldModelOutput(
            next_board_logits=next_board_logits,
            policy_logits=policy_logits,
            value=value,
            future_board_logits=future_board_logits,
            hidden=pooled,
        )

    @torch.no_grad()
    def predict_board_tokens(
        self,
        board_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        output = self.forward(board_tokens, action_tokens, step_mask=step_mask)
        return {
            "next_board": output.next_board_logits.argmax(dim=-1),
            "policy": torch.softmax(output.policy_logits, dim=-1),
            "value": output.value,
            "future_boards": output.future_board_logits.argmax(dim=-1),
            "future_logits": output.future_board_logits,
        }
