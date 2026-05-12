from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn

from config import ACTION_COUNT, DEFAULT_D_MODEL, FUTURE_STEPS, GENE_DIM, ModelConfig, OBS_VOCAB


@dataclass
class WorldModelOutput:
    next_obs_logits: torch.Tensor
    policy_logits: torch.Tensor
    value: torch.Tensor
    future_obs_logits: torch.Tensor
    hidden: torch.Tensor


class TransformerWorldModel(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.obs_vocab = self.config.obs_vocab
        self.action_count = self.config.action_count
        self.gene_dim = self.config.gene_dim
        self.context_len = self.config.context_len
        self.future_steps = self.config.future_steps
        self.obs_size = self.config.local_window
        self.cell_count = self.obs_size * self.obs_size

        self.obs_embed = nn.Embedding(self.obs_vocab, self.config.d_model)
        self.action_embed = nn.Embedding(self.action_count, self.config.d_model)
        self.cell_pos = nn.Parameter(torch.zeros(1, self.cell_count, self.config.d_model))
        self.step_pos = nn.Parameter(torch.zeros(1, self.context_len, self.config.d_model))
        self.genome_proj = nn.Linear(self.gene_dim, self.config.d_model)

        ff_dim = self.config.d_model * self.config.ff_mult
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.d_model,
            nhead=self.config.n_heads,
            dim_feedforward=ff_dim,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        try:
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.config.n_layers, enable_nested_tensor=False)
        except TypeError:
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.config.n_layers)
        self.norm = nn.LayerNorm(self.config.d_model)

        self.next_obs_head = nn.Linear(self.config.d_model, self.cell_count * self.obs_vocab)
        self.policy_head = nn.Linear(self.config.d_model, self.action_count)
        self.value_head = nn.Linear(self.config.d_model, 1)
        self.future_obs_head = nn.Linear(self.config.d_model, self.future_steps * self.cell_count * self.obs_vocab)
        nn.init.normal_(self.cell_pos, std=0.02)
        nn.init.normal_(self.step_pos, std=0.02)

    def _build_tokens(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        genome: torch.Tensor,
    ) -> torch.Tensor:
        if observations.dim() != 3:
            raise ValueError("observations must be [batch, steps, cells]")
        batch, steps, cells = observations.shape
        if steps > self.context_len:
            observations = observations[:, -self.context_len :, :]
            actions = actions[:, -self.context_len :]
            steps = self.context_len
        obs = self.obs_embed(observations.clamp(min=0, max=self.obs_vocab - 1))
        obs = obs + self.cell_pos.unsqueeze(1) + self.step_pos[:, :steps, :].unsqueeze(2)
        act = self.action_embed(actions.clamp(min=0, max=self.action_count - 1))
        act = act.unsqueeze(2) + self.step_pos[:, :steps, :].unsqueeze(2)
        tokens = torch.cat([obs, act], dim=2).reshape(batch, steps * (cells + 1), self.config.d_model)
        genome_bias = self.genome_proj(genome).unsqueeze(1)
        tokens = tokens + genome_bias
        return tokens

    def forward(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        genome: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
    ) -> WorldModelOutput:
        tokens = self._build_tokens(observations, actions, genome)
        if step_mask is not None:
            cell_count = self.cell_count + 1
            token_mask = ~step_mask.repeat_interleave(cell_count, dim=1)
        else:
            token_mask = None
        hidden = self.encoder(tokens, src_key_padding_mask=token_mask)
        hidden = self.norm(hidden)
        pooled = hidden[:, -1, :]
        next_obs_logits = self.next_obs_head(pooled).view(-1, self.cell_count, self.obs_vocab)
        policy_logits = self.policy_head(pooled)
        value = torch.tanh(self.value_head(pooled)).squeeze(-1)
        future_obs_logits = self.future_obs_head(pooled).view(-1, self.future_steps, self.cell_count, self.obs_vocab)
        return WorldModelOutput(
            next_obs_logits=next_obs_logits,
            policy_logits=policy_logits,
            value=value,
            future_obs_logits=future_obs_logits,
            hidden=pooled,
        )

    @torch.no_grad()
    def predict(self, observations: torch.Tensor, actions: torch.Tensor, genome: torch.Tensor, step_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        output = self.forward(observations, actions, genome, step_mask=step_mask)
        return {
            "next_obs": output.next_obs_logits.argmax(dim=-1),
            "policy": torch.softmax(output.policy_logits, dim=-1),
            "value": output.value,
            "future_obs": output.future_obs_logits.argmax(dim=-1),
            "future_logits": output.future_obs_logits,
        }
