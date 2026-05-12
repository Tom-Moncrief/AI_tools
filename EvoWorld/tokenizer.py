from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch

from config import ACTION_COUNT, CONTEXT_LEN, FUTURE_STEPS, GENE_DIM, OBS_VOCAB
from world import AgentState


@dataclass
class EncodedContext:
    observations: torch.LongTensor
    actions: torch.LongTensor
    step_mask: torch.BoolTensor
    genome: torch.FloatTensor


class WorldTokenizer:
    def __init__(
        self,
        obs_size: int,
        context_len: int = CONTEXT_LEN,
        future_steps: int = FUTURE_STEPS,
        gene_dim: int = GENE_DIM,
    ) -> None:
        self.obs_size = obs_size
        self.context_len = context_len
        self.future_steps = future_steps
        self.gene_dim = gene_dim

    def obs_to_tokens(self, obs: np.ndarray) -> torch.LongTensor:
        return torch.as_tensor(obs.reshape(-1), dtype=torch.long)

    def tokens_to_obs(self, tokens: torch.Tensor, size: int | None = None) -> np.ndarray:
        size = size or self.obs_size
        return torch.as_tensor(tokens, dtype=torch.long).view(size, size).cpu().numpy().astype(np.int8)

    def encode_context(
        self,
        observations: Sequence[np.ndarray],
        actions: Sequence[int],
        genome: np.ndarray | Sequence[float],
    ) -> EncodedContext:
        if len(observations) == 0:
            raise ValueError("Need at least one observation")
        if len(observations) == len(actions):
            if len(actions) > 0 and actions[-1] != 0:
                raise ValueError("Expected a terminal placeholder action when observations and actions are the same length")
            actions = actions[:-1]
        elif len(observations) != len(actions) + 1:
            raise ValueError("Expected observations to contain one more entry than actions")

        obs_tokens = [self.obs_to_tokens(obs) for obs in observations[-self.context_len :]]
        act_tokens = [0] + list(actions[-(self.context_len - 1) :]) if self.context_len > 0 else []

        step_mask = torch.ones(len(obs_tokens), dtype=torch.bool)
        if len(obs_tokens) < self.context_len:
            pad = self.context_len - len(obs_tokens)
            zero_obs = torch.zeros((pad, self.obs_size * self.obs_size), dtype=torch.long)
            obs_tokens = [*zero_obs] + obs_tokens
            act_tokens = [0] * pad + act_tokens
            step_mask = torch.cat([torch.zeros(pad, dtype=torch.bool), step_mask], dim=0)
        else:
            obs_tokens = obs_tokens[-self.context_len :]
            act_tokens = act_tokens[-self.context_len :]
            step_mask = step_mask[-self.context_len :]

        observations_tensor = torch.stack([torch.as_tensor(t, dtype=torch.long) for t in obs_tokens], dim=0)
        actions_tensor = torch.as_tensor(act_tokens, dtype=torch.long)
        genome_tensor = torch.as_tensor(np.asarray(genome, dtype=np.float32), dtype=torch.float32)
        return EncodedContext(
            observations=observations_tensor,
            actions=actions_tensor,
            step_mask=step_mask,
            genome=genome_tensor,
        )
