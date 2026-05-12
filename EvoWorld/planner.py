from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import torch

from config import ACTION_STAY, ACTION_COUNT, ACTION_NAMES
from model import TransformerWorldModel
from tokenizer import WorldTokenizer
from world import EvoWorld, AgentState


@dataclass
class PlanningResult:
    action: int
    score: float
    policy_prob: float
    value: float
    confidence: float
    imagined_futures: List[np.ndarray]


class TransformerPlanner:
    def __init__(
        self,
        model: TransformerWorldModel,
        tokenizer: WorldTokenizer,
        device: str = "cpu",
        rollout_depth: int = 4,
        rollouts_per_action: int = 8,
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.rollout_depth = rollout_depth
        self.rollouts_per_action = rollouts_per_action

    def choose_action(
        self,
        world: EvoWorld,
        agent: AgentState,
        observations: Sequence[np.ndarray],
        actions: Sequence[int],
    ) -> PlanningResult:
        legal = world.legal_actions(agent)
        if not legal:
            return PlanningResult(ACTION_STAY, 0.0, 0.0, 0.0, 0.0, [])

        candidates: List[PlanningResult] = []
        for action in legal:
            rollout_scores: List[float] = []
            rollout_conf: List[float] = []
            imaginations: List[np.ndarray] = []
            for _ in range(self.rollouts_per_action):
                score, confidence, futures = self._rollout(world, agent, observations, actions, action)
                rollout_scores.append(score)
                rollout_conf.append(confidence)
                if not imaginations:
                    imaginations = futures
            candidates.append(
                PlanningResult(
                    action=action,
                    score=float(np.mean(rollout_scores)),
                    policy_prob=1.0 / max(1, len(legal)),
                    value=float(np.mean(rollout_scores)),
                    confidence=float(np.mean(rollout_conf)),
                    imagined_futures=imaginations,
                )
            )
        candidates.sort(key=lambda item: item.score, reverse=True)
        return candidates[0]

    def _rollout(
        self,
        world: EvoWorld,
        agent: AgentState,
        observations: Sequence[np.ndarray],
        actions: Sequence[int],
        first_action: int,
    ) -> tuple[float, float, List[np.ndarray]]:
        obs_hist = list(observations)
        act_hist = list(actions)
        current_action = first_action
        total_score = 0.0
        total_conf = 0.0
        futures: List[np.ndarray] = []

        for depth in range(self.rollout_depth):
            encoded = self.tokenizer.encode_context(obs_hist, act_hist, agent.genome.to_vector())
            obs = encoded.observations.unsqueeze(0).to(self.device)
            acts = encoded.actions.unsqueeze(0).to(self.device)
            genome = encoded.genome.unsqueeze(0).to(self.device)
            mask = encoded.step_mask.unsqueeze(0).to(self.device)
            with torch.no_grad():
                pred = self.model.predict(obs, acts, genome, step_mask=mask)
            next_obs = pred["next_obs"][0].detach().cpu().numpy().reshape(self.tokenizer.obs_size, self.tokenizer.obs_size)
            policy = pred["policy"][0]
            value = float(pred["value"][0].item())
            confidence = float(policy.max().item())
            futures.append(next_obs)
            total_score += value * (0.95**depth)
            total_conf += confidence
            obs_hist = [*obs_hist, next_obs]
            act_hist = [*act_hist, current_action]
            current_action = int(torch.argmax(policy).item())
            if current_action not in world.legal_actions(agent):
                current_action = ACTION_STAY

        return total_score, total_conf / max(1, self.rollout_depth), futures
