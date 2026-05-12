from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from config import ACTION_REPRODUCE, ACTION_STAY
from world import EvoWorld, AgentState


class BaselineController:
    def __init__(self, rng: np.random.Generator | None = None) -> None:
        self.rng = rng or np.random.default_rng()

    def choose_action(self, world: EvoWorld, agent: AgentState, observations: Sequence[np.ndarray], actions: Sequence[int]) -> int:
        obs = observations[-1]
        size = obs.shape[0]
        center = size // 2
        food_positions = np.argwhere(obs == 1)
        if len(food_positions) > 0:
            target = food_positions[self.rng.integers(0, len(food_positions))]
            dy = int(target[0] - center)
            dx = int(target[1] - center)
            if abs(dx) > abs(dy):
                return 2 if dx > 0 else 4
            if dy != 0:
                return 3 if dy > 0 else 1
        if agent.energy >= world.config.min_reproduce_energy and self.rng.random() < agent.genome.reproduction_drive:
            return ACTION_REPRODUCE
        weights = np.asarray([0.12, 0.18, 0.2, 0.18, 0.18, 0.14], dtype=np.float32)
        weights += agent.genome.curiosity * np.asarray([0.1, 0.05, 0.1, 0.05, 0.1, 0.0], dtype=np.float32)
        weights += agent.genome.aggression * np.asarray([0.0, 0.15, -0.05, 0.15, -0.05, 0.0], dtype=np.float32)
        weights = np.clip(weights, 0.01, None)
        weights = weights / weights.sum()
        legal = world.legal_actions(agent)
        legal_weights = np.asarray([weights[a] for a in legal], dtype=np.float32)
        legal_weights = legal_weights / legal_weights.sum()
        return int(self.rng.choice(legal, p=legal_weights))


@dataclass
class HumanController:
    action: int = ACTION_STAY

    def set_action(self, action: int) -> None:
        self.action = int(action)

    def choose_action(self, world: EvoWorld, agent: AgentState, observations: Sequence[np.ndarray], actions: Sequence[int]) -> int:
        legal = world.legal_actions(agent)
        if self.action in legal:
            return self.action
        if ACTION_STAY in legal:
            return ACTION_STAY
        return legal[0] if legal else ACTION_STAY

