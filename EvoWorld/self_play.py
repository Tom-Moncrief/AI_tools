from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
import torch

from config import ACTION_STAY, CONTEXT_LEN, FUTURE_STEPS, TrainConfig, WorldConfig
from controllers import BaselineController
from genes import Genome
from tokenizer import WorldTokenizer
from world import ACTION_REPRODUCE, EvoWorld, AgentState


@dataclass
class EpisodeLog:
    observations: Dict[int, List[np.ndarray]]
    actions: Dict[int, List[int]]
    genomes: Dict[int, np.ndarray]
    returns: Dict[int, float]

def simulate_episode(
    world_config: WorldConfig | None = None,
    seed: int | None = None,
    controller: BaselineController | None = None,
    max_steps: int | None = None,
) -> EpisodeLog:
    rng = np.random.default_rng(seed)
    world = EvoWorld(config=world_config, seed=seed)
    controller = controller or BaselineController(rng)
    observations: Dict[int, List[np.ndarray]] = {}
    actions: Dict[int, List[int]] = {}

    for agent in world.alive_agents():
        observations[agent.agent_id] = [world.local_observation(agent)]
        actions[agent.agent_id] = []

    max_steps = max_steps or world.config.episode_length
    for _ in range(max_steps):
        if world.terminal():
            break
        step_actions: Dict[int, int] = {}
        alive_agents = list(world.alive_agents())
        for agent in alive_agents:
            observations.setdefault(agent.agent_id, [world.local_observation(agent)])
            actions.setdefault(agent.agent_id, [])
            action = controller.choose_action(world, agent, observations[agent.agent_id], actions[agent.agent_id])
            step_actions[agent.agent_id] = action
        world.step(step_actions)
        current_ids = {agent.agent_id for agent in world.alive_agents()}
        for aid, obs_list in list(observations.items()):
            agent = world.agents.get(aid)
            if agent is not None and agent.alive:
                obs_list.append(world.local_observation(agent))
            elif aid in current_ids:
                continue
            else:
                obs_list.append(np.zeros_like(obs_list[-1]))
        for aid, action in step_actions.items():
            actions.setdefault(aid, []).append(int(action))

    returns: Dict[int, float] = {}
    for aid, obs_list in observations.items():
        agent = world.agents.get(aid)
        if agent is None:
            returns[aid] = 0.0
            continue
        survival = min(len(obs_list), world.config.max_age) / world.config.max_age
        food_score = agent.food_eaten * 0.5
        birth_score = agent.births * 1.5
        alive_score = 1.0 if agent.alive else 0.0
        returns[aid] = float(survival + food_score + birth_score + alive_score)

    return EpisodeLog(observations=observations, actions=actions, genomes={aid: world.agents[aid].genome.to_vector() for aid in observations if aid in world.agents}, returns=returns)


@dataclass
class TrainingSample:
    observations: List[np.ndarray]
    actions: List[int]
    genome: np.ndarray
    target_next_obs: np.ndarray
    target_action: int
    target_value: float
    target_future: List[np.ndarray]


def build_samples(episodes: Sequence[EpisodeLog], tokenizer: WorldTokenizer) -> List[TrainingSample]:
    samples: List[TrainingSample] = []
    for episode in episodes:
        for aid, obs_list in episode.observations.items():
            act_list = episode.actions.get(aid, [])
            genome = episode.genomes.get(aid)
            if genome is None:
                continue
            for t in range(len(act_list)):
                start = max(0, t - tokenizer.context_len + 1)
                context_obs = obs_list[start : t + 1]
                context_actions = act_list[start:t]
                if len(context_obs) < 1:
                    continue
                next_obs = obs_list[t + 1] if t + 1 < len(obs_list) else obs_list[-1]
                future = obs_list[t + 1 : t + 1 + tokenizer.future_steps]
                if len(future) < tokenizer.future_steps:
                    future = future + [obs_list[-1]] * (tokenizer.future_steps - len(future))
                samples.append(
                    TrainingSample(
                        observations=context_obs,
                        actions=context_actions,
                        genome=genome,
                        target_next_obs=next_obs,
                        target_action=int(act_list[t]),
                        target_value=float(episode.returns.get(aid, 0.0)),
                        target_future=future,
                    )
                )
    return samples


class EvoDataset(torch.utils.data.Dataset):
    def __init__(self, samples: Sequence[TrainingSample], tokenizer: WorldTokenizer) -> None:
        self.samples = list(samples)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        encoded = self.tokenizer.encode_context(sample.observations, sample.actions, sample.genome)
        return {
            "observations": encoded.observations,
            "actions": encoded.actions,
            "step_mask": encoded.step_mask,
            "genome": encoded.genome,
            "target_next_obs": torch.as_tensor(sample.target_next_obs.reshape(-1), dtype=torch.long),
            "target_action": torch.as_tensor(sample.target_action, dtype=torch.long),
            "target_value": torch.as_tensor(sample.target_value, dtype=torch.float32),
            "target_future": torch.as_tensor(np.stack(sample.target_future, axis=0).reshape(len(sample.target_future), -1), dtype=torch.long),
        }


def collate_batch(batch: Sequence[dict]) -> dict:
    return {
        "observations": torch.stack([item["observations"] for item in batch], dim=0),
        "actions": torch.stack([item["actions"] for item in batch], dim=0),
        "step_mask": torch.stack([item["step_mask"] for item in batch], dim=0),
        "genome": torch.stack([item["genome"] for item in batch], dim=0),
        "target_next_obs": torch.stack([item["target_next_obs"] for item in batch], dim=0),
        "target_action": torch.stack([item["target_action"] for item in batch], dim=0),
        "target_value": torch.stack([item["target_value"] for item in batch], dim=0),
        "target_future": torch.stack([item["target_future"] for item in batch], dim=0),
    }
