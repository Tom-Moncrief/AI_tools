from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from config import ACTION_NAMES, DEFAULT_CHECKPOINT, ModelConfig, WorldConfig, get_device, set_seed
from model import TransformerWorldModel
from planner import TransformerPlanner
from self_play import BaselineController
from tokenizer import WorldTokenizer
from world import EvoWorld, ACTION_STAY


def load_model(checkpoint_path: Path, device: str) -> TransformerWorldModel:
    model = TransformerWorldModel(ModelConfig()).to(device)
    if checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location=device)
        state_dict = payload.get("model_state_dict", payload)
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded checkpoint from {checkpoint_path}")
    else:
        print(f"No checkpoint found at {checkpoint_path}; running with random weights.")
    model.eval()
    return model


def run(
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    steps: int = 200,
    seed: int = 7,
    delay: float = 0.1,
    planner_rollouts: int = 6,
    planner_depth: int = 4,
) -> None:
    set_seed(seed)
    device = get_device()
    model = load_model(checkpoint_path, device)
    tokenizer = WorldTokenizer(obs_size=ModelConfig().local_window, context_len=ModelConfig().context_len, future_steps=ModelConfig().future_steps)
    planner = TransformerPlanner(model, tokenizer, device=device, rollout_depth=planner_depth, rollouts_per_action=planner_rollouts)
    fallback = BaselineController()
    world = EvoWorld(WorldConfig(), seed=seed)
    histories = {agent.agent_id: [world.local_observation(agent)] for agent in world.alive_agents()}
    action_histories = {agent.agent_id: [] for agent in world.alive_agents()}

    for step in range(steps):
        if world.terminal():
            break
        decisions = {}
        for agent in world.alive_agents():
            histories.setdefault(agent.agent_id, [world.local_observation(agent)])
            action_histories.setdefault(agent.agent_id, [])
            try:
                result = planner.choose_action(world, agent, histories[agent.agent_id], action_histories[agent.agent_id])
                action = result.action
            except Exception:
                action = fallback.choose_action(world, agent, histories[agent.agent_id], action_histories[agent.agent_id])
            if action not in world.legal_actions(agent):
                action = ACTION_STAY
            decisions[agent.agent_id] = action
        world.step(decisions)
        for agent in world.alive_agents():
            histories.setdefault(agent.agent_id, []).append(world.local_observation(agent))
        for aid, action in decisions.items():
            action_histories.setdefault(aid, []).append(action)
        print(f"\nStep {step}")
        print(world.render_ascii(view=min(24, world.width)))
        print(f"Alive agents: {len(world.alive_agents())}")
        if delay > 0:
            time.sleep(delay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EvoWorld inference")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--delay", type=float, default=0.1)
    parser.add_argument("--rollouts", type=int, default=6)
    parser.add_argument("--depth", type=int, default=4)
    args = parser.parse_args()
    run(
        checkpoint_path=args.checkpoint,
        steps=args.steps,
        seed=args.seed,
        delay=args.delay,
        planner_rollouts=args.rollouts,
        planner_depth=args.depth,
    )


if __name__ == "__main__":
    main()
