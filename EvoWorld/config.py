from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np


WORLD_WIDTH = 24
WORLD_HEIGHT = 24
VISIBLE_RADIUS = 3
CONTEXT_LEN = 8
FUTURE_STEPS = 4
GENE_DIM = 8
OBS_VOCAB = 5
ACTION_COUNT = 6
DEFAULT_D_MODEL = 64
DEFAULT_N_LAYERS = 2
DEFAULT_N_HEADS = 4
DEFAULT_FF_MULT = 4
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 6
DEFAULT_EPISODES = 128
DEFAULT_MAX_STEPS = 180
DEFAULT_CHECKPOINT = Path("checkpoints/evoworld.pt")

ACTION_NAMES = {
    0: "stay",
    1: "up",
    2: "right",
    3: "down",
    4: "left",
    5: "reproduce",
}

ACTION_STAY = 0
ACTION_UP = 1
ACTION_RIGHT = 2
ACTION_DOWN = 3
ACTION_LEFT = 4
ACTION_REPRODUCE = 5


@dataclass(frozen=True)
class ModelConfig:
    obs_vocab: int = OBS_VOCAB
    action_count: int = ACTION_COUNT
    gene_dim: int = GENE_DIM
    context_len: int = CONTEXT_LEN
    future_steps: int = FUTURE_STEPS
    d_model: int = DEFAULT_D_MODEL
    n_layers: int = DEFAULT_N_LAYERS
    n_heads: int = DEFAULT_N_HEADS
    ff_mult: int = DEFAULT_FF_MULT
    dropout: float = 0.1
    local_window: int = VISIBLE_RADIUS * 2 + 1


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = DEFAULT_BATCH_SIZE
    epochs: int = DEFAULT_EPOCHS
    episodes: int = DEFAULT_EPISODES
    max_steps: int = DEFAULT_MAX_STEPS
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    mixed_precision: bool = True


@dataclass(frozen=True)
class WorldConfig:
    width: int = WORLD_WIDTH
    height: int = WORLD_HEIGHT
    initial_agents: int = 24
    initial_food: int = 80
    food_spawn_rate: float = 0.08
    max_food: int = 220
    food_energy: float = 18.0
    move_cost: float = 1.2
    idle_cost: float = 0.5
    reproduce_cost: float = 12.0
    max_energy: float = 120.0
    min_reproduce_energy: float = 42.0
    max_age: int = 260
    mutation_std: float = 0.08
    episode_length: int = DEFAULT_MAX_STEPS
    vision_radius: int = VISIBLE_RADIUS


def get_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
