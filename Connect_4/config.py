from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np


ROWS = 6
COLS = 7
CONNECT_N = 4
DEFAULT_CONTEXT_LEN = 16
DEFAULT_FUTURE_STEPS = 3
DEFAULT_D_MODEL = 128
DEFAULT_N_LAYERS = 4
DEFAULT_N_HEADS = 4
DEFAULT_FF_MULT = 4
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_GAMES = 500
DEFAULT_CHECKPOINT_DIR = Path("checkpoints")
DEFAULT_CHECKPOINT_PATH = DEFAULT_CHECKPOINT_DIR / "futurelab_connect4.pt"


@dataclass(frozen=True)
class ModelConfig:
    rows: int = ROWS
    cols: int = COLS
    context_len: int = DEFAULT_CONTEXT_LEN
    future_steps: int = DEFAULT_FUTURE_STEPS
    d_model: int = DEFAULT_D_MODEL
    n_layers: int = DEFAULT_N_LAYERS
    n_heads: int = DEFAULT_N_HEADS
    ff_mult: int = DEFAULT_FF_MULT
    dropout: float = 0.1


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = DEFAULT_BATCH_SIZE
    max_games: int = DEFAULT_MAX_GAMES
    max_moves_per_game: int = ROWS * COLS
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    epochs: int = 4
    mixed_precision: bool = True
    smoke_games: int = 8
    smoke_batches: int = 4


@dataclass(frozen=True)
class RuntimeConfig:
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH
    use_cuda_if_available: bool = True
    ai_think_delay: float = 0.15
    window_width: int = 1280
    window_height: int = 720
    board_cell_size: int = 78
    side_panel_width: int = 420


def get_device(use_cuda_if_available: bool = True) -> torch.device:
    import torch

    if use_cuda_if_available and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_global_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
