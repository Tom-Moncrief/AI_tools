from __future__ import annotations

from dataclasses import dataclass, replace
import random

import numpy as np

from config import GENE_DIM


@dataclass
class Genome:
    vision_bias: float
    curiosity: float
    aggression: float
    sociality: float
    reproduction_drive: float
    memory_bias: float
    mutation_rate: float
    exploration_temp: float

    @classmethod
    def random(cls, rng: random.Random | None = None) -> "Genome":
        rng = rng or random
        return cls(
            vision_bias=rng.uniform(0.2, 1.2),
            curiosity=rng.uniform(0.0, 1.0),
            aggression=rng.uniform(0.0, 1.0),
            sociality=rng.uniform(0.0, 1.0),
            reproduction_drive=rng.uniform(0.0, 1.0),
            memory_bias=rng.uniform(0.0, 1.0),
            mutation_rate=rng.uniform(0.01, 0.15),
            exploration_temp=rng.uniform(0.3, 1.4),
        )

    def mutate(self, rng: random.Random | None = None, scale: float = 0.08) -> "Genome":
        rng = rng or random
        values = np.array(
            [
                self.vision_bias,
                self.curiosity,
                self.aggression,
                self.sociality,
                self.reproduction_drive,
                self.memory_bias,
                self.mutation_rate,
                self.exploration_temp,
            ],
            dtype=np.float32,
        )
        values += rng.normalvariate(0.0, scale) * np.ones_like(values)
        values[0] = float(np.clip(values[0], 0.1, 2.5))
        values[1:6] = np.clip(values[1:6], 0.0, 1.0)
        values[6] = float(np.clip(values[6], 0.005, 0.3))
        values[7] = float(np.clip(values[7], 0.1, 2.0))
        return Genome(*map(float, values.tolist()))

    def to_vector(self) -> np.ndarray:
        return np.asarray(
            [
                self.vision_bias,
                self.curiosity,
                self.aggression,
                self.sociality,
                self.reproduction_drive,
                self.memory_bias,
                self.mutation_rate,
                self.exploration_temp,
            ],
            dtype=np.float32,
        )

    @property
    def dim(self) -> int:
        return GENE_DIM
