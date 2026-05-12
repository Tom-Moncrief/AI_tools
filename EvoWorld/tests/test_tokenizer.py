import unittest

import numpy as np
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("torch is not installed")

from config import GENE_DIM, WorldConfig
from tokenizer import WorldTokenizer
from world import EvoWorld


class TestTokenizer(unittest.TestCase):
    def test_encode_context_shapes(self):
        world = EvoWorld(WorldConfig(initial_agents=1, initial_food=1), seed=3)
        agent = world.alive_agents()[0]
        obs = world.local_observation(agent)
        tokenizer = WorldTokenizer(obs_size=obs.shape[0], context_len=8, future_steps=4)
        encoded = tokenizer.encode_context([obs], [0], agent.genome.to_vector())
        self.assertEqual(tuple(encoded.observations.shape), (8, obs.size))
        self.assertEqual(tuple(encoded.actions.shape), (8,))
        self.assertEqual(tuple(encoded.step_mask.shape), (8,))
        self.assertEqual(tuple(encoded.genome.shape), (GENE_DIM,))


if __name__ == "__main__":
    unittest.main()
