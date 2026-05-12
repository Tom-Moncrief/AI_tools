import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("torch is not installed")

import torch

from config import ModelConfig, WorldConfig
from model import TransformerWorldModel
from tokenizer import WorldTokenizer
from world import EvoWorld


class TestModel(unittest.TestCase):
    def test_forward_shapes(self):
        world = EvoWorld(WorldConfig(initial_agents=1, initial_food=1), seed=4)
        agent = world.alive_agents()[0]
        obs = world.local_observation(agent)
        tokenizer = WorldTokenizer(obs_size=obs.shape[0])
        encoded = tokenizer.encode_context([obs], [0], agent.genome.to_vector())
        model = TransformerWorldModel(ModelConfig(local_window=obs.shape[0]))
        out = model(
            encoded.observations.unsqueeze(0),
            encoded.actions.unsqueeze(0),
            encoded.genome.unsqueeze(0),
            step_mask=encoded.step_mask.unsqueeze(0),
        )
        self.assertEqual(tuple(out.next_obs_logits.shape), (1, obs.size, 5))
        self.assertEqual(tuple(out.policy_logits.shape), (1, 6))
        self.assertEqual(tuple(out.future_obs_logits.shape), (1, 4, obs.size, 5))


if __name__ == "__main__":
    unittest.main()
