import unittest

from config import WorldConfig
from world import ACTION_REPRODUCE, EvoWorld


class TestLineage(unittest.TestCase):
    def test_birth_tracks_parent_generation_and_root(self):
        world = EvoWorld(WorldConfig(initial_agents=1, initial_food=0), seed=5)
        agent = world.alive_agents()[0]
        agent.energy = world.config.min_reproduce_energy + 20
        world.step({agent.agent_id: ACTION_REPRODUCE})
        children = [item for item in world.agents.values() if item.parent_id == agent.agent_id]
        self.assertEqual(len(children), 1)
        child = children[0]
        self.assertEqual(child.generation, agent.generation + 1)
        self.assertEqual(child.root_id, agent.root_id if agent.root_id is not None else agent.agent_id)
        metrics = world.population_metrics()
        self.assertGreaterEqual(metrics["births"], 1)
        self.assertGreaterEqual(len(metrics["lineages"]), 1)


if __name__ == "__main__":
    unittest.main()
