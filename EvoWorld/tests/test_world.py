import unittest

from config import WorldConfig
from genes import Genome
from world import EvoWorld, ACTION_STAY


class TestWorld(unittest.TestCase):
    def test_world_initializes(self):
        world = EvoWorld(WorldConfig(), seed=1)
        self.assertGreater(len(world.alive_agents()), 0)
        self.assertEqual(world.width, WorldConfig().width)

    def test_step_runs(self):
        world = EvoWorld(WorldConfig(initial_agents=1, initial_food=4), seed=2)
        agent = world.alive_agents()[0]
        records = world.step({agent.agent_id: ACTION_STAY})
        self.assertEqual(len(records), 1)

    def test_snapshot_includes_social_data(self):
        world = EvoWorld(WorldConfig(initial_agents=2, initial_food=2), seed=3)
        snapshot = world.snapshot()
        self.assertIn("interaction_links", snapshot)
        self.assertIn("recent_interactions", snapshot)
        self.assertIn("relationship_links", snapshot)
        self.assertIn("avg_cooperation_given", snapshot["metrics"])

    def test_agent_trail_tracks_motion(self):
        world = EvoWorld(WorldConfig(initial_agents=1, initial_food=0), seed=4)
        agent = world.alive_agents()[0]
        start_trail = list(agent.trail)
        world.step({agent.agent_id: ACTION_STAY})
        self.assertGreaterEqual(len(agent.trail), len(start_trail))
        self.assertEqual(agent.trail[-1], (agent.x, agent.y))


if __name__ == "__main__":
    unittest.main()
