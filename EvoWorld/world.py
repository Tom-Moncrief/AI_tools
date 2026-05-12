from __future__ import annotations

from dataclasses import dataclass, field
import copy
import math
import random
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from config import ACTION_COUNT, WorldConfig
from genes import Genome


EMPTY = 0
FOOD = 1
WALL = 2
SELF = 3
OTHER = 4


ACTION_STAY = 0
ACTION_UP = 1
ACTION_RIGHT = 2
ACTION_DOWN = 3
ACTION_LEFT = 4
ACTION_REPRODUCE = 5

MOVE_DELTAS = {
    ACTION_STAY: (0, 0),
    ACTION_UP: (0, -1),
    ACTION_RIGHT: (1, 0),
    ACTION_DOWN: (0, 1),
    ACTION_LEFT: (-1, 0),
    ACTION_REPRODUCE: (0, 0),
}


@dataclass
class AgentState:
    agent_id: int
    x: int
    y: int
    energy: float
    age: int
    genome: Genome
    parent_id: int | None = None
    generation: int = 0
    root_id: int | None = None
    birth_step: int = 0
    death_step: int | None = None
    alive: bool = True
    births: int = 0
    food_eaten: int = 0
    distance_travelled: int = 0
    cooperation_given: float = 0.0
    cooperation_received: float = 0.0
    encounters: int = 0
    trail: List[tuple[int, int]] = field(default_factory=list)

    def clone(self) -> "AgentState":
        return copy.deepcopy(self)


@dataclass
class StepRecord:
    agent_id: int
    observation: np.ndarray
    action: int
    reward: float
    done: bool
    genome: np.ndarray
    energy: float
    age: int


@dataclass
class InteractionRecord:
    source_id: int
    target_id: int
    kind: str
    amount: float
    distance: int
    source_energy: float
    target_energy: float


class EvoWorld:
    def __init__(self, config: WorldConfig | None = None, seed: int | None = None) -> None:
        self.config = config or WorldConfig()
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.width = self.config.width
        self.height = self.config.height
        self.grid = np.zeros((self.height, self.width), dtype=np.int8)
        self.step_count = 0
        self.next_agent_id = 1
        self.agents: Dict[int, AgentState] = {}
        self.history: List[StepRecord] = []
        self.last_interactions: List[InteractionRecord] = []
        self.relationships: Dict[tuple[int, int], dict] = {}
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng.seed(seed)
            self.np_rng = np.random.default_rng(seed)
        self.grid.fill(EMPTY)
        self.step_count = 0
        self.next_agent_id = 1
        self.agents = {}
        self.history = []
        self.last_interactions = []
        self.relationships = {}
        self._seed_food(self.config.initial_food)
        for _ in range(self.config.initial_agents):
            self.spawn_agent()

    def clone(self) -> "EvoWorld":
        return copy.deepcopy(self)

    def _random_empty_cell(self) -> tuple[int, int] | None:
        empties = np.argwhere(self.grid == EMPTY)
        if len(empties) == 0:
            return None
        idx = int(self.rng.random() * len(empties))
        y, x = empties[idx]
        return int(x), int(y)

    def _seed_food(self, count: int) -> None:
        for _ in range(count):
            cell = self._random_empty_cell()
            if cell is None:
                return
            x, y = cell
            self.grid[y, x] = FOOD

    def spawn_agent(
        self,
        genome: Genome | None = None,
        x: int | None = None,
        y: int | None = None,
        energy: float | None = None,
        parent_id: int | None = None,
        generation: int = 0,
        root_id: int | None = None,
        birth_step: int | None = None,
    ) -> AgentState | None:
        if x is None or y is None:
            cell = self._random_empty_cell()
            if cell is None:
                return None
            x, y = cell
        genome = genome or Genome.random(self.rng)
        agent_id = self.next_agent_id
        agent = AgentState(
            agent_id=agent_id,
            x=x,
            y=y,
            energy=energy if energy is not None else self.rng.uniform(30.0, 60.0),
            age=0,
            genome=genome,
            parent_id=parent_id,
            generation=generation,
            root_id=root_id if root_id is not None else agent_id,
            birth_step=self.step_count if birth_step is None else birth_step,
            trail=[(x, y)],
        )
        self.agents[agent.agent_id] = agent
        self.next_agent_id += 1
        return agent

    def alive_agents(self) -> List[AgentState]:
        return [agent for agent in self.agents.values() if agent.alive]

    def agent_at(self, x: int, y: int, ignore_id: int | None = None) -> AgentState | None:
        for agent in self.alive_agents():
            if ignore_id is not None and agent.agent_id == ignore_id:
                continue
            if agent.x == x and agent.y == y:
                return agent
        return None

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def local_observation(self, agent: AgentState) -> np.ndarray:
        radius = self.config.vision_radius
        size = radius * 2 + 1
        obs = np.full((size, size), EMPTY, dtype=np.int8)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                wx = agent.x + dx
                wy = agent.y + dy
                sy = dy + radius
                sx = dx + radius
                if not self.in_bounds(wx, wy):
                    obs[sy, sx] = WALL
                elif self.grid[wy, wx] == FOOD:
                    obs[sy, sx] = FOOD
                elif wx == agent.x and wy == agent.y:
                    obs[sy, sx] = SELF
                elif self.agent_at(wx, wy, ignore_id=agent.agent_id) is not None:
                    obs[sy, sx] = OTHER
        return obs

    def agent_features(self, agent: AgentState) -> np.ndarray:
        return np.asarray(
            [
                agent.energy / max(self.config.max_energy, 1.0),
                agent.age / max(self.config.max_age, 1.0),
                agent.births / 12.0,
                agent.food_eaten / 24.0,
                agent.distance_travelled / 120.0,
            ],
            dtype=np.float32,
        )

    def legal_actions(self, agent: AgentState) -> List[int]:
        actions = [ACTION_STAY, ACTION_UP, ACTION_RIGHT, ACTION_DOWN, ACTION_LEFT]
        if agent.energy >= self.config.min_reproduce_energy:
            actions.append(ACTION_REPRODUCE)
        return actions

    def _cell_free(self, x: int, y: int, ignore_id: int | None = None) -> bool:
        return self.in_bounds(x, y) and self.agent_at(x, y, ignore_id=ignore_id) is None

    def _move_agent(self, agent: AgentState, action: int) -> None:
        dx, dy = MOVE_DELTAS.get(action, (0, 0))
        nx = agent.x + dx
        ny = agent.y + dy
        if action == ACTION_STAY:
            agent.energy -= self.config.idle_cost
            return
        if action == ACTION_REPRODUCE:
            self._reproduce(agent)
            agent.energy -= self.config.reproduce_cost
            return
        if not self._cell_free(nx, ny, ignore_id=agent.agent_id):
            agent.energy -= self.config.move_cost * 1.5
            return
        agent.x = nx
        agent.y = ny
        agent.energy -= self.config.move_cost
        agent.distance_travelled += 1

    def _reproduce(self, agent: AgentState) -> None:
        if agent.energy < self.config.min_reproduce_energy:
            return
        empty_neighbors = []
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nx = agent.x + dx
            ny = agent.y + dy
            if self._cell_free(nx, ny, ignore_id=agent.agent_id):
                empty_neighbors.append((nx, ny))
        if not empty_neighbors:
            return
        child_x, child_y = self.rng.choice(empty_neighbors)
        child_energy = agent.energy * 0.5
        agent.energy *= 0.5
        child = self.spawn_agent(
            genome=agent.genome.mutate(self.rng, scale=self.config.mutation_std),
            x=child_x,
            y=child_y,
            energy=child_energy,
            parent_id=agent.agent_id,
            generation=agent.generation + 1,
            root_id=agent.root_id if agent.root_id is not None else agent.agent_id,
            birth_step=self.step_count,
        )
        if child is not None:
            agent.births += 1

    def _consume_food(self, agent: AgentState) -> float:
        if self.grid[agent.y, agent.x] == FOOD:
            self.grid[agent.y, agent.x] = EMPTY
            agent.energy = min(self.config.max_energy, agent.energy + self.config.food_energy)
            agent.food_eaten += 1
            return self.config.food_energy
        return 0.0

    def _resolve_interactions(self) -> List[InteractionRecord]:
        events: List[InteractionRecord] = []
        alive = sorted(self.alive_agents(), key=lambda item: item.agent_id)
        for idx, source in enumerate(alive):
            for target in alive[idx + 1 :]:
                distance = abs(source.x - target.x) + abs(source.y - target.y)
                if distance > 1:
                    continue
                source.encounters += 1
                target.encounters += 1
                social_bias = (source.genome.sociality + target.genome.sociality) * 0.5
                lineage_bonus = 1.0 if source.root_id == target.root_id else 0.0
                coop_probability = min(0.85, 0.12 + 0.45 * social_bias + 0.2 * lineage_bonus)
                if self.rng.random() > coop_probability:
                    continue
                source_before = float(source.energy)
                target_before = float(target.energy)
                richer, poorer = (source, target) if source.energy >= target.energy else (target, source)
                gap = richer.energy - poorer.energy
                if gap <= 1.0:
                    amount = min(1.0, richer.energy * 0.02)
                else:
                    amount = min(gap * 0.25, richer.energy * (0.03 + 0.05 * social_bias))
                if amount <= 0:
                    continue
                richer.energy -= amount
                poorer.energy = min(self.config.max_energy, poorer.energy + amount)
                richer.cooperation_given += amount
                poorer.cooperation_received += amount
                key = (min(source.agent_id, target.agent_id), max(source.agent_id, target.agent_id))
                rel = self.relationships.setdefault(
                    key,
                    {
                        "source_id": key[0],
                        "target_id": key[1],
                        "cooperation": 0.0,
                        "events": 0,
                        "last_step": self.step_count,
                        "same_lineage": bool(source.root_id == target.root_id),
                    },
                )
                rel["cooperation"] += float(amount)
                rel["events"] += 1
                rel["last_step"] = self.step_count
                rel["same_lineage"] = rel["same_lineage"] or bool(source.root_id == target.root_id)
                events.append(
                    InteractionRecord(
                        source_id=source.agent_id,
                        target_id=target.agent_id,
                        kind="cooperate",
                        amount=float(amount),
                        distance=distance,
                        source_energy=source_before,
                        target_energy=target_before,
                    )
                )
        return events

    def _spawn_food(self) -> None:
        if int((self.grid == FOOD).sum()) >= self.config.max_food:
            return
        if self.rng.random() > self.config.food_spawn_rate:
            return
        cell = self._random_empty_cell()
        if cell is None:
            return
        x, y = cell
        self.grid[y, x] = FOOD

    def step(self, actions: Dict[int, int]) -> List[StepRecord]:
        records: List[StepRecord] = []
        for agent in list(self.alive_agents()):
            obs = self.local_observation(agent)
            action = int(actions.get(agent.agent_id, ACTION_STAY))
            if action not in self.legal_actions(agent):
                action = ACTION_STAY
            self._move_agent(agent, action)
            reward = self._consume_food(agent)
            agent.age += 1
            agent.trail.append((agent.x, agent.y))
            if len(agent.trail) > 20:
                agent.trail = agent.trail[-20:]
            done = False
            if agent.energy <= 0 or agent.age >= self.config.max_age:
                agent.alive = False
                agent.death_step = self.step_count
                done = True
            records.append(
                StepRecord(
                    agent_id=agent.agent_id,
                    observation=obs,
                    action=action,
                    reward=reward,
                    done=done,
                    genome=agent.genome.to_vector(),
                    energy=agent.energy,
                    age=agent.age,
                )
            )
            self.history.append(records[-1])
        self.last_interactions = self._resolve_interactions()
        self.step_count += 1
        self._spawn_food()
        return records

    def terminal(self) -> bool:
        return self.step_count >= self.config.episode_length or len(self.alive_agents()) == 0

    def agent_summary(self, agent: AgentState) -> dict:
        return {
            "agent_id": agent.agent_id,
            "x": agent.x,
            "y": agent.y,
            "energy": round(float(agent.energy), 3),
            "age": agent.age,
            "alive": agent.alive,
            "parent_id": agent.parent_id,
            "generation": agent.generation,
            "root_id": agent.root_id if agent.root_id is not None else agent.agent_id,
            "birth_step": agent.birth_step,
            "death_step": agent.death_step,
            "births": agent.births,
            "food_eaten": agent.food_eaten,
            "distance_travelled": agent.distance_travelled,
            "cooperation_given": round(float(agent.cooperation_given), 3),
            "cooperation_received": round(float(agent.cooperation_received), 3),
            "encounters": agent.encounters,
            "trail": [[int(x), int(y)] for x, y in agent.trail[-20:]],
            "genome": agent.genome.to_vector().tolist(),
        }

    def population_metrics(self) -> dict:
        alive = self.alive_agents()
        all_agents = list(self.agents.values())
        genomes = np.asarray([agent.genome.to_vector() for agent in alive], dtype=np.float32) if alive else np.zeros((0, 8), dtype=np.float32)
        generations = np.asarray([agent.generation for agent in alive], dtype=np.float32) if alive else np.zeros((0,), dtype=np.float32)
        energies = np.asarray([agent.energy for agent in alive], dtype=np.float32) if alive else np.zeros((0,), dtype=np.float32)
        ages = np.asarray([agent.age for agent in alive], dtype=np.float32) if alive else np.zeros((0,), dtype=np.float32)
        cooperation_given = np.asarray([agent.cooperation_given for agent in alive], dtype=np.float32) if alive else np.zeros((0,), dtype=np.float32)
        cooperation_received = np.asarray([agent.cooperation_received for agent in alive], dtype=np.float32) if alive else np.zeros((0,), dtype=np.float32)
        food_count = int(np.count_nonzero(self.grid == FOOD))
        lineage_sizes: Dict[int, int] = {}
        lineage_alive: Dict[int, int] = {}
        lineage_births: Dict[int, int] = {}
        lineage_max_generation: Dict[int, int] = {}
        for agent in all_agents:
            root = agent.root_id if agent.root_id is not None else agent.agent_id
            lineage_sizes[root] = lineage_sizes.get(root, 0) + 1
            lineage_births[root] = lineage_births.get(root, 0) + agent.births
            lineage_max_generation[root] = max(lineage_max_generation.get(root, 0), agent.generation)
            if agent.alive:
                lineage_alive[root] = lineage_alive.get(root, 0) + 1
        diversity = float(genomes.std(axis=0).mean()) if len(genomes) else 0.0
        return {
            "step_count": self.step_count,
            "population": len(alive),
            "total_agents": len(all_agents),
            "food": food_count,
            "births": int(sum(agent.births for agent in all_agents)),
            "deaths": int(sum(1 for agent in all_agents if not agent.alive)),
            "avg_energy": float(energies.mean()) if len(energies) else 0.0,
            "avg_age": float(ages.mean()) if len(ages) else 0.0,
            "avg_generation": float(generations.mean()) if len(generations) else 0.0,
            "max_generation": int(generations.max()) if len(generations) else 0,
            "avg_cooperation_given": float(cooperation_given.mean()) if len(cooperation_given) else 0.0,
            "avg_cooperation_received": float(cooperation_received.mean()) if len(cooperation_received) else 0.0,
            "genetic_diversity": diversity,
            "population_density": float(len(alive) / max(self.width * self.height, 1)),
            "lineages": [
                {
                    "root_id": int(root),
                    "size": int(lineage_sizes[root]),
                    "alive": int(lineage_alive.get(root, 0)),
                    "births": int(lineage_births.get(root, 0)),
                    "max_generation": int(lineage_max_generation.get(root, 0)),
                }
                for root in sorted(lineage_sizes, key=lambda rid: (lineage_alive.get(rid, 0), lineage_sizes[rid]), reverse=True)
            ],
        }

    def interaction_graph(self) -> List[dict]:
        alive = sorted(self.alive_agents(), key=lambda item: item.agent_id)
        links: List[dict] = []
        for idx, source in enumerate(alive):
            for target in alive[idx + 1 :]:
                distance = abs(source.x - target.x) + abs(source.y - target.y)
                if distance > 2:
                    continue
                affinity = 0.5 * (source.genome.sociality + target.genome.sociality)
                same_lineage = source.root_id == target.root_id
                if affinity < 0.35 and not same_lineage and distance > 1:
                    continue
                links.append(
                    {
                        "source_id": source.agent_id,
                        "target_id": target.agent_id,
                        "x1": source.x,
                        "y1": source.y,
                        "x2": target.x,
                        "y2": target.y,
                        "distance": distance,
                        "affinity": float(affinity),
                        "same_lineage": same_lineage,
                    }
                )
        return links

    def relationship_graph(self) -> List[dict]:
        relations = list(self.relationships.values())
        relations.sort(key=lambda item: (item["cooperation"], item["events"]), reverse=True)
        return [
            {
                "source_id": int(item["source_id"]),
                "target_id": int(item["target_id"]),
                "cooperation": float(item["cooperation"]),
                "events": int(item["events"]),
                "last_step": int(item["last_step"]),
                "same_lineage": bool(item["same_lineage"]),
            }
            for item in relations
        ]

    def snapshot(self, selected_agent_id: int | None = None) -> dict:
        selected = self.agents.get(selected_agent_id) if selected_agent_id is not None else None
        return {
            "width": self.width,
            "height": self.height,
            "step_count": self.step_count,
            "food_cells": [{"x": int(x), "y": int(y)} for y, x in np.argwhere(self.grid == FOOD)],
            "agents": [self.agent_summary(agent) for agent in self.agents.values()],
            "alive_agent_ids": [agent.agent_id for agent in self.alive_agents()],
            "selected_agent": self.agent_summary(selected) if selected is not None else None,
            "metrics": self.population_metrics(),
            "interaction_links": self.interaction_graph(),
            "relationship_links": self.relationship_graph(),
            "recent_interactions": [
                {
                    "source_id": event.source_id,
                    "target_id": event.target_id,
                    "kind": event.kind,
                    "amount": round(float(event.amount), 3),
                    "distance": event.distance,
                    "source_energy": round(float(event.source_energy), 3),
                    "target_energy": round(float(event.target_energy), 3),
                }
                for event in self.last_interactions[-24:]
            ],
        }

    def render_ascii(self, view: int = 12) -> str:
        canvas = np.full((self.height, self.width), ".", dtype="<U1")
        for y in range(self.height):
            for x in range(self.width):
                if self.grid[y, x] == FOOD:
                    canvas[y, x] = "*"
        for agent in self.alive_agents():
            canvas[agent.y, agent.x] = "A"
        rows = ["".join(row[:view]) for row in canvas[:view]]
        return "\n".join(rows)
