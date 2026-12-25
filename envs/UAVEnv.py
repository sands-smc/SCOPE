"""Two-dimensional cooperative pursuit with an externally controlled evader."""

from copy import deepcopy
from types import MappingProxyType

import numpy as np
from gymnasium import spaces

from .config import load_config, validate_config
from .math_tools import directions, laser_distances
from .physics import Evader, Hunter, Obstacle, resolve_collisions


def _readonly(values):
    result = np.array(values, dtype=float, copy=True)
    result.setflags(write=False)
    return result


def _actions(values, count, name):
    actions = np.asarray(values, dtype=float)
    if actions.shape != (count, 2) or not np.isfinite(actions).all():
        raise ValueError(f"{name} must be finite with shape ({count}, 2), got {actions.shape}")
    return actions


class PursuitEnv:
    """Single-evader MPE-style environment. Call reset before the first step."""

    MAX_SPAWN_ATTEMPTS = 1000
    REWARD_NAMES = ("safety", "first_discovery", "distance", "interference",
                    "capture_success", "time_penalty")

    def __init__(self, cfg=None):
        if cfg is None:
            cfg = load_config()
        else:
            validate_config(cfg)
        self.cfg = deepcopy(cfg)
        world = cfg["environment"]
        self.length, self.width = world["length"], world["width"]
        self.bounds = np.array([self.length, self.width], dtype=float)
        self.time_step = world["time_step"]
        self.max_steps = world["max_steps"]
        self.num_hunters = cfg["hunter"]["count"]
        self.num_evaders = cfg["evader"]["count"]
        self.num_obstacles = cfg["obstacle"]["count"]
        self.num_lasers = cfg["laser"]["num_lasers"]
        self.rays = directions(self.num_lasers)
        self.rng = np.random.default_rng()

        self.hunters = [Hunter(i, cfg) for i in range(self.num_hunters)]
        self.evader = Evader(cfg)
        self.evaders = [self.evader]
        self.agents = self.hunters + self.evaders
        self.obstacles = [Obstacle(i) for i in range(self.num_obstacles)]

        self.obs_dim = 4 + 2 * (self.num_hunters - 1) + 3 + self.num_lasers
        self.state_dim = 4 * len(self.agents) + 1 + 5 * self.num_obstacles + self.num_hunters
        self.hunters_action_space = {h.name: self._action_space(h) for h in self.hunters}
        self.evaders_action_space = {e.name: self._action_space(e) for e in self.evaders}
        self.hunters_observation_space = {
            h.name: spaces.Box(-1.0, 1.0, (self.obs_dim,), dtype=np.float32)
            for h in self.hunters
        }
        self.state_space = spaces.Box(-1.0, np.inf, (self.state_dim,), dtype=np.float32)
        self._renderer = None
        self._initialized = False

    @staticmethod
    def _action_space(agent):
        return spaces.Box(-agent.max_acceleration, agent.max_acceleration, (2,), dtype=np.float64)

    def _spawn(self, entity, params, placed):
        low = [params["spawn_x"][0], params["spawn_y"][0]]
        high = [params["spawn_x"][1], params["spawn_y"][1]]
        conflicts = set()
        for _ in range(self.MAX_SPAWN_ATTEMPTS):
            pos = self.rng.uniform(low, high)
            if np.any(pos < entity.radius) or np.any(pos > self.bounds - entity.radius):
                conflicts.add("boundary")
                continue
            for other in placed:
                if np.linalg.norm(pos - other.pos) < entity.radius + other.radius:
                    conflicts.add(other.name)
                    break
            else:
                return pos
        raise RuntimeError(
            f"Failed to place {entity.name} in {self.MAX_SPAWN_ATTEMPTS} attempts. "
            f"Conflicts: {sorted(conflicts)}. Scene: {self.cfg}"
        )

    def reset(self, seed=None):
        self._initialized = False
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_step = 0
        self.terminated = self.truncated = False
        self.collision_num = 0
        self.collisions = np.zeros((len(self.agents), 2), dtype=bool)
        self.reward_terms = {name: np.zeros(self.num_hunters) for name in self.REWARD_NAMES}

        placed = []
        params = self.cfg["obstacle"]
        for obs in self.obstacles:
            obs.radius = self.rng.uniform(*params["radius_range"])
            obs.pos[:] = self._spawn(obs, params, placed)
            obs.last_pos[:] = obs.pos
            angle = self.rng.uniform(0, 2 * np.pi)
            obs.vel[:] = np.array([np.cos(angle), np.sin(angle)]) * params["speed"]
            placed.append(obs)
        for agent in self.agents:
            params = self.cfg["hunter" if isinstance(agent, Hunter) else "evader"]
            agent.reset(self._spawn(agent, params, placed))
            placed.append(agent)

        self.update_lasers()
        self.update_visibility_mask()
        self.has_discovered = self.visible.copy()
        self._initialized = True
        return self.get_hunter_obs(), self.get_evader_obs(), self.get_global_state(), self.get_info()

    def step(self, hunter_actions, evader_actions):
        if not self._initialized or self.terminated or self.truncated:
            raise RuntimeError("Call reset() before starting a new episode")
        actions = _actions(hunter_actions, self.num_hunters, "hunter_actions")
        escape = _actions(evader_actions, self.num_evaders, "evader_actions")
        self.current_step += 1
        for agent, action in zip(self.agents, np.vstack((actions, escape))):
            agent.preview(action, self.time_step)
        for obs in self.obstacles:
            obs.advance(self.time_step, self.bounds)
        self.collisions = resolve_collisions(self.agents, self.obstacles, self.bounds, self.time_step)
        hunter_collisions = self.collisions[:self.num_hunters]
        self.collision_num += int(hunter_collisions.sum())

        self.update_interference()
        self.update_lasers()
        self.update_visibility_mask()
        self.terminated = bool(self.evader.interference >= self.evader.max_interference
                               and not hunter_collisions.any())
        self.truncated = self.current_step >= self.max_steps and not self.terminated
        first_seen = self.visible & ~self.has_discovered
        rewards = self.reward_calculate(first_seen, self.terminated)
        self.has_discovered |= self.visible
        return (self.get_hunter_obs(), self.get_evader_obs(), self.get_global_state(),
                rewards, self.terminated, self.truncated, self.get_info())

    def update_lasers(self):
        centers = np.array([o.pos for o in self.obstacles])
        radii = np.array([o.radius for o in self.obstacles])
        for agent in self.agents:
            agent.lasers[:] = laser_distances(agent, self.rays, self.bounds, centers, radii)

    def update_visibility_mask(self):
        self.visible = np.array([
            np.linalg.norm(h.pos - self.evader.pos) <= h.obs_radius + 1e-12
            for h in self.hunters
        ])
        return self.visible.copy()

    def update_interference(self):
        participants = [
            h for h in self.hunters
            if np.linalg.norm(h.pos - self.evader.pos) <= h.interference_radius + 1e-12
        ]
        if len(participants) >= self.cfg["interference"]["min_hunters"]:
            self.evader.interference += sum(h.interference_strength for h in participants)
        elif not participants:
            self.evader.interference *= 1 - self.evader.decay_rate

    def get_hunter_obs(self):
        """Normalized rows in hunter ID order. Only current local visibility is exposed."""
        rows = np.zeros((self.num_hunters, self.obs_dim), dtype=np.float32)
        positions = np.array([h.pos for h in self.hunters])
        goal = 4 + 2 * (self.num_hunters - 1)
        for i, hunter in enumerate(self.hunters):
            row = rows[i]
            row[:2] = hunter.pos / self.bounds
            row[2:4] = hunter.vel / hunter.max_speed
            teammates = np.delete(positions, i, axis=0)
            row[4:goal] = ((teammates - hunter.pos) / self.bounds).ravel()
            if self.visible[i]:
                row[goal:goal + 2] = (self.evader.pos - hunter.pos) / self.bounds
                row[goal + 2] = 1
            row[goal + 3:] = hunter.lasers / hunter.laser_range
        return rows

    def get_evader_obs(self):
        """Immutable snapshot in physical units for an external evader policy."""
        e = self.evader
        return MappingProxyType({
            "position": _readonly(e.pos),
            "velocity": _readonly(e.vel),
            "hunter_positions": _readonly([h.pos for h in self.hunters]),
            "obstacle_positions": _readonly([o.pos for o in self.obstacles]).reshape(-1, 2),
            "obstacle_radii": _readonly([o.radius for o in self.obstacles]),
            "bounds": _readonly(self.bounds),
            "radius": e.radius,
            "d_escape": e.d_escape,
            "max_acceleration": e.max_acceleration,
            "laser_range": e.laser_range,
            "lasers": _readonly(e.lasers),
        })

    def get_global_state(self):
        fields = []
        for agent in self.agents:
            fields.extend((agent.pos / self.bounds, agent.vel / agent.max_speed))
        fields.append([self.evader.interference / self.evader.max_interference])
        params = self.cfg["obstacle"]
        for obs in self.obstacles:
            fields.extend((obs.pos / self.bounds, obs.vel / (params["speed"] or 1.0),
                           [obs.radius / params["radius_range"][1]]))
        fields.append(self.has_discovered)
        return np.concatenate(fields).astype(np.float32)

    def reward_calculate(self, first_seen, terminated):
        cfg = self.cfg["reward"]
        e = self.evader
        safety = np.array([h.lasers.min() / h.laser_range - 1 for h in self.hunters])
        safety += self.collisions[:self.num_hunters, 0] * cfg["obstacle_collision"]
        safety += self.collisions[:self.num_hunters, 1] * cfg["agent_collision"]
        distance = np.array([np.linalg.norm(h.pos - e.pos) - h.radius - e.radius
                             for h in self.hunters])
        self.reward_terms = {
            "safety": safety,
            "first_discovery": first_seen * cfg["first_discovery"],
            "distance": np.exp(-cfg["distance_decay"] * distance),
            "interference": np.full(self.num_hunters, e.interference / e.max_interference),
            "capture_success": np.full(self.num_hunters, cfg["capture_success"] if terminated else 0),
            "time_penalty": np.full(self.num_hunters, cfg["time_penalty"]),
        }
        return np.sum(list(self.reward_terms.values()), axis=0, dtype=np.float32)

    def get_info(self):
        return {
            "current_step": self.current_step,
            "visible": self.visible.copy(),
            "visible_count": int(self.visible.sum()),
            "has_discovered": self.has_discovered.copy(),
            "interference": self.evader.interference,
            "success": self.terminated,
            "truncated": self.truncated,
            "obstacle_or_boundary_collision": self.collisions[:self.num_hunters, 0].copy(),
            "agent_collision": self.collisions[:self.num_hunters, 1].copy(),
            "evader_collision": bool(self.collisions[-1].any()),
            "collision_count": self.collision_num,
            "reward_terms": {k: v.copy() for k, v in self.reward_terms.items()},
        }

    def render(self, mode="rgb_array"):
        if not self._initialized:
            raise RuntimeError("Call reset() before rendering")
        if self._renderer is None:
            from .rendering import Renderer
            self._renderer = Renderer()
        return self._renderer.render(self, mode)

    def render_anime_2D(self):
        return self.render(mode="human")

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


# Original import path remains available with the new reset/step API.
UAVEnv = PursuitEnv
