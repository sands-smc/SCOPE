"""Shared policy setup and evaluation for the pursuit environment."""

from pathlib import Path

import numpy as np

from agents.evader_policy import evader_policy
from envs import PursuitEnv, load_config, validate_config
from envs.config import DEFAULT_CONFIG
from envs.math_tools import limit


def read_config(path=DEFAULT_CONFIG, max_steps=None):
    cfg = load_config(path)
    if max_steps is not None:
        cfg["environment"]["max_steps"] = max_steps
        validate_config(cfg)
    return cfg


def add_evaluation_args(parser):
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint-dir", type=Path,
                        help="Pursuit checkpoint directory. Omit for the local demo policy.")
    parser.add_argument("--max-steps", "--max-frames", "--horizon", type=int)
    parser.add_argument("--seed", "--seed-start", type=int, default=0)


class ScopePolicy:
    """The prediction model and each actor only receive local observation histories."""

    def __init__(self, env, checkpoint_dir, *, training=False):
        from model.scope import SCOPE
        from trainer.scope.dynamics_model import MultiAgentDynamicModel

        checkpoint_dir = Path(checkpoint_dir)
        horizon = 3
        self.actor_dims = [env.obs_dim * (1 + horizon)] * env.num_hunters
        self.agents = SCOPE(
            self.actor_dims, env.state_dim, env.num_hunters, 2,
            max_acceleration=env.hunters[0].max_acceleration,
            fc1=128, fc2=128, alpha=0.0001, beta=0.002, gamma=0.8, tau=0.01,
            scenario="", chkpt_dir=checkpoint_dir,
        )
        self.predictor = MultiAgentDynamicModel(
            env.num_hunters, 5, env.obs_dim, horizon, chkpt_dir=str(checkpoint_dir)
        )
        if not training:
            if (checkpoint_dir / "UAV_Round_up").is_dir():
                raise ValueError("Original SCOPE weights require retraining for the new observations "
                                 "and global state. Supply a new pursuit checkpoint directory.")
            try:
                self.agents.load_checkpoint()
                self.predictor.load_model()
            except RuntimeError as exc:
                if "size mismatch" not in str(exc):
                    raise
                raise ValueError(
                    f"Incompatible checkpoint {checkpoint_dir}. Expected {env.num_hunters} hunters, "
                    f"observation size {env.obs_dim}, state size {env.state_dim}. "
                    "Use a matching pursuit configuration and retrained weights."
                ) from exc
            for agent in self.agents.agents:
                agent.actor.eval()

    def reset(self):
        self.predictor.reset()

    def features(self, obs):
        prediction = self.predictor.update_and_predict(obs)
        return np.stack([np.concatenate((row, prediction[i].ravel()))
                         for i, row in enumerate(obs)])

    def __call__(self, obs, step):
        return self.agents.agents_choose_action(self.features(obs), step, test=True)

    def save(self, directory):
        self.agents.save_checkpoint(directory)
        self.predictor.save_model(directory)


class DemoPolicy:
    """Simple local steering for viewing the scene without trained weights."""

    def __init__(self, env):
        self.bounds = env.bounds.copy()
        self.max_acceleration = env.hunters[0].max_acceleration
        self.max_speed = env.hunters[0].max_speed
        self.standoff = max(env.hunters[0].radius + env.evader.radius,
                            0.75 * env.hunters[0].interference_radius)
        self.goal = 4 + 2 * (env.num_hunters - 1)

    def reset(self):
        pass

    def __call__(self, obs, step):
        actions = []
        for i, row in enumerate(obs):
            if row[self.goal + 2]:
                offset = row[self.goal:self.goal + 2] * self.bounds
                distance = np.linalg.norm(offset)
                desired = offset * ((distance - self.standoff) / max(distance, 1e-8))
            else:
                angle = 2 * np.pi * i / len(obs) + step * 0.045
                waypoint = 0.5 + 0.22 * np.array([np.cos(angle), np.sin(angle)])
                desired = (waypoint - row[:2]) * self.bounds
            velocity = row[2:4] * self.max_speed
            actions.append(limit(limit(desired, self.max_speed) - velocity, self.max_acceleration))
        return np.stack(actions)


def evaluation_setup(cfg, checkpoint_dir):
    env = PursuitEnv(cfg)
    policy = DemoPolicy(env) if checkpoint_dir is None else ScopePolicy(env, checkpoint_dir)
    return env, policy


def run_episode(env, policy, initial, on_frame=None):
    """Advance an already initialized scene using the observations from reset()."""
    obs, escape_obs, _, info = initial
    policy.reset()
    returns = np.zeros(env.num_hunters)
    terms = dict.fromkeys(env.REWARD_NAMES, 0.0)
    terminated = truncated = False
    while on_frame is None or on_frame(env) is not False:
        if terminated or truncated:
            break
        actions = policy(obs, info["current_step"])
        obs, escape_obs, _, reward, terminated, truncated, info = env.step(
            actions, evader_policy(escape_obs)
        )
        returns += reward
        for name, scores in info["reward_terms"].items():
            terms[name] += float(scores.mean())
    return {
        "success": terminated, "truncated": truncated,
        "steps": info["current_step"], "collisions": info["collision_count"],
        "interference": info["interference"], "rewards_per_hunter": returns.tolist(),
        "mean_return_by_term": terms,
    }
