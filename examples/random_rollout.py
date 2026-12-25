"""Run independent random accelerations with no trainer, weights or renderer."""

import argparse
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import PursuitEnv, load_config
from envs.config import DEFAULT_CONFIG


def random_actions(rng, spaces):
    """Sample both components in the declared physical bounds, in agent ID order."""
    return np.stack([rng.uniform(space.low, space.high) for space in spaces.values()])


def rollout(env, seed):
    # Separate the action stream from the scene generator.
    rng = np.random.default_rng([seed, 1])
    env.reset(seed=seed)
    returns = np.zeros(env.num_hunters)
    for _ in range(env.max_steps):
        hunters = random_actions(rng, env.hunters_action_space)
        evader = random_actions(rng, env.evaders_action_space)
        _, _, _, rewards, terminated, truncated, info = env.step(hunters, evader)
        returns += rewards
        if terminated or truncated:
            return {
                "seed": seed,
                "steps": info["current_step"],
                "team_return": float(returns.sum()),
                "collisions": info["collision_count"],
                "interference": info["interference"],
                "reason": "capture" if terminated else "timeout",
            }
    raise RuntimeError(f"Episode {seed} did not end within {env.max_steps} steps")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()
    if args.seed < 0 or args.episodes < 1:
        parser.error("seed must be nonnegative and episodes must be positive")
    env = PursuitEnv(load_config(args.config))
    for seed in range(args.seed, args.seed + args.episodes):
        result = rollout(env, seed)
        print("seed={seed} steps={steps} team_return={team_return:.6f} "
              "collisions={collisions} interference={interference:.6f} reason={reason}".format(**result))
    env.close()


if __name__ == "__main__":
    main()
