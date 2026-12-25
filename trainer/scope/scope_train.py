"""Train Hunter policies with local histories and a centralized pursuit critic."""

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.evader_policy import evader_policy
from envs import PursuitEnv
from envs.config import DEFAULT_CONFIG
from memory.memory import ReplayBuffer
from trainer.scope.pursuit import ScopePolicy, read_config


def train(episodes=10001, max_steps=None, buffer_size=1_000_000, seed=0,
          output_dir=None, config_path=DEFAULT_CONFIG):
    cfg = read_config(config_path, max_steps)
    env = PursuitEnv(cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("SCOPE training requires CUDA.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output_dir = Path(output_dir or PROJECT_ROOT / "runs" / "pursuit").resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = output_dir / "checkpoints"
    started = time.monotonic()
    (output_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    settings = dict(episodes=episodes, max_steps=env.max_steps, buffer_size=buffer_size,
                    seed=seed, device="cuda:0", gpu=torch.cuda.get_device_name(0),
                    torch=torch.__version__, cuda=torch.version.cuda)
    (output_dir / "config.json").write_text(json.dumps(settings, indent=2))
    print("Training", settings, flush=True)

    policy = ScopePolicy(env, checkpoint_dir, training=True)
    memory = ReplayBuffer(
        max_size=buffer_size, critic_dims=env.state_dim, actor_dims=policy.actor_dims,
        n_actions=2, n_agents=env.num_hunters, batch_size=256,
    )
    total_steps = successes = capture_steps = 0
    best_score = -np.inf
    scores = []
    with (output_dir / "episodes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode", "total_steps", "steps", "success", "truncated", "success_rate",
                         "mean_capture_steps", "collisions", "final_interference", "team_return",
                         "predictor_loss", *("mean_" + key for key in env.REWARD_NAMES)])
        for episode in range(episodes):
            obs, escape_obs, state, _ = env.reset(seed=seed if episode == 0 else None)
            policy.reset()
            local = policy.features(obs)
            score = 0.0
            terms = dict.fromkeys(env.REWARD_NAMES, 0.0)
            losses = []
            while True:
                actions = policy.agents.agents_choose_action(local, total_steps, test=False)
                obs, escape_obs, next_state, rewards, terminated, truncated, info = env.step(
                    actions, evader_policy(escape_obs)
                )
                next_local = policy.features(obs)
                memory.store_transition(local, state, actions, rewards, next_local, next_state,
                                        terminated, truncated, episode)
                if total_steps % 10 == 0:
                    policy.agents.learn(memory)
                    if total_steps > 100:
                        losses.append(policy.predictor.train_step(memory))
                state, local = next_state, next_local
                total_steps += 1
                score += float(rewards.sum())
                for key, values in info["reward_terms"].items():
                    terms[key] += float(values.mean())
                if terminated or truncated:
                    break

            if terminated:
                successes += 1
                capture_steps += info["current_step"]
            success_rate = successes / (episode + 1)
            mean_capture = capture_steps / successes if successes else None
            scores.append(score)
            writer.writerow([episode, total_steps, info["current_step"], terminated, truncated,
                             success_rate, mean_capture, info["collision_count"], info["interference"],
                             score, np.mean(losses) if losses else None, *terms.values()])
            if (episode + 1) % 10 == 0 or episode + 1 == episodes:
                stream.flush()
                average = float(np.mean(scores[-10:]))
                print(f"Episode {episode + 1}   mean return {average:.2f}   "
                      f"success {success_rate:.1%}   mean capture steps {mean_capture}", flush=True)
                if average > best_score:
                    best_score = average
                    policy.save(checkpoint_dir / "best")
                policy.save(checkpoint_dir / "last")

    summary = dict(episodes=episodes, total_steps=total_steps, learning_updates=policy.agents.learn_step,
                   success_rate=success_rate, mean_capture_steps=mean_capture,
                   elapsed_seconds=time.monotonic() - started,
                   peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), final_reward=scores[-1])
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Training finished", summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--episodes", type=int, default=10001)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--buffer-size", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.episodes < 1 or args.buffer_size < 256:
        parser.error("episodes must be positive and buffer-size must be >= 256")
    train(args.episodes, args.max_steps, args.buffer_size, args.seed, args.output_dir, args.config)
