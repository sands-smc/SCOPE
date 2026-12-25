"""Compare pursuit performance on matched static and moving layouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from envs import PursuitEnv
from trainer.scope.pursuit import add_evaluation_args, evaluation_setup, read_config, run_episode


def evaluate_seeds(cfg, checkpoint_dir, scenarios, seeds):
    moving, policy = evaluation_setup(cfg, checkpoint_dir)
    envs = {"moving": moving}
    if "static" in scenarios:
        static_cfg = deepcopy(cfg)
        static_cfg["obstacle"]["speed"] = 0.0
        envs["static"] = PursuitEnv(static_cfg)

    # Both environments sample the same geometry and angles from the episode seed.
    return [
        dict(scenario=scenario, seed=seed,
             **run_episode(envs[scenario], policy, envs[scenario].reset(seed=seed)))
        for seed in seeds for scenario in scenarios
    ]


def summarize(rows):
    captures = [row["steps"] for row in rows if row["success"]]
    return {
        "episodes": len(rows),
        "success_rate": len(captures) / len(rows),
        "mean_capture_steps": float(np.mean(captures)) if captures else None,
        "mean_episode_steps": float(np.mean([row["steps"] for row in rows])),
        "mean_collisions": float(np.mean([row["collisions"] for row in rows])),
        "mean_final_interference": float(np.mean([row["interference"] for row in rows])),
        "mean_return_per_hunter": float(np.mean([row["rewards_per_hunter"] for row in rows])),
        "mean_return_by_term": {
            key: float(np.mean([row["mean_return_by_term"][key] for row in rows]))
            for key in PursuitEnv.REWARD_NAMES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_args(parser)
    parser.add_argument("--episodes", type=int, default=200, help="Episodes per scenario.")
    parser.add_argument("--scenarios", nargs="+", choices=("static", "moving"),
                        default=["static", "moving"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.episodes, args.workers) < 1 or len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Positive episode and worker counts and distinct scenarios are required.")
    cfg = read_config(args.config, args.max_steps)
    seeds = range(args.seed, args.seed + args.episodes)
    workers = min(args.workers, args.episodes)
    if workers == 1:
        rows = evaluate_seeds(cfg, args.checkpoint_dir, args.scenarios, seeds)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            tasks = [
                pool.submit(evaluate_seeds, cfg, args.checkpoint_dir, args.scenarios, seeds[i::workers])
                for i in range(workers)
            ]
            rows = [row for task in tasks for row in task.result()]
    summary = {name: summarize([r for r in rows if r["scenario"] == name]) for name in args.scenarios}
    print(json.dumps({"policy": str(args.checkpoint_dir or "DemoPolicy"), "metrics": summary},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
