"""View a pursuit episode or print its statistics without writing frames to disk."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from trainer.scope.pursuit import add_evaluation_args, evaluation_setup, read_config, run_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_args(parser)
    parser.add_argument("--render", action="store_true", help="Display the live 2D scene.")
    args = parser.parse_args()
    cfg = read_config(args.config, args.max_steps)
    env, policy = evaluation_setup(cfg, args.checkpoint_dir)
    try:
        initial = env.reset(seed=args.seed)
        result = run_episode(env, policy, initial, on_frame=env_frame if args.render else None)
        print(json.dumps({"policy": type(policy).__name__, "seed": args.seed, **result},
                         indent=2, allow_nan=False))
    finally:
        env.close()


def env_frame(env):
    env.render("human")


if __name__ == "__main__":
    main()
