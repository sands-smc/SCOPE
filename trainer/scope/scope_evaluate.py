"""Evaluate the published SCOPE checkpoint with the paper's SR/AT/AC metrics."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'runs' / '.matplotlib'))
sys.dont_write_bytecode = True

import numpy as np
import torch

from envs.UAVEnv import UAVEnv
from model.scope import SCOPE
from trainer.scope.dynamics_model import MultiAgentDynamicModel, RunningStandardizer

warnings.filterwarnings('ignore')

PAPER = {
    'static': {'SR_percent': 83.10, 'AT_steps': 218.77, 'AC': 12.667},
    'moving': {'SR_percent': 61.40, 'AT_steps': 279.38, 'AC': 16.07},
}
_context = None


def initialize_worker(checkpoint_dir):
    global _context
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; CPU fallback is disabled.')
    env = UAVEnv(dim_actions=2)
    obs_dim = next(iter(env.hunters_observation_space.values())).shape[0]
    actor_dims = [obs_dim * 4] * env.num_hunters
    agents = SCOPE(actor_dims, sum(actor_dims), env.num_hunters, 2, env,
                   fc1=128, fc2=128, alpha=0.0001, beta=0.002,
                   scenario='UAV_Round_up', chkpt_dir=str(checkpoint_dir) + os.sep)
    agents.load_checkpoint()
    predictor = MultiAgentDynamicModel(env.num_hunters, 5, obs_dim, 3,
                                       chkpt_dir=str(checkpoint_dir), name='DLinear.pt')
    predictor.load_model()
    for agent in agents.agents:
        for network in (agent.actor, agent.critic, agent.target_actor, agent.target_critic):
            network.eval()
            if not all(p.is_cuda for p in network.parameters()):
                raise RuntimeError('Network parameters are not all on CUDA.')
    predictor.model.eval()
    if not all(p.is_cuda for p in predictor.model.parameters()):
        raise RuntimeError('Predictor parameters are not all on CUDA.')
    _context = env, agents, predictor, obs_dim


@torch.inference_mode()
def evaluate_episode(task):
    scenario, seed, horizon = task
    env, agents, predictor, obs_dim = _context
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Match a fresh scope_test.py invocation: no history or normalization state
    # is allowed to leak from one test episode into the next.
    for history in predictor.histories:
        history.history.clear()
    predictor.normers = [RunningStandardizer(obs_dim, device=predictor.device)
                         for _ in range(env.num_hunters)]
    obs, _ = env.reset()
    layout = {
        'hunters': [h.pos.tolist() for h in env.hunters],
        'targets': [t.pos.tolist() for t in env.targets],
        'obstacles': [dict(position=o.pos.tolist(), radius=float(o.radius)) for o in env.obstacles],
    }
    layout_hash = hashlib.sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
    if scenario == 'static':
        for obstacle in env.obstacles:
            obstacle.vel.fill(0.0)
    initial_obstacles = np.array([o.pos.copy() for o in env.obstacles])
    total_cost = np.zeros(env.num_hunters, dtype=np.float64)
    rewards = np.zeros(env.num_hunters, dtype=np.float64)
    success = False
    started = time.monotonic()
    for step in range(horizon):
        preds = predictor.update_and_predict(obs)
        aug_obs = [np.concatenate([obs[i], preds[i].reshape(-1)])
                   for i in range(env.num_hunters)]
        actions, modified = agents.agents_choose_action(aug_obs, step, True)
        target_actions = env.targets_choose_action()
        obs, _, reward, _, dones, costs = env.step(actions, target_actions, modified)
        if not np.isfinite(costs).all() or not np.isfinite(reward).all():
            raise RuntimeError(f'Non-finite output for {scenario}, seed={seed}, step={step}')
        total_cost += np.asarray(costs, dtype=np.float64)
        rewards += reward
        if any(dones):
            success = True
            break
    executed_steps = step + 1
    if scenario == 'static':
        assert np.array_equal(initial_obstacles, np.array([o.pos for o in env.obstacles]))
    return {
        'scenario': scenario, 'seed': seed, 'success': success,
        'executed_steps': executed_steps,
        'AT_steps': executed_steps if success else horizon,
        'AC': float(total_cost.mean()), 'total_safety_cost': float(total_cost.sum()),
        'cost_per_agent': total_cost.tolist(), 'rewards_per_agent': rewards.tolist(),
        'collisions': int(env.collision_num), 'initial_layout_sha256': layout_hash,
        'elapsed_seconds': time.monotonic() - started,
        'network_device': str(next(predictor.model.parameters()).device),
    }


def summarize(rows, scenarios):
    result = {}
    for scenario in scenarios:
        subset = [r for r in rows if r['scenario'] == scenario]
        if not subset:
            continue
        n = len(subset)
        successes = sum(r['success'] for r in subset)
        mean = dict(SR_percent=100.0 * successes / n,
                    AT_steps=float(np.mean([r['AT_steps'] for r in subset])),
                    AC=float(np.mean([r['AC'] for r in subset])))
        result[scenario] = {
            'episodes': n, 'successes': successes, 'failures': n - successes,
            **mean,
            'episode_AT_std_ddof1': float(np.std([r['AT_steps'] for r in subset], ddof=1)) if n > 1 else None,
            'episode_AC_std_ddof1': float(np.std([r['AC'] for r in subset], ddof=1)) if n > 1 else None,
            'paper_table_1_means': PAPER[scenario],
            'difference_from_paper': {key: mean[key] - PAPER[scenario][key] for key in mean},
        }
    return result


def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def validate_records(rows, scenarios, seeds, horizon):
    expected = {(scenario, seed) for scenario in scenarios for seed in seeds}
    actual = {(r['scenario'], r['seed']) for r in rows}
    assert len(rows) == len(expected) and actual == expected, 'Missing or duplicate episodes.'
    for row in rows:
        assert row['network_device'].startswith('cuda')
        assert 1 <= row['executed_steps'] <= horizon
        assert row['AT_steps'] == (row['executed_steps'] if row['success'] else horizon)
        assert np.isclose(row['AC'] * 4, row['total_safety_cost'])
        assert np.isclose(sum(row['cost_per_agent']), row['total_safety_cost'])
        assert row['AC'] >= 0 and np.isfinite(row['AC'])
    if set(scenarios) == {'static', 'moving'}:
        layouts = {(r['scenario'], r['seed']): r['initial_layout_sha256'] for r in rows}
        assert all(layouts['static', seed] == layouts['moving', seed] for seed in seeds)


def checkpoint_manifest(checkpoint_dir):
    paths = [checkpoint_dir / 'DLinear.pt']
    paths += [checkpoint_dir / 'UAV_Round_up' / f'agent_{i}_{network}.pt'
              for i in range(4) for network in ('actor', 'critic', 'target_actor', 'target_critic')]
    result = {}
    for path in paths:
        relative = str(path.relative_to(ROOT))
        contents = path.read_bytes()
        original = subprocess.check_output(['git', 'rev-parse', 'HEAD:' + relative], cwd=ROOT).decode().strip()
        actual = subprocess.check_output(['git', 'hash-object', '--stdin'], cwd=ROOT, input=contents).decode().strip()
        if original != actual:
            raise RuntimeError(f'Checkpoint differs from published repository: {relative}')
        result[relative] = {'sha256': hashlib.sha256(contents).hexdigest(), 'git_blob': actual}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=200, help='Episodes per scenario.')
    parser.add_argument('--horizon', type=int, default=400)
    parser.add_argument('--seed-start', type=int, default=0)
    parser.add_argument('--scenarios', nargs='+', choices=('static', 'moving'), default=['static', 'moving'])
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--checkpoint-dir', type=Path, default=ROOT / 'tmp' / 'scope')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs' / 'paper_metrics')
    args = parser.parse_args()
    if min(args.episodes, args.horizon, args.workers) < 1 or len(set(args.scenarios)) != len(args.scenarios):
        parser.error('Positive episode/horizon/worker counts and distinct scenarios are required.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; CPU fallback is disabled.')
    args.checkpoint_dir = args.checkpoint_dir.resolve()
    config = {
        'checkpoint_dir': str(args.checkpoint_dir),
        'published_weights': checkpoint_manifest(args.checkpoint_dir),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip(),
        'episodes_per_scenario': args.episodes, 'horizon': args.horizon,
        'seeds': list(range(args.seed_start, args.seed_start + args.episodes)),
        'scenarios': args.scenarios, 'workers': args.workers,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'numpy': np.__version__, 'cuda_runtime': torch.version.cuda,
        'static_obstacle_speed': 0.0, 'moving_obstacle_speed': 0.02,
        'environment': dict(n_hunters=4, n_targets=1, n_obstacles=7, length=4.0, width=4.0),
        'predictor': dict(backbone='DLinear', seq_len=5, pred_len=3,
                          history_reset_each_episode=True, normalizers_reset_each_episode=True),
        'metrics': dict(SR='100 * successes / episodes',
                        AT='mean(success steps, with failures assigned horizon)',
                        AC='mean_over_episodes(sum_over_steps_and_agents(safe_value) / 4)'),
        'limitations': ['Single published checkpoint, not multiple independently trained seeds.',
                        'Episode standard deviations are not the paper training-seed error bars.',
                        'Static scenario freezes obstacle velocities after reset; other environment rules are unchanged.',
                        'Safety cost is used exactly as returned by the published environment.'],
    }
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config.json', config)
    tasks = [(scenario, seed, args.horizon) for seed in config['seeds'] for scenario in args.scenarios]
    started = time.monotonic()
    rows = []
    print(f'Evaluating {len(tasks)} episodes on CUDA using {args.workers} worker(s).', flush=True)
    try:
        with (output / 'episodes.jsonl').open('w', buffering=1) as raw:
            if args.workers == 1:
                initialize_worker(args.checkpoint_dir)
                iterator = map(evaluate_episode, tasks)
                for row in iterator:
                    rows.append(row)
                    raw.write(json.dumps(row, allow_nan=False) + '\n')
                    write_json(output / 'progress.json', dict(completed=len(rows), total=len(tasks), metrics=summarize(rows, args.scenarios)))
            else:
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'),
                                         initializer=initialize_worker, initargs=(args.checkpoint_dir,)) as pool:
                    futures = {pool.submit(evaluate_episode, task): task for task in tasks}
                    for future in as_completed(futures):
                        row = future.result()
                        rows.append(row)
                        raw.write(json.dumps(row, allow_nan=False) + '\n')
                        write_json(output / 'progress.json', dict(completed=len(rows), total=len(tasks), metrics=summarize(rows, args.scenarios)))
                        if len(rows) % 10 == 0:
                            print(json.dumps(dict(completed=len(rows), total=len(tasks), elapsed_seconds=time.monotonic() - started,
                                                  metrics=summarize(rows, args.scenarios))), flush=True)
    except BaseException as error:
        write_json(output / 'error.json', dict(error=repr(error), completed=len(rows), total=len(tasks)))
        raise
    validate_records(rows, args.scenarios, config['seeds'], args.horizon)
    rows.sort(key=lambda r: (r['scenario'], r['seed']))
    fields = ['scenario', 'seed', 'success', 'executed_steps', 'AT_steps', 'AC',
              'total_safety_cost', 'collisions', 'initial_layout_sha256', 'elapsed_seconds', 'network_device']
    with (output / 'episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(completed=True, total_episodes=len(rows),
                   elapsed_seconds=time.monotonic() - started,
                   metrics=summarize(rows, args.scenarios), limitations=config['limitations'])
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
