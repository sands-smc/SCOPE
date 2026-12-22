import argparse
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
from model.scope import SCOPE
from envs.UAVEnv import UAVEnv
import numpy as np
from PIL import Image
import warnings
import io
import os
import torch

from trainer.scope.dynamics_model import MultiAgentDynamicModel

warnings.filterwarnings('ignore')

done_flag = False
final_frame = 0

################################### Testing ###################################
def test(checkpoint_dir=None, output_dir=None, max_frames=400, seed=0):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required; CPU fallback is disabled.')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    checkpoint_dir = Path(checkpoint_dir or PROJECT_ROOT / 'tmp' / 'scope').resolve()
    output_dir = Path(output_dir or PROJECT_ROOT / 'result' / 'reproduction').resolve()
    n_actions = 2
    future_steps = 3
    seq_len = 5

    # === env initialize ===
    env = UAVEnv(dim_actions=n_actions)
    n_hunters = env.num_hunters

    # get dim of observation
    first_agent_key = list(env.hunters_observation_space.keys())[0]
    obs_dim = env.hunters_observation_space[first_agent_key].shape[0]
    preds_buffer = []

    # observation concatenate
    actor_dims = [obs_dim + future_steps * obs_dim for _ in range(n_hunters)]
    critic_dims = sum(actor_dims)

    # === initialize agent ===
    agents = SCOPE(actor_dims, critic_dims, n_hunters, n_actions, env,
                   fc1=128, fc2=128, alpha=0.0001, beta=0.002,
                   scenario='' if (checkpoint_dir / 'agent_0_actor.pt').exists() else 'UAV_Round_up',
                   chkpt_dir=str(checkpoint_dir) + os.sep)

    agents.load_checkpoint()
    print('---- Evaluating ----')

    # === initialize SPDM ===
    SPDM = MultiAgentDynamicModel(n_hunters, seq_len, obs_dim, future_steps,
                                       chkpt_dir=str(checkpoint_dir), name='DLinear.pt')
    SPDM.load_model()

    # === reset ===
    hunters_obs, _ = env.reset()
    rewards = np.zeros(env.num_hunters)
    obs_records = [hunters_obs]

    images = []
    save_dir = output_dir / 'frames'
    os.makedirs(save_dir, exist_ok=True)
    total_steps = 0
    done_flag = False

    for frame in range(max_frames):

        preds = SPDM.update_and_predict(hunters_obs)
        preds_buffer.append(preds)
        aug_obs = [
            np.concatenate([hunters_obs[i], preds[i].reshape(-1)])
            for i in range(n_hunters)
        ]

        hunters_actions, modified = agents.agents_choose_action(aug_obs, total_steps, True)
        targets_actions = env.targets_choose_action()


        hunters_next_obs, _, hunters_rewards, _, hunter_dones, safe_value = env.step(hunters_actions, targets_actions, modified)
        rewards += hunters_rewards

        step_mse = np.nan
        if len(preds_buffer) >= future_steps and len(obs_records) >= future_steps + 1:

            pred_block = np.array(list(preds_buffer[-future_steps].values()))

            true_block = np.stack([obs_records[-future_steps + t] for t in range(future_steps)])
            true_block = np.transpose(true_block, (1, 0, 2))

            diff = pred_block - true_block
            step_mse = float(np.mean(diff ** 2))

        print(f"Frame {frame} | Rewards: {str(rewards.tolist()):<90}| MSE:{step_mse}, cost:{np.sum(safe_value)}")

        env.render_anime_2D()
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        img = Image.open(buf)
        images.append(img.copy())
        buf.close()
        img.save(os.path.join(save_dir, f'frame_{frame:03d}.png'))

        hunters_obs = hunters_next_obs
        obs_records.append(hunters_obs)

        total_steps += 1

        if any(hunter_dones):
            done_flag = True
            final_frame = frame
            print("Round-up finished in", frame, "steps.")
            break

    print("Collision has occurred ", env.collision_num, " times")

    output_dir.mkdir(parents=True, exist_ok=True)

    # save GIF
    if images:
        if done_flag:
            gif_name = output_dir / 'roundup_success.gif'
        else:
            gif_name = output_dir / 'roundup_fail.gif'

        images[0].save(gif_name, save_all=True, append_images=images[1:], duration=100, loop=0)
        print(f"GIF saved as '{gif_name}'")
    else:
        print("No images captured. GIF not saved.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate SCOPE on CUDA.')
    parser.add_argument('--checkpoint-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--max-frames', type=int, default=400)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    test(args.checkpoint_dir, args.output_dir, args.max_frames, args.seed)
