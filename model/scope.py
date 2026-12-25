"""SCOPE actor/critic updates for the local-observation pursuit task."""

from pathlib import Path

import numpy as np
import torch as T
import torch.nn.functional as F

from agents.scope_agent import SCOPE_Agent


class SCOPE:
    def __init__(self, actor_dims, critic_dims, n_agents, n_actions, max_acceleration,
                 scenario="simple", alpha=0.01, beta=0.02, fc1=128, fc2=128,
                 gamma=0.99, tau=0.01, chkpt_dir="tmp/scope/"):
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.learn_step = 0
        self.chkpt_dir = Path(chkpt_dir) / scenario
        self.agents = [
            SCOPE_Agent(actor_dims[i], critic_dims, n_actions, n_agents, i,
                        self.chkpt_dir, max_acceleration=max_acceleration,
                        alpha=alpha, beta=beta, fc1=fc1, fc2=fc2, gamma=gamma, tau=tau)
            for i in range(n_agents)
        ]

    def save_checkpoint(self, path=None):
        for agent in self.agents:
            agent.save_models(path or self.chkpt_dir)

    def load_checkpoint(self):
        for agent in self.agents:
            agent.load_models()

    @T.no_grad()
    def agents_choose_action(self, raw_obs, time_step, test):
        # The execution path has no access to the environment or centralized state.
        return np.stack([
            agent.scope_choose_action(raw_obs[i], time_step, test).cpu().numpy()
            for i, agent in enumerate(self.agents)
        ])

    def learn(self, memory):
        if not memory.ready():
            return

        local, states, actions, rewards, next_local, next_states, terminated = memory.sample_buffer()
        device = self.agents[0].actor.device

        def tensor(data):
            return T.as_tensor(data, dtype=T.float32, device=device)

        states, next_states, rewards = tensor(states), tensor(next_states), tensor(rewards)
        old_actions = tensor(np.concatenate(actions, axis=1))
        bootstrap = tensor(~terminated)
        with T.no_grad():
            new_actions = T.cat([
                agent.physical_action(agent.target_actor(tensor(next_local[i])))
                for i, agent in enumerate(self.agents)
            ], dim=1)

        self.learn_step += 1
        for i, agent in enumerate(self.agents):
            with T.no_grad():
                next_value = agent.target_critic(next_states, new_actions, i).flatten()
                target = rewards[:, i] + bootstrap * agent.gamma * next_value

            value = agent.critic(states, old_actions, i).flatten()
            critic_loss = F.mse_loss(value, target)
            agent.critic.optimizer.zero_grad()
            critic_loss.backward()
            agent.critic.optimizer.step()
            agent.critic.scheduler.step()

            joint_actions = old_actions.clone()
            joint_actions[:, i * self.n_actions:(i + 1) * self.n_actions] = (
                agent.physical_action(agent.actor(tensor(local[i])))
            )
            actor_loss = -agent.critic(states, joint_actions, i).mean()
            agent.actor.optimizer.zero_grad()
            actor_loss.backward()
            agent.actor.optimizer.step()
            agent.actor.scheduler.step()
            agent.update_network_parameters()
