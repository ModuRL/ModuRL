"""Matched TD3 Pendulum implementations for SB3 and CleanRL."""

import copy
import importlib.metadata
import itertools

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from stable_baselines3 import TD3
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import polyak_update

from phases import instrument, instrument_sb3


class DistinctReplayBuffer(ReplayBuffer):
    def sample(self, batch_size, env=None):
        count = self.buffer_size if self.full else self.pos
        indices = np.random.choice(count, batch_size, replace=False)
        return self._get_samples(indices, env)


class MatchedTD3(TD3):
    @property
    def benchmark_updates(self):
        return self._n_updates

    @property
    def benchmark_actor_updates(self):
        return self._n_updates // self.policy_delay

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # Collection remains uniform through the transition that triggers the first update.
        if self.num_timesteps <= learning_starts:
            actions = np.asarray([self.action_space.sample() for _ in range(n_envs)])
            return actions, actions
        return super()._sample_action(learning_starts, action_noise, n_envs)

    def critic_loss(self, observations, actions, next_observations, rewards, dones, discounts):
        with torch.no_grad():
            noise = actions.clone().normal_(0, self.target_policy_noise)
            noise = noise.clamp(-self.target_noise_clip, self.target_noise_clip)
            next_actions = (self.actor_target(next_observations) + noise).clamp(-1, 1)
            next_q = torch.cat(self.critic_target(next_observations, next_actions), dim=1)
            target = rewards + (1 - dones) * discounts * next_q.min(dim=1, keepdim=True).values
        return sum(nn.functional.mse_loss(q, target) for q in self.critic(observations, actions))

    def actor_loss(self, observations):
        return -self.critic.q1_forward(observations, self.actor(observations)).mean()

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate([self.actor.optimizer, self.critic.optimizer])
        actor_losses, critic_losses = [], []
        for _ in range(gradient_steps):
            self._n_updates += 1
            batch = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = batch.discounts if batch.discounts is not None else self.gamma
            critic_loss = self.critic_loss(batch.observations, batch.actions, batch.next_observations,
                                           batch.rewards, batch.dones, discounts)
            critic_losses.append(critic_loss.item())
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()
            if self._n_updates % self.policy_delay == 0:
                actor_loss = self.actor_loss(batch.observations)
                actor_losses.append(actor_loss.item())
                self.actor.optimizer.zero_grad()
                actor_loss.backward()
                self.actor.optimizer.step()
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.actor.parameters(), self.actor_target.parameters(), self.tau)
                polyak_update(self.critic_batch_norm_stats, self.critic_batch_norm_stats_target, 1.0)
                polyak_update(self.actor_batch_norm_stats, self.actor_batch_norm_stats_target, 1.0)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        if actor_losses:
            self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))


def environment(config):
    env = gym.make(config["environment"], max_episode_steps=config["max_episode_steps"])
    limit = np.full(env.action_space.shape, config["normalized_action_limit"], dtype=env.action_space.dtype)
    if not np.allclose(env.action_space.high, limit * config["torque_scale"]):
        raise ValueError("Pendulum torque scale does not match the environment bounds")
    return gym.wrappers.RescaleAction(env, min_action=-limit, max_action=limit)


def check_parameters(config, *models):
    count = sum(parameter.numel() for model in models for parameter in model.parameters())
    if count != config["trainable_parameters"]:
        raise ValueError(f"model has {count} parameters, expected {config['trainable_parameters']}")


def make_sb3_td3_runner(config, device, timer=None, compiler=None):
    env = environment(config)
    noise = NormalActionNoise(np.zeros(config["actions"]),
                              np.full(config["actions"], config["exploration_noise"]))
    model = MatchedTD3(
        "MlpPolicy", env, device=device, seed=config["seed"],
        gamma=config["gamma"], tau=config["tau"], learning_rate=config["learning_rate"],
        buffer_size=config["replay_capacity"], batch_size=config["batch_size"],
        learning_starts=config["random_steps"] - 1, train_freq=(1, "step"), gradient_steps=1,
        action_noise=noise, policy_delay=config["policy_delay"],
        target_policy_noise=config["target_policy_noise"], target_noise_clip=config["target_noise_clip"],
        replay_buffer_class=DistinctReplayBuffer,
        policy_kwargs=dict(net_arch=[config["hidden_width"]] * 2, n_critics=2,
                           optimizer_kwargs={"eps": config["adam_epsilon"]}),
    )
    check_parameters(config, model.actor, model.critic)
    first = True
    if compiler:
        compiler.method(model.actor)
        compiler.method(model, "critic_loss")
        compiler.method(model, "actor_loss")
    instrument_sb3(timer, model)

    def run(steps):
        nonlocal first
        model.learn(steps, reset_num_timesteps=first, log_interval=None)
        first = False

    return run, model.get_env().close, f"{importlib.metadata.version('stable-baselines3')} (adapted)", model


class CleanRLTD3(nn.Module):
    def __init__(self, config):
        super().__init__()
        observations = config["observation_shape"][0]
        actions, hidden = config["actions"], config["hidden_width"]

        def mlp(inputs, outputs):
            return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, outputs))

        self.actor = nn.Sequential(mlp(observations, actions), nn.Tanh())
        self.critics = nn.ModuleList([mlp(observations + actions, 1) for _ in range(2)])
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_targets = copy.deepcopy(self.critics)
        self.benchmark_updates = 0
        self.benchmark_actor_updates = 0
        self.num_timesteps = 0


def make_cleanrl_td3_runner(config, device, timer=None, compiler=None):
    env = environment(config)
    observation, _ = env.reset(seed=config["seed"])
    env.action_space.seed(config["seed"])
    model = CleanRLTD3(config).to(device)
    check_parameters(config, model.actor, model.critics)
    if compiler:
        compiler.method(model.actor)
    actor_optimizer = torch.optim.Adam(model.actor.parameters(), lr=config["learning_rate"],
                                       eps=config["adam_epsilon"])
    critic_optimizer = torch.optim.Adam(model.critics.parameters(), lr=config["learning_rate"],
                                        eps=config["adam_epsilon"])
    replay = DistinctReplayBuffer(config["replay_capacity"], env.observation_space, env.action_space, device)
    limit = config["normalized_action_limit"]
    env_step = instrument(timer, "env_step", env.step)
    env_reset = instrument(timer, "env_step", env.reset)

    def critic_loss_for(observations, actions, next_observations, rewards, dones):
        with torch.no_grad():
            noise_clip = config["target_noise_clip"]
            noise = (torch.randn_like(actions) * config["target_policy_noise"]).clamp(-noise_clip, noise_clip)
            next_actions = (model.actor_target(next_observations) + noise).clamp(-limit, limit)
            next_inputs = torch.cat((next_observations, next_actions), dim=1)
            next_q = torch.minimum(*(critic(next_inputs) for critic in model.critic_targets))
            target = rewards + (1 - dones) * config["gamma"] * next_q
        inputs = torch.cat((observations, actions), dim=1)
        return sum(nn.functional.mse_loss(critic(inputs), target) for critic in model.critics)

    def actor_loss_for(observations):
        actor_inputs = torch.cat((observations, model.actor(observations)), dim=1)
        return -model.critics[0](actor_inputs).mean()

    if compiler:
        critic_loss_for = compiler.function(critic_loss_for)
        actor_loss_for = compiler.function(actor_loss_for)

    def learn():
        batch = replay.sample(config["batch_size"])
        critic_loss = critic_loss_for(batch.observations, batch.actions, batch.next_observations,
                                      batch.rewards, batch.dones)
        critic_optimizer.zero_grad()
        critic_loss.backward()
        critic_optimizer.step()
        model.benchmark_updates += 1

        if model.benchmark_updates % config["policy_delay"] == 0:
            actor_loss = actor_loss_for(batch.observations)
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()
            polyak_update(itertools.chain(model.actor.parameters(), model.critics.parameters()),
                          itertools.chain(model.actor_target.parameters(), model.critic_targets.parameters()),
                          config["tau"])
            model.benchmark_actor_updates += 1

    learn = instrument(timer, "learner", learn)

    def run(steps):
        nonlocal observation
        for _ in range(steps):
            model.num_timesteps += 1
            if model.num_timesteps <= config["random_steps"]:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    action = model.actor(torch.as_tensor(observation[None], device=device))
                    noise = torch.randn_like(action) * config["exploration_noise"]
                    action = (action + noise).clamp(-limit, limit).cpu().numpy()[0]
            next_observation, reward, terminated, truncated, _ = env_step(action)
            replay.add(observation[None], next_observation[None], action[None], np.asarray([reward]),
                       np.asarray([terminated or truncated]), [{"TimeLimit.truncated": truncated and not terminated}])
            observation = env_reset()[0] if terminated or truncated else next_observation
            if model.num_timesteps >= config["random_steps"]:
                learn()

    return run, env.close, "cleanrl/td3_continuous_action.py@e421c2e5 (adapted)", model


def make_td3_runner(args, device, compiler=None):
    timer = getattr(args, "phase_timer", None)
    if args.framework == "sb3":
        return make_sb3_td3_runner(args.config, device, timer, compiler)
    return make_cleanrl_td3_runner(args.config, device, timer, compiler)
