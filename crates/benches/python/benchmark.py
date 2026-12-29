#!/usr/bin/env python3
"""Matched training timings for SB3 and adapted CleanRL runners."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import random
import sys
import time
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.atari_wrappers import AtariWrapper
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.policies import ActorCriticCnnPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

from compilation import configure_tf32, run_with_compilation
from td3 import make_td3_runner
from phases import PhaseTimer, instrument, instrument_sb3

WORKLOADS = json.loads((Path(__file__).resolve().parents[1] / "workloads.json").read_text())
SEED = 42
RND_RUN = "rnd-montezuma-128"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", choices=("sb3", "cleanrl"), required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--algorithm", choices=("ppo", "dqn", "rnd"))
    selection.add_argument("--run", choices=("ppo-cartpole", "td3-pendulum"))
    parser.add_argument("--device", choices=("cpu", "cuda", "metal"), default="cuda")
    parser.add_argument("--rom", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--python-compile", choices=("on", "off"), default="on")
    parser.add_argument("--cuda-matmul-tf32", choices=("on", "off"), default="on")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--phases", action="store_true")
    parser.add_argument("--phase-mode", choices=("synchronized", "gpu-timeline"))
    args = parser.parse_args()
    args.algorithm = args.run.split("-", 1)[0] if args.run else args.algorithm or "ppo"
    args.config = WORKLOADS[args.run or (RND_RUN if args.algorithm == "rnd" else args.algorithm)].copy()
    if args.algorithm == "rnd" and args.framework == "sb3":
        parser.error("SB3 has no matched PPO + RND implementation")
    if args.run:
        defaults = (args.config["default_steps"], args.config["warmup_steps"])
        interval = args.config["rollout_size"] if args.algorithm == "ppo" else args.config["policy_delay"]
    else:
        defaults = {"ppo": (40960, 40960), "dqn": (4096, 80004), "rnd": (16384, 16384)}[args.algorithm]
        interval = (args.config["update_frequency"] if args.algorithm == "dqn"
                    else args.config["rollout_size"])
        if args.rom is None or not args.rom.is_file():
            parser.error(f"provide a local {args.config['environment']} ROM with --rom (got {args.rom})")
        args.rom = args.rom.resolve()
    if args.num_envs is not None:
        if args.run or args.algorithm not in ("ppo", "rnd") or args.num_envs < 1:
            parser.error("--num-envs requires Atari PPO or RND and a positive environment count")
        interval = args.config["steps_per_environment"] * args.num_envs
        args.config.update(environments=args.num_envs, rollout_size=interval, mini_batch_size=interval // 4)
        defaults = (interval, interval)
        if args.algorithm == "rnd":
            args.config.update(warmup_steps=interval, default_steps=interval)
    args.worker_start = ("fork" if sys.platform == "linux"
                         and (args.num_envs is not None or args.algorithm == "rnd") else "spawn")
    args.steps = defaults[0] if args.steps is None else args.steps
    args.warmup_steps = defaults[1]
    if args.algorithm == "dqn":
        args.warmup_steps = (args.warmup_steps + interval - 1) // interval * interval
    if args.threads < 1 or args.steps < 1 or args.steps % interval:
        parser.error(f"--threads must be positive; --steps must be a positive multiple of {interval}")
    return args


class LocalRomAtariEnv(ale_py.env.AtariEnv):
    """Loads the supplied ROM without installing or copying it."""

    def __init__(self, rom: Path, max_frames: int, game="breakout"):
        self.rom = rom
        super().__init__(game=game, frameskip=1, repeat_action_probability=0.0,
                         full_action_space=False, max_num_frames_per_episode=max_frames)

    def load_game(self) -> None:
        self.ale.loadROM(str(self.rom))


class FrameStack(gym.ObservationWrapper):
    """Removes the grayscale channel axis: U8 [4, 84, 84, 1] becomes [4, 84, 84]."""

    def __init__(self, env: gym.Env):
        super().__init__(gym.wrappers.FrameStackObservation(env, 4))
        self.observation_space = gym.spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return np.asarray(observation).squeeze(-1)


def environment_factory(rom: Path, index: int, config: dict):
    def create() -> gym.Env:
        game = "montezuma_revenge" if config["environment"] == "MontezumaRevenge" else "breakout"
        env = LocalRomAtariEnv(rom, config["max_episode_frames"], game)
        env = AtariWrapper(env, noop_max=30, frame_skip=4, screen_size=84,
                           terminal_on_life_loss=True, clip_reward=True)
        env = FrameStack(env)
        if env.action_space.n != config.get("actions", 4):
            raise ValueError(f"ROM has the wrong minimal action set for {config['environment']}")
        env.reset(seed=SEED + index)
        env.action_space.seed(SEED + index)
        return env

    return create


class NatureCNN(BaseFeaturesExtractor):
    """Converts U8 [batch, 4, 84, 84] to F32 [batch, 512] inside the model."""

    def __init__(self, observation_space: gym.Space):
        super().__init__(observation_space, 512)
        self.network = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3), nn.ReLU(), nn.Flatten(),
            nn.Linear(3136, 512), nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.dtype != torch.uint8 or tuple(observations.shape[1:]) != (4, 84, 84):
            raise ValueError("model observations must be U8 [batch, 4, 84, 84]")
        return self.network(observations.float() / 255.0)


class ByteActorCriticPolicy(ActorCriticCnnPolicy):
    """Passes U8 observations directly to the shared feature model."""

    def extract_features(self, obs, features_extractor=None):
        return (self.features_extractor if features_extractor is None else features_extractor)(obs)

    def predict_values(self, obs):
        features = self.vf_features_extractor(obs)
        return self.value_net(self.mlp_extractor.forward_critic(features))

    def get_distribution(self, obs):
        features = self.pi_features_extractor(obs)
        return self._get_action_dist_from_latent(self.mlp_extractor.forward_actor(features))


class ByteQNetwork(QNetwork):
    """Passes U8 observations directly to the Q feature model."""

    def extract_features(self, obs, features_extractor):
        return features_extractor(obs)


class ByteDQNPolicy(DQNPolicy):
    def make_q_net(self):
        return ByteQNetwork(**self._update_features_extractor(self.net_args, features_extractor=None)).to(self.device)


class AlignedReplayBuffer(ReplayBuffer):
    """CPU U8 stacks share next rows; truncated terminal stacks are saved separately."""

    def __init__(self, *args, **kwargs):
        kwargs["optimize_memory_usage"] = True
        kwargs["handle_timeout_termination"] = False
        super().__init__(*args, **kwargs)
        if self.n_envs != 1 or self.observations.dtype != np.uint8:
            raise ValueError("replay requires one environment and U8 observations")
        self.truncated_observations: dict[int, np.ndarray] = {}

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        if obs.dtype != np.uint8 or next_obs.dtype != np.uint8:
            raise ValueError("replay observations must remain U8")
        position = self.pos
        self.truncated_observations.pop(position, None)
        timeout = bool(infos[0].get("TimeLimit.truncated", False))
        if timeout:
            self.truncated_observations[position] = next_obs[0].copy()
        super().add(obs, next_obs, action, reward, np.asarray(done) & ~np.asarray([timeout]), infos)

    def sample(self, batch_size: int, env=None) -> ReplayBufferSamples:
        count = self.buffer_size - 1 if self.full else self.pos
        if batch_size > count:
            raise ValueError("replay sample exceeds available transitions")
        # Choose unique rows with O(batch_size) temporary storage, excluding the overwrite frontier.
        swaps: dict[int, int] = {}
        indices = np.empty(batch_size, dtype=np.int64)
        for index in range(batch_size):
            candidate = int(np.random.randint(index, count))
            indices[index] = swaps.get(candidate, candidate)
            swaps[candidate] = swaps.get(index, index)
        if self.full:
            indices = (indices + self.pos + 1) % self.buffer_size
        return self._get_samples(indices, env)

    def _get_samples(self, batch_inds, env=None) -> ReplayBufferSamples:
        observations = self.observations[batch_inds, 0]
        next_observations = self.observations[(batch_inds + 1) % self.buffer_size, 0].copy()
        for row, index in enumerate(batch_inds):
            if int(index) in self.truncated_observations:
                next_observations[row] = self.truncated_observations[int(index)]
        return ReplayBufferSamples(
            self.to_torch(observations), self.to_torch(self.actions[batch_inds, 0]),
            self.to_torch(next_observations), self.to_torch(self.dones[batch_inds, 0].reshape(-1, 1)),
            self.to_torch(self.rewards[batch_inds, 0].reshape(-1, 1)),
        )


class MatchedPPO(PPO):
    """Uses PPO2 value clipping and sample standard deviation in the SB3 update."""

    def loss(self, batch, clip):
        values, log_prob, entropy = self.policy.evaluate_actions(batch.observations, batch.actions.long().flatten())
        values = values.flatten()
        advantages = batch.advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        ratio = (log_prob - batch.old_log_prob).exp()
        policy_loss = -torch.minimum(advantages * ratio, advantages * ratio.clamp(1 - clip, 1 + clip)).mean()
        clipped_values = batch.old_values + (values - batch.old_values).clamp(-clip, clip)
        value_loss = torch.maximum((values - batch.returns).square(), (clipped_values - batch.returns).square()).mean()
        return policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy.mean()

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)

        def update(loss):
            self.policy.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        timer = getattr(self, "benchmark_phase_timer", None)
        loss_for = instrument(timer, "learner_forward", self.loss)
        update = instrument(timer, "learner_backward_optimizer", update)
        for _ in range(self.n_epochs):
            for batch in self.rollout_buffer.get(self.batch_size):
                update(loss_for(batch, clip))
                self.benchmark_updates = getattr(self, "benchmark_updates", 0) + 1
            self._n_updates += 1


class MatchedDQN(DQN):
    """Uses MSE without gradient clipping and an absolute transition epsilon schedule."""

    epsilon_annealing_steps = WORKLOADS["dqn"]["epsilon_annealing_steps"]

    def _on_step(self) -> None:
        self._n_calls += 1
        if self.num_timesteps % self.target_update_interval == 0:
            self.q_net_target.load_state_dict(self.q_net.state_dict())
        self.exploration_rate = epsilon(self.num_timesteps, self.exploration_initial_eps,
                                        self.exploration_final_eps, self.epsilon_annealing_steps)

    def loss(self, observations, actions, next_observations, rewards, dones):
        return dqn_loss(self.q_net, self.q_net_target, self.gamma,
                        observations, actions, next_observations, rewards, dones)

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size)
            loss = self.loss(batch.observations, batch.actions, batch.next_observations,
                             batch.rewards, batch.dones)
            self.policy.optimizer.zero_grad()
            loss.backward()
            self.policy.optimizer.step()
            self.benchmark_updates = getattr(self, "benchmark_updates", 0) + 1
        self._n_updates += gradient_steps


def dqn_loss(online, target, gamma, observations, actions, next_observations, rewards, dones):
    with torch.no_grad():
        targets = rewards + (1 - dones) * gamma * target(next_observations).max(1, keepdim=True).values
    predictions = online(observations).gather(1, actions.long())
    return nn.functional.mse_loss(predictions, targets)


def epsilon(timestep: int, initial: float, final: float, annealing_steps: int) -> float:
    return initial - (initial - final) * min(timestep / annealing_steps, 1.0)


def assert_parameter_count(model: nn.Module, config: dict) -> None:
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != config["trainable_parameters"]:
        raise ValueError(f"model has {count} parameters, expected {config['trainable_parameters']}")


def make_sb3_runner(args, device, compiler=None):
    config = args.config
    common = dict(learning_rate=config["learning_rate"], gamma=config["gamma"], device=device, seed=SEED, verbose=0)
    policy = dict(net_arch=[], features_extractor_class=NatureCNN, normalize_images=False,
                  optimizer_kwargs={"eps": config["adam_epsilon"], "weight_decay": 0.0})
    if args.algorithm == "ppo":
        if args.run:
            envs = DummyVecEnv([cartpole_factory(config) for _ in range(config["environments"])])
            arch = [config["hidden_width"]] * 2
            policy = dict(net_arch=dict(pi=arch, vf=arch), activation_fn=nn.Tanh,
                          optimizer_kwargs=policy["optimizer_kwargs"])
            policy_class = "MlpPolicy"
        else:
            factories = [environment_factory(args.rom, index, config) for index in range(config["environments"])]
            envs = SubprocVecEnv(factories, start_method=getattr(args, "worker_start", "spawn"))
            policy_class = ByteActorCriticPolicy
        model = MatchedPPO(policy_class, envs, n_steps=config["steps_per_environment"],
                           batch_size=config["mini_batch_size"], n_epochs=config["ppo_epochs"],
                           gae_lambda=config["gae_lambda"], clip_range=config["clip_range"],
                           vf_coef=config["value_coefficient"], ent_coef=config["entropy_coefficient"],
                           max_grad_norm=config["max_gradient_norm"], policy_kwargs=policy, **common)
        assert_parameter_count(model.policy, config)
        if model.rollout_buffer.observations.dtype != np.dtype(config["observation_dtype"]):
            raise ValueError("rollout observations do not match the workload dtype")
        if compiler:
            compiler.method(model.policy)
            compiler.method(model, "loss")
            predict = model.policy.predict_values
            compiled_value = compiler.function(predict)
            model.policy.predict_values = lambda obs: (
                compiled_value(obs) if len(obs) == config["environments"] else predict(obs)
            )
    else:
        envs = DummyVecEnv([environment_factory(args.rom, 0, config)])
        model = MatchedDQN(ByteDQNPolicy, envs, buffer_size=config["replay_capacity"],
                           batch_size=config["batch_size"], learning_starts=config["training_start"],
                           train_freq=(config["update_frequency"], "step"), gradient_steps=1,
                           target_update_interval=config["target_update_interval"],
                           exploration_initial_eps=config["epsilon_initial"], exploration_final_eps=config["epsilon_final"],
                           replay_buffer_class=AlignedReplayBuffer, policy_kwargs=policy, **common)
        model.epsilon_annealing_steps = config["epsilon_annealing_steps"]
        assert_parameter_count(model.q_net, config)
        if compiler:
            compiler.method(model.q_net)
            compiler.method(model, "loss")
    instrument_sb3(getattr(args, "phase_timer", None), model, ppo=args.algorithm == "ppo")
    first_call = True

    def run(steps):
        nonlocal first_call
        model.learn(total_timesteps=steps, reset_num_timesteps=first_call, log_interval=None)
        if first_call and compiler and args.algorithm == "dqn":
            model.predict(model._last_obs, deterministic=True)
        first_call = False

    return run, envs.close, f"{importlib.metadata.version('stable-baselines3')} (adapted)", model


def orthogonal(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def cartpole_factory(config):
    def create():
        return gym.make(config["environment"], max_episode_steps=config["max_episode_steps"])

    return create


class CleanRLClassicPPOModel(nn.Module):
    """Separate tanh MLPs from CleanRL's ppo.py."""

    def __init__(self, config):
        super().__init__()
        width = config["hidden_width"]

        def network(outputs, gain):
            return nn.Sequential(
                orthogonal(nn.Linear(config["observation_shape"][0], width), 2**0.5), nn.Tanh(),
                orthogonal(nn.Linear(width, width), 2**0.5), nn.Tanh(),
                orthogonal(nn.Linear(width, outputs), gain),
            )

        self.actor = network(config["actions"], 0.01)
        self.critic = network(1, 1.0)

    def action_and_value(self, observations, actions=None):
        distribution = Categorical(logits=self.actor(observations))
        actions = distribution.sample() if actions is None else actions
        return actions, distribution.log_prob(actions), distribution.entropy(), self.value(observations)

    def value(self, observations):
        return self.critic(observations).flatten()


class CleanRLPPOModel(nn.Module):
    """Shared Atari encoder and heads from CleanRL's ppo_atari.py."""

    def __init__(self, observation_space, actions=4):
        super().__init__()
        self.encoder = NatureCNN(observation_space)
        for layer in self.encoder.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                orthogonal(layer, 2**0.5)
        self.actor = orthogonal(nn.Linear(512, actions), 0.01)
        self.critic = orthogonal(nn.Linear(512, 1), 1.0)

    def action_and_value(self, observations, actions=None):
        """Maps U8 [batch, 4, 84, 84] to action, log probability, entropy and value [batch]."""
        features = self.encoder(observations)
        distribution = Categorical(logits=self.actor(features))
        actions = distribution.sample() if actions is None else actions
        return actions, distribution.log_prob(actions), distribution.entropy(), self.critic(features).flatten()

    def value(self, observations):
        """Maps U8 [batch, 4, 84, 84] to F32 values [batch]."""
        return self.critic(self.encoder(observations)).flatten()


class CleanRLDQNModel(nn.Module):
    def __init__(self, observation_space):
        super().__init__()
        self.encoder = NatureCNN(observation_space)
        self.head = nn.Linear(512, 4)

    def forward(self, observations):
        """Maps U8 [batch, 4, 84, 84] to F32 Q values [batch, 4]."""
        return self.head(self.encoder(observations))


def make_cleanrl_ppo_runner(args, device, compiler=None):
    config = args.config
    environments = config["environments"]
    horizon = config["steps_per_environment"]
    rollout_size = config["rollout_size"]
    batch_size = config["mini_batch_size"]
    clip = config["clip_range"]
    gamma, gae_lambda = config["gamma"], config["gae_lambda"]
    autoreset = gym.vector.AutoresetMode.SAME_STEP
    rnd = None
    if args.run:
        envs = gym.vector.SyncVectorEnv([cartpole_factory(config) for _ in range(environments)],
                                        autoreset_mode=autoreset)
        model = CleanRLClassicPPOModel(config).to(device)
        source = "ppo.py"
    else:
        envs = gym.vector.AsyncVectorEnv(
            [environment_factory(args.rom, index, config) for index in range(environments)],
            context=getattr(args, "worker_start", "spawn"), autoreset_mode=autoreset,
        )
        model = CleanRLPPOModel(envs.single_observation_space, config.get("actions", 4)).to(device)
        source = "ppo_atari.py"
        if args.algorithm == "rnd":
            from rnd import Distillation

            rnd = Distillation(config, device)
            if compiler:
                compiler.method(rnd.target)
                compiler.method(rnd.predictor)
            source = "ppo_rnd_envpool.py"
    assert_parameter_count(model, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], eps=config["adam_epsilon"])
    model.benchmark_updates = 0
    model.num_timesteps = 0
    shape = (horizon, environments)
    dtype = torch.from_numpy(np.empty(0, dtype=config["observation_dtype"])).dtype
    observations = torch.zeros(shape + tuple(config["observation_shape"]), dtype=dtype, device=device)
    actions = torch.zeros(shape, dtype=torch.long, device=device)
    log_probs = torch.zeros(shape, device=device)
    rewards = torch.zeros(shape, device=device)
    episode_ends = torch.zeros(shape, dtype=torch.bool, device=device)
    values = torch.zeros(shape, device=device)
    reset, _ = envs.reset(seed=[SEED + index for index in range(environments)])
    next_observation = torch.as_tensor(reset, device=device)
    timer = getattr(args, "phase_timer", None)
    env_step = instrument(timer, "env_step", envs.step)
    rollout_action = compiler.function(model.action_and_value) if compiler else model.action_and_value
    rollout_value = compiler.function(model.value) if compiler else model.value

    @torch.no_grad()
    def prepare(next_observation):
        next_value = rollout_value(next_observation)
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(environments, device=device)
        for step in reversed(range(horizon)):
            mask = (~episode_ends[step]).float()
            delta = rewards[step] + gamma * next_value * mask - values[step]
            gae = delta + gamma * gae_lambda * mask * gae
            advantages[step] = gae
            next_value = values[step]
        return advantages, advantages + values

    def loss_for(obs, chosen_actions, old_log_probs, advantage, returns, old_values):
        _, log_prob, entropy, value = model.action_and_value(obs, chosen_actions)
        ratio = (log_prob - old_log_probs).exp()
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        policy_loss = -torch.minimum(advantage * ratio, advantage * ratio.clamp(1 - clip, 1 + clip)).mean()
        clipped = old_values + (value - old_values).clamp(-clip, clip)
        value_loss = torch.maximum((value - returns).square(), (clipped - returns).square()).mean()
        return policy_loss + config["value_coefficient"] * value_loss - config["entropy_coefficient"] * entropy.mean()

    if compiler:
        loss_for = compiler.function(loss_for)
    loss_for = instrument(timer, "learner_forward", loss_for)

    def learn(advantages, returns):
        flat_obs = observations.flatten(0, 1)
        flat_actions, flat_log_probs = actions.flatten(), log_probs.flatten()
        flat_advantages, flat_returns, flat_values = advantages.flatten(), returns.flatten(), values.flatten()

        def batch_loss(batch):
            return loss_for(flat_obs[batch], flat_actions[batch], flat_log_probs[batch],
                            flat_advantages[batch], flat_returns[batch], flat_values[batch])

        def update(loss):
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config["max_gradient_norm"])
            optimizer.step()

        update = instrument(timer, "learner_backward_optimizer", update)
        indices = np.arange(rollout_size)
        for _ in range(config["ppo_epochs"]):
            np.random.shuffle(indices)
            for start in range(0, rollout_size, batch_size):
                update(batch_loss(indices[start:start + batch_size]))
                model.benchmark_updates += 1

    prepare = instrument(timer, "advantage", prepare)
    learn = instrument(timer, "learner_other", learn)
    if rnd is not None:
        update_rnd = instrument(timer, "rnd", rnd.update_if_ready)
        novelty = instrument(timer, "rnd", rnd.reward)

    def collect():
        nonlocal next_observation
        for step in range(horizon):
            if rnd is not None:
                update_rnd()
            observations[step] = next_observation
            with torch.no_grad():
                action, log_prob, _, value = rollout_action(next_observation)
            actions[step], log_probs[step], values[step] = action, log_prob, value
            obs, reward, terminated, truncated, info = env_step(action.cpu().numpy())
            model.num_timesteps += environments
            next_observation = torch.as_tensor(obs, device=device)
            step_reward = torch.as_tensor(reward, dtype=torch.float32, device=device)
            if rnd is not None:
                done = np.flatnonzero(terminated | truncated)
                rnd_observation = next_observation
                if len(done):
                    rnd_observation = next_observation.clone()
                    terminal = np.stack([info["final_obs"][index] for index in done])
                    rnd_observation[done] = torch.as_tensor(terminal, device=device)
                step_reward = novelty(rnd_observation, step_reward)
            indices = np.flatnonzero(truncated & ~terminated)
            if len(indices):
                terminal = np.stack([info["final_obs"][index] for index in indices])
                with torch.no_grad():
                    step_reward[indices] += gamma * model.value(torch.as_tensor(terminal, device=device))
            rewards[step] = step_reward
            episode_ends[step] = torch.as_tensor(terminated | truncated, device=device)

    collect = instrument(timer, "rollout", collect)

    def run(steps):
        for _ in range(steps // rollout_size):
            collect()
            learn(*prepare(next_observation))

    return run, envs.close, f"cleanrl/{source}@e421c2e5 (adapted)", model


def make_cleanrl_dqn_runner(args, device, compiler=None):
    config = args.config
    env = environment_factory(args.rom, 0, config)()
    online = CleanRLDQNModel(env.observation_space).to(device)
    target = CleanRLDQNModel(env.observation_space).to(device)
    target.load_state_dict(online.state_dict())
    assert_parameter_count(online, config)
    optimizer = torch.optim.Adam(online.parameters(), lr=config["learning_rate"], eps=config["adam_epsilon"])
    online.benchmark_updates = 0
    if compiler:
        compiler.method(online)
    replay = AlignedReplayBuffer(config["replay_capacity"], action_space=env.action_space, observation_space=env.observation_space, device=device)
    observation, _ = env.reset(seed=SEED)
    total_steps = 0
    timer = getattr(args, "phase_timer", None)
    env_step = instrument(timer, "env_step", env.step)
    env_reset = instrument(timer, "env_step", env.reset)

    def greedy_action():
        with torch.no_grad():
            return int(online(torch.as_tensor(observation[None], device=device)).argmax(1).item())

    def loss_for(observations, actions, next_observations, rewards, dones):
        return dqn_loss(online, target, config["gamma"], observations, actions, next_observations, rewards, dones)

    if compiler:
        loss_for = compiler.function(loss_for)

    def learn():
        batch = replay.sample(config["batch_size"])
        loss = loss_for(batch.observations, batch.actions, batch.next_observations, batch.rewards, batch.dones)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        online.benchmark_updates += 1

    learn = instrument(timer, "learner", learn)

    def run(steps):
        nonlocal observation, total_steps
        if compiler and total_steps == 0:
            greedy_action()
        for _ in range(steps):
            total_steps += 1
            if random.random() < epsilon(total_steps - 1, config["epsilon_initial"],
                                         config["epsilon_final"], config["epsilon_annealing_steps"]):
                action = env.action_space.sample()
            else:
                action = greedy_action()
            next_observation, reward, terminated, truncated, _ = env_step(action)
            replay.add(observation[None], next_observation[None], np.asarray([action]), np.asarray([reward]),
                       np.asarray([terminated or truncated]), [{"TimeLimit.truncated": truncated and not terminated}])
            observation = next_observation
            if terminated or truncated:
                observation, _ = env_reset()
            if total_steps > config["training_start"] and total_steps % config["update_frequency"] == 0:
                learn()
            if total_steps % config["target_update_interval"] == 0:
                target.load_state_dict(online.state_dict())

    return run, env.close, "cleanrl/dqn_atari.py@e421c2e5 (adapted)", online


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def run_benchmark(args, device, compiler):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    mode = args.phase_mode or "synchronized"
    if mode == "gpu-timeline" and device.type != "cuda":
        raise ValueError("gpu-timeline phase mode requires CUDA")
    args.phase_timer = PhaseTimer(lambda: synchronize(device), mode) if args.phases or args.phase_mode else None
    if args.algorithm == "td3":
        run, close, version, model = make_td3_runner(args, device, compiler)
    elif args.framework == "sb3":
        run, close, version, model = make_sb3_runner(args, device, compiler)
    elif args.algorithm in ("ppo", "rnd"):
        run, close, version, model = make_cleanrl_ppo_runner(args, device, compiler)
    else:
        run, close, version, model = make_cleanrl_dqn_runner(args, device, compiler)
    try:
        run(args.warmup_steps)
        warmup_updates = model.benchmark_updates
        warmup_actor_updates = getattr(model, "benchmark_actor_updates", 0)
        if (args.run or args.algorithm == "rnd") and model.num_timesteps != args.warmup_steps:
            raise ValueError("runner collected a different number of warmup transitions")
        synchronize(device)
        if compiler is not None:
            compiler.measuring = True
        if args.phase_timer is not None:
            args.phase_timer.start_window()
        start = time.perf_counter()
        timer = args.phase_timer
        try:
            run(args.steps)
            if mode != "gpu-timeline":
                synchronize(device)
                end = time.perf_counter()
        finally:
            if timer is not None:
                finished = timer.end_window()
                if finished is not None:
                    end = finished
        elapsed = end - start
        optimizer_steps = model.benchmark_updates - warmup_updates
        actor_updates = getattr(model, "benchmark_actor_updates", 0) - warmup_actor_updates
        if args.algorithm in ("ppo", "rnd"):
            expected_updates = args.steps // args.config["mini_batch_size"] * args.config["ppo_epochs"]
        elif args.algorithm == "td3":
            expected_updates = args.steps
            if actor_updates != args.steps // args.config["policy_delay"]:
                raise ValueError(f"unexpected actor update count: {actor_updates}")
        else:
            frequency = args.config["update_frequency"]
            before = max(args.warmup_steps, args.config["training_start"]) // frequency
            after = (args.warmup_steps + args.steps) // frequency
            expected_updates = max(0, after - before)
        if (args.run or args.algorithm == "rnd") and model.num_timesteps != args.warmup_steps + args.steps:
            raise ValueError("runner collected a different number of measured transitions")
        if optimizer_steps != expected_updates:
            raise ValueError(f"runner performed {optimizer_steps} optimizer steps, expected {expected_updates}")
    finally:
        close()
    workers = args.config["environments"] if args.algorithm in ("ppo", "rnd") and not args.run else 0
    return dict(run=args.run, algorithm=args.algorithm, framework=args.framework, framework_version=version,
                  backend=f"torch {torch.__version__}", ale_version=ale_py.__version__, device=args.device,
                  threads=args.threads, environment_workers=workers,
                  worker_kind="processes" if workers else "none",
                  worker_start=args.worker_start if workers else None,
                  phase_seconds=dict(args.phase_timer.seconds) if args.phase_timer else None,
                  measured_steps=args.steps, warmup_steps=args.warmup_steps,
                  optimizer_steps=optimizer_steps, actor_updates=actor_updates if args.algorithm == "td3" else None,
                  elapsed_seconds=elapsed, steps_per_second=args.steps / elapsed, config=args.config)


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if args.device == "metal" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal is unavailable")
    device = torch.device("mps" if args.device == "metal" else args.device)
    tf32 = configure_tf32(device, args.cuda_matmul_tf32 == "on")
    result, optimization = run_with_compilation(args.python_compile, device,
                                                lambda compiler: run_benchmark(args, device, compiler))
    result.update(autotuning="not applicable", tf32=tf32)
    result.update(optimization)
    print(f"BENCH_RESULT={json.dumps(result, sort_keys=True)}")


if __name__ == "__main__":
    main()
