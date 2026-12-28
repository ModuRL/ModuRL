import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv
import benchmark
from compilation import Compilation, CompileUnavailable, configure_tf32, run_with_compilation
from rnd import Distillation
from phases import PhaseTimer, instrument_sb3


class ByteGym(gym.Env):
    action_space = gym.spaces.Discrete(4)
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.full((4, 84, 84), 10, dtype=np.uint8), {}

    def step(self, action):
        self.steps += 1
        return np.full((4, 84, 84), 20, dtype=np.uint8), 1.0, False, self.steps == 2, {}


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_compile_unavailability_reruns_eager_and_reports_the_reason(self):
        modes = []

        def run(compiler):
            modes.append(compiler is not None)
            if compiler:
                compiler.measuring = True
                compiler.backend(None, None)
            return "eager timing"

        with patch.object(Compilation, "check_toolchain"):
            result, metadata = run_with_compilation("on", torch.device("cpu"), run)
        self.assertEqual(modes, [True, False])
        self.assertEqual(result, "eager timing")
        self.assertEqual(metadata["fusion"], "eager (compile unavailable)")
        self.assertIn("new graph during measurement", metadata["compile_error"])
        self.assertEqual(metadata["compiled_graphs"], 0)

        with patch.object(Compilation, "check_toolchain", side_effect=CompileUnavailable("missing compiler")):
            modes.clear()
            _, metadata = run_with_compilation("on", torch.device("cpu"), run)
            self.assertEqual(modes, [False])
            self.assertIn("missing compiler", metadata["compile_error"])
            _, metadata = run_with_compilation("off", torch.device("cpu"), run)
            self.assertEqual(metadata["fusion"], "eager")
            self.assertNotIn("compile_error", metadata)

    def test_fixed_shapes_do_not_request_new_graphs_during_training(self):
        compiler = Compilation()
        layer = torch.nn.Linear(4, 2)
        inputs = torch.rand(8, 4)
        with patch.object(torch._inductor, "compile", side_effect=lambda graph, _: graph.forward):
            compiler.method(layer)
            layer(inputs).square().mean().backward()
            self.assertEqual(compiler.graphs, 1)
            compiler.measuring = True
            for _ in range(2):
                layer(inputs).square().mean().backward()
            self.assertEqual(compiler.graphs, 1)

    def test_cuda_tf32_flags_match_requested_matmul_and_convolution(self):
        matmul = torch.backends.cuda.matmul.allow_tf32
        convolution = torch.backends.cudnn.allow_tf32
        try:
            self.assertEqual(configure_tf32(torch.device("cuda"), False),
                             dict(matmul=False, convolution=True))
            self.assertEqual(configure_tf32(torch.device("cuda"), True),
                             dict(matmul=True, convolution=True))
            self.assertIsNone(configure_tf32(torch.device("cpu"), True))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = matmul
            torch.backends.cudnn.allow_tf32 = convolution

    def test_replay_preserves_truncated_terminal_observations_after_reset(self):
        replay = benchmark.AlignedReplayBuffer(8, action_space=ByteGym.action_space, observation_space=ByteGym.observation_space, device="cpu")
        shape = (1, 4, 84, 84)
        replay.add(np.full(shape, 10, np.uint8), np.full(shape, 200, np.uint8),
                   np.array([1]), np.array([1.0]), np.array([True]), [{"TimeLimit.truncated": True}])
        replay.add(np.full(shape, 20, np.uint8), np.full(shape, 30, np.uint8),
                   np.array([2]), np.array([1.0]), np.array([False]), [{}])
        batch = replay._get_samples(np.array([0, 1]))
        self.assertEqual(batch.observations.dtype, torch.uint8)
        self.assertEqual(batch.next_observations.dtype, torch.uint8)
        self.assertEqual(batch.observations.device.type, "cpu")
        self.assertTrue(torch.all(batch.next_observations[0] == 200))
        self.assertTrue(torch.all(batch.dones == 0))
        self.assertFalse(hasattr(replay, "next_observations"))

    def test_full_replay_samples_unique_rows_and_excludes_frontier(self):
        replay = benchmark.AlignedReplayBuffer(8, action_space=ByteGym.action_space, observation_space=ByteGym.observation_space, device="cpu")
        shape = (1, 4, 84, 84)
        for index in range(10):
            replay.add(np.full(shape, index, np.uint8), np.full(shape, index + 1, np.uint8),
                       np.array([index]), np.array([0.0]), np.array([False]), [{}])
        batch = replay.sample(7)
        self.assertEqual(len(torch.unique(batch.actions)), 7)
        self.assertNotIn(2, batch.actions.flatten().tolist())

    def test_sb3_ppo_retains_bytes_through_collection_and_training(self):
        env = DummyVecEnv([ByteGym, ByteGym])
        model = benchmark.MatchedPPO(benchmark.ByteActorCriticPolicy, env, n_steps=2, batch_size=4,
                                     n_epochs=1, learning_rate=2.5e-4, clip_range=0.1,
                                     vf_coef=0.25, ent_coef=0.01, device="cpu",
                                     policy_kwargs=dict(net_arch=[], features_extractor_class=benchmark.NatureCNN,
                                                        normalize_images=False))
        received = []
        handle = model.policy.features_extractor.register_forward_pre_hook(
            lambda module, inputs: received.append(inputs[0].dtype))
        before = model.policy.action_net.weight.detach().clone()
        try:
            model.learn(4)
            self.assertEqual(model.rollout_buffer.observations.dtype, np.uint8)
            self.assertTrue(received)
            self.assertTrue(all(dtype == torch.uint8 for dtype in received))
            self.assertFalse(torch.equal(before, model.policy.action_net.weight))
            benchmark.assert_parameter_count(model.policy, benchmark.WORKLOADS["ppo"])
        finally:
            handle.remove()
            env.close()

    def test_sb3_dqn_retains_cpu_byte_replay_during_training(self):
        env = DummyVecEnv([ByteGym])
        model = benchmark.MatchedDQN(benchmark.ByteDQNPolicy, env, buffer_size=16, learning_starts=4,
                                     train_freq=4, gradient_steps=1, batch_size=4, target_update_interval=4,
                                     replay_buffer_class=benchmark.AlignedReplayBuffer, device="cpu",
                                     policy_kwargs=dict(net_arch=[], features_extractor_class=benchmark.NatureCNN,
                                                        normalize_images=False))
        received = []
        handle = model.q_net.features_extractor.register_forward_pre_hook(
            lambda module, inputs: received.append(inputs[0].dtype))
        try:
            model.learn(8)
            self.assertEqual(model._n_updates, 1)
            self.assertEqual(model.replay_buffer.observations.dtype, np.uint8)
            self.assertTrue(received)
            self.assertTrue(all(dtype == torch.uint8 for dtype in received))
            benchmark.assert_parameter_count(model.q_net, benchmark.WORKLOADS["dqn"])
        finally:
            handle.remove()
            env.close()

    def test_sb3_dqn_copies_targets_at_non_training_steps(self):
        config = dict(benchmark.WORKLOADS["dqn"], replay_capacity=24, training_start=4,
                      batch_size=4, update_frequency=4, target_update_interval=3,
                      epsilon_annealing_steps=12)
        args = SimpleNamespace(config=config, algorithm="dqn", run=None, rom=None)
        with patch.object(benchmark, "environment_factory", return_value=ByteGym):
            run, close, _, model = benchmark.make_sb3_runner(args, torch.device("cpu"))
        copied_at = []
        load = model.q_net_target.load_state_dict

        def copy_target(state):
            copied_at.append(model.num_timesteps)
            return load(state)

        try:
            with patch.object(model.q_net_target, "load_state_dict", side_effect=copy_target):
                run(8)
            self.assertEqual(copied_at, [3, 6])
            self.assertEqual(model.benchmark_updates, 1)
            self.assertAlmostEqual(model.exploration_rate, 0.34)
        finally:
            close()

    def test_sb3_only_final_rollout_bootstrap_moves_into_advantage(self):
        calls = []

        class Timer:
            def wrap(self, phase, function):
                def timed(*args, **kwargs):
                    calls.append(phase)
                    return function(*args, **kwargs)
                return timed

        buffer = SimpleNamespace(full=False, compute_returns_and_advantage=lambda: None)
        model = SimpleNamespace(
            rollout_buffer=buffer, policy=SimpleNamespace(predict_values=lambda obs: obs),
            get_env=lambda: SimpleNamespace(step=lambda: None),
            train=lambda: None, collect_rollouts=lambda: None,
        )
        instrument_sb3(Timer(), model, ppo=True)
        self.assertEqual(model.policy.predict_values("terminal"), "terminal")
        self.assertEqual(calls, [])
        buffer.full = True
        self.assertEqual(model.policy.predict_values("last observation"), "last observation")
        buffer.compute_returns_and_advantage()
        self.assertEqual(calls, ["advantage", "advantage"])

    def test_cleanrl_models_accept_only_native_bytes(self):
        for model, config in [(benchmark.CleanRLPPOModel(ByteGym.observation_space), benchmark.WORKLOADS["ppo"]),
                              (benchmark.CleanRLDQNModel(ByteGym.observation_space), benchmark.WORKLOADS["dqn"])]:
            benchmark.assert_parameter_count(model, config)
            observation = torch.full((1, 4, 84, 84), 127, dtype=torch.uint8)
            output = model.value(observation) if isinstance(model, benchmark.CleanRLPPOModel) else model(observation)
            output.sum().backward()
            self.assertEqual(observation.dtype, torch.uint8)
            self.assertEqual(output.dtype, torch.float32)
            self.assertTrue(all(parameter.grad is not None for name, parameter in model.named_parameters()
                                if not name.startswith("actor")))
            with self.assertRaises(ValueError):
                model.encoder(observation.float())

    def test_sb3_td3_does_not_read_losses_for_logging(self):
        config = dict(benchmark.WORKLOADS["td3-pendulum"], batch_size=4, random_steps=5)
        args = SimpleNamespace(config=config, framework="sb3")
        run, close, _, model = benchmark.make_td3_runner(args, torch.device("cpu"))
        losses = []
        item = torch.Tensor.item

        def track(loss_for):
            def wrapped(*args):
                loss = loss_for(*args)
                losses.append(loss)
                return loss
            return wrapped

        def read(tensor):
            self.assertFalse(any(tensor is loss for loss in losses))
            return item(tensor)

        model.critic_loss = track(model.critic_loss)
        model.actor_loss = track(model.actor_loss)
        try:
            with patch.object(torch.Tensor, "item", read):
                run(6)
            self.assertEqual(len(losses), 3)
            self.assertEqual(model.benchmark_updates, 2)
            self.assertEqual(model.benchmark_actor_updates, 1)
        finally:
            close()

    def test_off_policy_compiled_losses_are_warmed_up(self):
        class GraphCheck(Compilation):
            def backend(self, graph, inputs):
                self.assert_warmup()
                return graph.forward

            def assert_warmup(self):
                if self.measuring:
                    raise AssertionError("loss recompiled after warmup")
                self.graphs += 1

        for framework in ("sb3", "cleanrl"):
            for algorithm in ("dqn", "td3"):
                with self.subTest(framework=framework, algorithm=algorithm):
                    name = "td3-pendulum" if algorithm == "td3" else None
                    config = benchmark.WORKLOADS[name or algorithm].copy()
                    if algorithm == "dqn":
                        config.update(replay_capacity=24, training_start=4, batch_size=4)
                    args = SimpleNamespace(config=config, run=name, rom=None,
                                           algorithm=algorithm, framework=framework)
                    compiler = GraphCheck()
                    with patch.object(benchmark, "environment_factory", return_value=ByteGym):
                        factory = (benchmark.make_td3_runner if algorithm == "td3" else
                                   benchmark.make_sb3_runner if framework == "sb3" else
                                   benchmark.make_cleanrl_dqn_runner)
                        run, close, _, model = factory(args, torch.device("cpu"), compiler)
                    try:
                        warmup = config["warmup_steps"] if algorithm == "td3" else 12
                        run(warmup)
                        self.assertGreaterEqual(compiler.graphs, 3 if algorithm == "td3" else 2)
                        before = model.benchmark_updates
                        compiler.measuring = True
                        run(2 if algorithm == "td3" else 4)
                        self.assertEqual(model.benchmark_updates - before, 2 if algorithm == "td3" else 1)
                    finally:
                        close()

    def test_classic_rollouts_and_replay_resume_after_warmup(self):
        device = torch.device("cpu")
        for name in ("ppo-cartpole", "td3-pendulum"):
            config = benchmark.WORKLOADS[name]
            algorithm = name.split("-", 1)[0]
            for framework in ("sb3", "cleanrl"):
                with self.subTest(run=name, framework=framework):
                    args = SimpleNamespace(config=config, run=name, algorithm=algorithm, framework=framework)
                    if algorithm == "td3":
                        factory = benchmark.make_td3_runner
                        measured_steps, updates = 2, 2
                    else:
                        factory = (benchmark.make_sb3_runner if framework == "sb3" else
                                   benchmark.make_cleanrl_ppo_runner)
                        measured_steps, updates = config["rollout_size"], 16
                    run, close, _, model = factory(args, device)
                    try:
                        run(config["warmup_steps"])
                        self.assertEqual(model.num_timesteps, config["warmup_steps"])
                        before = model.benchmark_updates
                        self.assertGreater(before, 0)
                        run(measured_steps)
                        self.assertEqual(model.num_timesteps, config["warmup_steps"] + measured_steps)
                        self.assertEqual(model.benchmark_updates - before, updates)
                        if algorithm == "td3":
                            self.assertEqual(model.benchmark_actor_updates, model.benchmark_updates // 2)
                    finally:
                            close()

    def test_classic_phase_profiles_exclude_warmup(self):
        device = torch.device("cpu")
        for name, algorithm, steps in (("ppo-cartpole", "ppo", 512), ("td3-pendulum", "td3", 2)):
            for framework in ("sb3", "cleanrl"):
                with self.subTest(run=name, framework=framework):
                    timer = PhaseTimer(lambda: None)
                    config = benchmark.WORKLOADS[name]
                    args = SimpleNamespace(config=config, run=name, algorithm=algorithm,
                                           framework=framework, phase_timer=timer)
                    factory = (benchmark.make_td3_runner if algorithm == "td3" else
                               benchmark.make_sb3_runner if framework == "sb3" else
                               benchmark.make_cleanrl_ppo_runner)
                    run, close, _, _ = factory(args, device)
                    try:
                        run(config["warmup_steps"])
                        self.assertFalse(timer.seconds)
                        timer.active = True
                        run(steps)
                        self.assertGreater(timer.seconds["env_step"], 0)
                        if algorithm == "ppo":
                            for phase in ("rollout", "advantage", "learner_forward", "learner_backward_optimizer"):
                                self.assertGreater(timer.seconds[phase], 0)
                        else:
                            self.assertGreater(timer.seconds["learner"], 0)
                    finally:
                        close()

    def test_rnd_mixes_rewards_and_updates_only_the_predictor(self):
        config = dict(benchmark.WORKLOADS[benchmark.RND_RUN], environments=2, rnd_update_proportion=1.0)
        rnd = Distillation(config, torch.device("cpu"))
        observations = torch.full((2, 4, 84, 84), 128, dtype=torch.uint8)
        extrinsic = torch.tensor([0.0, 1.0])
        before = [parameter.clone().detach() for parameter in rnd.predictor.parameters()]
        for _ in range(config["rnd_update_interval"]):
            rnd.update_if_ready()
            reward = rnd.reward(observations, extrinsic)
            self.assertTrue(torch.isfinite(reward).all())
            torch.testing.assert_close(reward[1] - reward[0], torch.tensor(2.0))
        self.assertEqual(rnd.updates, 0)
        rnd.update_if_ready()
        self.assertEqual(rnd.updates, 1)
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, rnd.predictor.parameters())))
        self.assertTrue(all(parameter.grad is None for parameter in rnd.target.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cpu_replay_transfers_bytes_to_cuda_models(self):
        replay = benchmark.AlignedReplayBuffer(8, action_space=ByteGym.action_space, observation_space=ByteGym.observation_space, device="cuda")
        shape = (1, 4, 84, 84)
        for index in range(4):
            replay.add(np.full(shape, index, np.uint8), np.full(shape, index + 1, np.uint8),
                       np.array([index]), np.array([1.0]), np.array([False]), [{}])
        self.assertIsInstance(replay.observations, np.ndarray)
        self.assertEqual(replay.observations.dtype, np.uint8)
        batch = replay.sample(4)
        self.assertEqual(batch.observations.device.type, "cuda")
        self.assertEqual(batch.observations.dtype, torch.uint8)
        self.assertEqual(batch.next_observations.dtype, torch.uint8)
        model = benchmark.CleanRLDQNModel(ByteGym.observation_space).cuda()
        model(batch.observations).mean().backward()
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
