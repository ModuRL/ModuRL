# Changelog

This file tracks public API and caller-visible changes by release.

## 0.2.0 — Unreleased

Changes below are relative to the `v0.1.0` tag and include the current working tree.
The workspace has fully migrated from Candle to Burn: the core crate, every agent, the environment crates, the logger, and the examples use Burn.

### Rust and tensor backend

- Discount `gamma` and advantage-estimation `lambda` parameters now consistently use `f64`,
  including PPO, A2C, DQN/DDQN, GAE, NStep, and UPGO. Callers with `f32` variables must
  convert them to `f64`; custom advantage estimators must update their method signatures.
- PPO and A2C value and entropy loss coefficients and gradient clipping thresholds
  now take `f64`. Q-learning and DDPG/TD3 update logs report learning rates as
  `f64` without rounding them to `f32`. Tensor dtypes are unchanged.
- PPO, A2C, and RND check gradient clipping limits during gradient updates, not at build time.
  A zero limit is allowed. `PPONetwork::backpropagate_loss` now returns `Self::Error`;
  built-in PPO networks and RND report invalid limits through their `ClipGradients` error variants.
- The minimum Rust version increases from 1.88 to 1.96. The Rust edition remains 2024.
- All public APIs use Burn 0.23.0-pre.4 instead of Candle tensors, devices, dtypes, and model parameters.
  Burn tensors include rank and kind in their type: `Tensor<R>`, `Tensor<R, Int>`, and `Tensor<R, Bool>`.
  Candle tensors cannot be passed directly to these APIs.
- Many tensor inputs now take owned tensors instead of references. Clone a tensor when the caller must retain it.
  Fallible component operations still return `Result`; ordinary Burn tensor operations often return tensors directly.
  Do not assume every backend shape or device failure is represented by a ModuRL error.
- Seed tensor sampling with Burn's `Device::seed` instead of Candle's device seeding API.
  Seeded sample sequences can differ between backends, and some backends share RNG state across devices.
  Burn 0.23 reserves a random key when each operation is requested, so the same seed does not
  guarantee the same sequence as Burn 0.22.
- Burn 0.23 removes NdArray. Use a supported CPU backend such as Flex or CubeCL CPU instead.
- Examples retain the WGPU Metal backend through `Device::wgpu_msl`.
- `RunningMeanStd::try_load_file` keeps an in-memory snapshot; replacing or deleting the
  checkpoint after loading no longer affects the loaded statistics.
- `NormalizeRewardGym::new(gym, gamma, &device)` now requires an explicit device for exported
  reward statistics instead of using Burn's default device.
- Added `modurl::tensor_rank::{NextRank, PrevRank}` to infer tensor types with one more or one fewer axis.
  These traits preserve kind without converting values. `NextRank` covers ranks 1–1024; `PrevRank` covers ranks 2–1025.

- Replay insertion now represents truncation as a Bool tensor `[count, 1]`, matching
  termination. Truncation is consumed during aligned next-observation handling, not
  stored as a replay column or included in sampled batches. Insert fields are named
  `truncated` (SAC and DDPG/TD3) or `next_truncated` (DQN/DDQN).
  Truncation still bootstraps; only termination masks Bellman targets.

### Tensor shapes and space traits

- Breaking: generalized `ActionValueCriticNetwork<O: ObservationBatch = Tensor<2>, const A: usize = 2, const C: usize = 3>`,
  `DiscreteVectorHeadCritic<M>` (dropping its `K` kind parameter), `SACReplay<B, A, L>`, `DeterministicReplay<B, A>`,
  `SACAgent`, `DDPGAgent`, and `TD3Agent` over any `ObservationBatch` (removing `const O: usize` and `ObservationKind`).
  `SACAgent`, `DDPGAgent`, and `TD3Agent` now train directly on tuple and custom `ObservationBatch` observations while
  preserving each field's native dtype in replay. Added `SACPolicy` and `SACPolicyModel` (implemented for `MLP`,
  `DuelingMLP`, and `MaskedLogits`; custom SAC policy models add an empty `impl SACPolicyModel<O, AS, A> for MyModel {}`)
  so `LegalActionMaskedObservation` + `MaskedLogits` samples warmup actions uniformly among legal actions and rejects
  all-masked rows during action selection while keeping unmasked warmup uniform. Added
  `ObservationBatch::validate_dtypes_match` and `ObservationBatch::validate` to reject mismatched replay dtypes and
  inconsistent tuple field batch sizes and devices.
- Breaking: added `ObservationBatch::{zeros_like, assign_rows, validate_assign_rows}`, generalized aligned observation replay over any
  `ObservationBatch`, and removed `const R: usize` from `DQNAgent` and `DDQNAgent`. `DQNAgent` and `DDQNAgent` now
  support tuple, `LegalActionMaskedObservation`, and custom `ObservationBatch` observations directly while preserving
  each field's native dtype in replay. Added `QNetwork<O: ObservationBatch>` (implemented for `MLP`, `DuelingMLP`, and
  `MaskedLogits`; custom Q-networks add an empty `impl QNetwork<O> for MyModel {}`) to own epsilon-random action
  sampling, removing the `legal_action_mask(bool)` builder flag and
  `QLearningConfigurationError::LegalActionMaskRequiresRank2`. Replaced `LegalActionsGym`, `LegalActionsMultiGym`, and
  `LegalActionMaskGym` with gyms returning `LegalActionMaskedObservation<O>` directly under
  `LegalActionMaskedObservationSpace<S>` (with `Tensor<2, Bool>` masks), and updated `MaskedLogits` to accept
  `LegalActionMaskedObservation<O>`, so legal-action masking works for any observation type at compile time without
  flat tensor concatenation or agent flags; `Discrete::sample_batch_masked` now takes `&Tensor<2, Bool>`.
- Breaking: generalized `Forward<Input = Tensor<2>>` to take any `Input` type and declare `type Output` and `type Error`
  (removing `const I`, `const O`, `InputKind`, and `OutputKind`). Updated `ProbabilisticPolicy<const A = 2>` and
  `ExpectationPolicy<const A = 2, const C = 3>` to declare `type Observation: ObservationBatch` instead of `const O` and
  `ObservationKind` (built-in tensor `ObservationBatch` implementations start at rank 2, so scalar observations use `[batch, 1]`),
  and updated `PPONetwork<O: ObservationBatch, const L: usize>` to accept any `ObservationBatch` directly
  with `type Latent` (removing `const O`, `const H`, `InputKind`, and `LatentKind`). Both `SharedPPONetwork`/`SeparatePPONetwork`
  and `PPOAgent`/`A2CAgent` now train directly on tuple observations with mixed native dtypes.
- Implemented `ObservationBatch` and `ObservationSpace` for 2- to 12-tuples (`(T0, T1)` through `(T0, ..., T11)`).
  Tuple observation spaces return `Shape::Tuple`, validate matching batch sizes and devices across fields in `contains()`,
  and flow through vectorized, multithreaded, stacked, and device gym wrappers as well as `MultiGymStepInfo::transition_next_observations()`.
- Breaking: removed the observation rank const generic `O` from `Agent<I = (), const A: usize = 2>` and removed the
  transitional `TensorBatchOfRank` marker. `ObservationBatch::replace_rows` generalizes terminal-observation substitution,
  `MultiGymStepInfo::transition_next_observations()` is now generic over `B: ObservationBatch` and returns
  `Result<B, ObservationBatchError>`, and PPO/A2C rollout storage uses `ObservationBatch` directly.
- Breaking: removed the observation rank const generic `O` from `ObservationSpace`, `Gym`, `MultiGym`, `MultiAgentGym`,
  `PerfectStateGym`, `PerfectStateMultiGym`, `LegalActionsGym`, `LegalActionsMultiGym`, and gym wrappers (`VectorizedGymWrapper`,
  `StackedMultiGym`, `MultithreadedVectorizedGymWrapper`, `MultithreadedStackedMultiGym`, `DeviceMultiGymWrapper`,
  `InputMapMultiGymWrapper`, `OutputMapMultiGymWrapper`). `ObservationSpace` now declares `type Batch: ObservationBatch`
  instead of inheriting `TensorBatchTypes<Batch = Tensor<O, Kind>>`, and `MultiGymStepInfo<I, B>` is parameterized by
  batch type `B: ObservationBatch` (default `Tensor<2>`).
- Added `ObservationBatch` and `ObservationBatchError` for fallible tensor batching and row selection.
  Implemented for single tensors. Vectorized, threaded, stacked, and device gym wrappers now use it.
  Their errors (`VectorizedGymError`, `StackedMultiGymError`, and `TensorMapMultiGymError`) add an
  `ObservationBatch` variant wrapping `ObservationBatchError`; existing shape checks keep their errors.
- Breaking: observation and action `shape()` methods now return `Shape::Leaf` or `Shape::Tuple` instead of `Vec<usize>`.
  `Shape` is available in `modurl::prelude`.
  Built-in `BoxSpace` and `Discrete` report `Shape::Leaf`, tuple observation spaces report `Shape::Tuple`, and custom observation spaces can choose their own `ObservationBatch` type.
- Removed the combined `Space` trait. Implement `ActionSpace<A>` for action checks and sampling,
  `ObservationSpace` for observation checks, and `ActionMap<L, A>` for policy-to-environment conversion.
- Action spaces have an associated tensor `Kind` via `TensorBatchTypes`. `ObservationSpace` has an associated
  `Batch: ObservationBatch` and no error type; `ActionSpace` retains `Error`. `contains()` returns `bool`,
  and `shape()` returns the item shape without a batch axis.
- `Discrete::new` returns `Result<Discrete, SpaceError>` and rejects category counts outside `1..=2^24`
  with `SpaceError::InvalidCategoryCount`. Sampling, policy decoding and the DQN/DDQN builders no longer re-check the count.
- Removed unbatched `Space::sample`. Use `ActionSpace::sample_batch(batch_size, device)`.
  Observation-space sampling is no longer part of the observation trait.
- Moved `tensor_from_neurons` to `ActionMap`. Added `policy_shape()` to distinguish policy output shape from environment action shape.
  Continuous mapping still clamps values; discrete mapping selects the largest category score.
- Scalars now have item shape `[1]`, batch shape `[batch_size, 1]`, and frame-stack shape `[stack_size, 1]`.
  The old scalar layouts `[]` and `[batch_size]` are no longer accepted at environment boundaries.
  Rewards, values, log probabilities, entropy, and termination masks also use `[batch_size, 1]`.
  Rollout scalars use `[time, num_envs, 1]`; candidate scalars use `[batch_size, candidate_count, 1]`.
  Reductions over action components retain a trailing scalar axis. Overall scalar losses remain `[1]`.
- `Discrete::shape()` now returns `Shape::Leaf(vec![1])`, rather than a category-logit shape.
  `Discrete::policy_shape()` returns `[action_count]`, including `[1]` for a one-category space.
  Discrete batches use `Int` tensors `[batch_size, 1]`; `sample_batch` produces I32 indices.
  Sampling rejects category counts outside `1..=2^24` with `SpaceError::InvalidCategoryCount`.
- `BoxSpace` becomes `BoxSpace<R = 2>`. Bounds must be Float tensors `[1, ...item_shape]`
  with matching shapes, dtypes, and devices. Membership checks accept batches, not unbatched values.
  `new_with_universal_bounds` and `new_unbounded` take fixed-size shape arrays including the size-one batch axis.
  For vector bounds, replace `[features]` with `[1, features]`.
- Added `SpaceError` for invalid category counts and policy output shapes.
  Sampling and action mapping retain the bounds or policy dtype as documented, including supported F64 paths.

### Environments and agents

- SAC's `samples` builder parameter now takes `usize` (default `1`) instead of
  `NonZeroUsize`; zero returns `SACConfigurationError::ZeroSamples`.
- DQN and DDQN builders now return `QLearningConfigurationError` directly instead of
  `QAgentError`. Configuration-time tensor reads use its `Tensor` variant;
  runtime failures continue to use `QAgentError`. `QLearningConfigurationError`
  no longer implements `Clone`, `Copy`, `PartialEq`, or `Eq` because it can contain
  a tensor read error.
- Added `SACConfigurationError::NonLeafShape` and
  `DeterministicActorCriticConfigurationError::NonLeafShape` for non-leaf action shapes only.
- PPO and A2C use `.logger(...)` instead of `.logging_info(...)` to match the other agents.
- Added `PPOLogger::log_collections(&self) -> bool`, which defaults to `true`.
  Return `false` to skip collection telemetry, episode tracking, and the associated
  device-to-host reward reads without disabling update logging.
- Added optional `PPOAgent` builder settings `.rollout_device(...)` for environment
  collection through `learn` and `.advantage_device(...)` for advantage estimation.
  Both default to unset, preserving device placement.
- Added `SeparatePPONetwork` builder settings `.combined_optimizer(...)` to
  update both models at the actor learning rate in combined-loss mode (unset by
  default).
- Gradient clipping now uses a deterministic fixed-point reduction on devices
  that support F64 and I64.
- All agent optimizers accept constant `f64` learning rates or a `ParameterSchedule`.
  Off-policy updates evaluate the rate at their collection timestep; invalid rates return an error.
  The DDPG/TD3 log entry's `actor_learning_rate` is now optional and is `None` when the actor does not update.

- `Gym`, `MultiGym`, and `Agent` gain action rank parameters (`Gym<I = (), A = 2>`, `MultiGym<I = (), A = 2>`, `Agent<I = (), A = 2>`).
  Action const parameters count batch axes even for `Gym`, whose step actions are unbatched (`PrevRank` determines each unbatched action tensor type).
  `Agent` takes its observation batch and item types from its associated `ObservationSpace`, not a separate rank parameter.
- `Gym` and `MultiGym` replace `SpaceError` and boxed combined spaces with associated `ActionSpace` and `ObservationSpace` types.
  Their space accessors return those types directly. Trait objects must specify both associated space types.
  `Agent` also adds associated space types. Its action-space error is `ActionSpace::Error`; `Agent::SpaceError` is removed.
- `Agent` gains `type TrainingActions`, `act_for_training`, and `learn_from_timesteps` for caller-owned loops; `act` is now provided.
  `ToEnvironmentActions` converts training actions to environment batches on demand; PPO and A2C use `PolicySamples`.
  `PPOError::BatchLengthMismatch` and `A2CError::BatchLengthMismatch` report inconsistent caller-collected batches.
- `Agent::GymError` is replaced by `type Env<'e>`, the environment type `learn` accepts.
  Built-in agents use `dyn MultiGym + 'e` with their gym error type, so environments may borrow locals; `Agent` is no longer dyn compatible.
- `Agent` gains `type ActContext<'c>`, passed as `&mut` to `act_for_training` and `act`; built-in agents use `()`.
- Renamed `ResetInfo::state` and `StepInfo::state` to `observation`.
  Both structures gain an observation tensor type parameter: `ResetInfo<I, T>` and `StepInfo<I, T>`.
- Renamed `StepInfo::done` and MuJoCo's `TaskStep::done` to `terminated`.
  The batched flags `MultiGymStepInfo::dones` and `truncateds` are now `terminated` and `truncated`.
  The `MismatchedTerminationBatch` fields on PPO and A2C errors follow the same naming.
  An episode still ends when either flag is set; the rename does not change bootstrapping.
- Renamed `MultiGymStepInfo::states` to `observations`, `terminal_states` to `terminal_observations`,
  and `transition_next_states()` to `transition_next_observations()`.
  `MultiGymStepInfo<I, B>` uses a batched observation type `B: ObservationBatch` and stores terminal observations as `Option<B::Item>`.
  Rewards are Float `Tensor<2>` shaped `[num_envs, 1]`; termination and truncation remain separate host flags.
  `transition_next_observations()` returns `Result<B, ObservationBatchError>`.
- Vectorized environments retain auto-reset behavior and save terminal observations for transition targets.
  Call the transition helper when targets must use the final observation instead of the reset observation.
- `VectorizedGymWrapper<G, I, BA>` gains an action batch-rank parameter.
  `new(Vec<G>)` now returns `Result` and rejects an empty environment list.
  `From<Vec<G>>` is replaced by `TryFrom<Vec<G>>`; `From<G>` remains available for one environment.
  `envs()` and `envs_mut()` now return slices instead of references to `Vec`.
- `StackedMultiGym<G, I, A>` gains an action rank parameter and retains fallible construction and `TryFrom<Vec<G>>`.
  Inner groups must have matching item shapes and nonzero slot counts.
- Threaded wrappers infer space types from the inner environment instead of taking public space-type and space-error parameters.
  Their type forms are `MultithreadedStackedMultiGym<G, I, A>` and
  `MultithreadedVectorizedGymWrapper<G, I, BA>`.
  Constructors take the associated space values; threaded vectorized construction now returns `Result` and rejects an empty list.
  These wrappers remain behind `multithreading`.
- The `multithreading` feature now enables `rayon`. Added `WorkStealingVectorizedGymWrapper` in
  `modurl::gym` to reset and step `Send` environments on a persistent work-stealing thread pool.
- Updated `VectorizedGymError` and `StackedMultiGymError` for the Burn interfaces.
  Removed `Batch` from both enums.
  Added `VectorizedGymError::Empty` and feature-gated `WorkerDisconnected` variants for threaded failures.
  With `multithreading`, `VectorizedGymError` also adds `InvalidThreadCount` for a zero worker count and
  `ThreadPoolBuild` for Rayon pool construction failures.
  The `expected` and `actual` fields of
  `StackedMultiGymError::IncompatibleObservationShape` and
  `StackedMultiGymError::IncompatibleActionShape` now use `Shape` instead of `Vec<usize>`.
  Candle tensor-error conversions are removed;
  callers must satisfy the documented tensor layouts and backend requirements.
- `PPOAgent` and `A2CAgent` builders remove `.device(...)`. Rollout collection uses the observation device.
- PPO and A2C `act`, `act_for_training`, and `act_deterministic` now run the policy in validation mode (e.g. dropout disabled), matching rollout collection.
- PPO and A2C network builders merge `lr_scheduler`, `actor_lr_scheduler` and `critic_lr_scheduler` into
  `learning_rate`, `actor_learning_rate` and `critic_learning_rate`, which take an `f64` or any `ParameterSchedule`.
  `f64` implements `ParameterSchedule` as a constant. PPO and A2C `set_learning_rate` take the same input,
  replace the schedule from the current training progress, and return
  `PPOConfigurationError::InvalidLearningRate` or `A2CConfigurationError::InvalidLearningRate`,
  respectively, for a nonpositive or non-finite rate.
- A2C builders return `A2CConfigurationError` instead of `PPOConfigurationError`.
  `A2CError::ConfigurationError` wraps the A2C-specific error, and
  `A2CError` no longer converts arbitrary `PPOError` values.
- Agent builders make `.training_horizon(...)` optional. Without it, schedules span the first `learn` call's `num_timesteps`; set it explicitly for chunked training.
- PPO, A2C, DQN, DDQN, SAC, DDPG, and TD3 expose `schedule_progress()` and `set_schedule_progress(...)`
  to save and restore the training horizon and elapsed timesteps without restoring other agent state.
  `ScheduleProgress::training_horizon()` exposes the horizon for checkpoint storage.
- `ScheduleProgress::new` now returns `Result` with `ScheduleProgressError::ZeroTrainingHorizon`
  for `Some(0)` instead of panicking. `None` still defers the horizon (#192).
- PPO and A2C builders replace `gae_lambda` with `advantage_estimator`, which accepts any `AdvantageEstimator`.
  `GAE::new(lambda)` returns `GAEError::InvalidLambda` for invalid lambdas instead of
  `PPOConfigurationError::InvalidGaeLambda`; defaults remain 0.95 for PPO and 1.0 for A2C.
  `AdvantageEstimator::estimate` returns `AdvantageEstimate { advantages, value_targets }`,
  PPO trains the critic toward `value_targets`, and mismatched estimates return
  `AdvantageEstimateMismatch`.
- Add the built-in `NStep::new(n)` advantage estimator for n-step returns; `NStep::new(0)` returns
  `NStepError::ZeroSteps`.
- Add `GAE::with_value_lambda(..)` to use a separate lambda for value targets.
- Add the built-in `UPGO::new(value_estimator)` advantage estimator for upgoing policy updates.

- Added `MultiAgentGym` in `modurl::multi_agent` and the prelude: an ordered group of agents sharing a fixed batch of slots,
  with per-agent spaces, one observation and action batch per agent, joint episode ends, and auto-reset.
  The `ppo_vs_sac_tron` example trains PPO and SAC with caller-owned loops in a shared light-cycle arena.

### Environment wrappers and device placement

- `TimeLimitGym::new`, `MaxAndSkipGym::new`, and `FrameStackGym::new` now return `Result`
  with `TimeLimitGymConfigurationError`, `MaxAndSkipGymConfigurationError`, and
  `FrameStackGymConfigurationError` instead of panicking on zero limits or an invalid frame-stack space.
  `NormalizeRewardGym::new` and `with_clip` return `NormalizeRewardGymConfigurationError`
  for invalid discounts or clipping limits; `NormalizeObservationGym::with_clip` returns
  `NormalizeObservationGymConfigurationError` for invalid clipping limits. Handle these results
  before using the wrappers (#192).
- Normalization wrappers can now save and restore their running statistics, so a trained policy
  is evaluated with the statistics it trained on. `RunningMeanStd` is a public Burn module
  that saves and loads like a model with `save_file`/`try_load_file`; `with_update_statistics(false)` freezes it.
  Exhaustive matches on `NormalizeObservationGymError` and `NormalizeRewardGymConfigurationError`
  need the new `StatisticsSizeMismatch`, `InvalidStatisticsSize`, and `InvalidStatistics` variants.
- Added `NormalizeObservationGymError::NonLeafShape` for non-leaf observation
  shapes; `reset` and `step` check the declared shape before calling the inner gym.
- Added `PerfectStateGym` with `save_state` and `set_state`; core wrappers implement it when their inner gym does.
- `TimeLimitGym::new` takes a `usize` step limit, and its saved state stores the elapsed step count as `usize`.
- Added `PerfectStateMultiGym` with per-slot `save_state` and `set_state`; `VectorizedGymWrapper`, `StackedMultiGym`, and the input, output, and device wrappers implement it when their inner gyms do.
- Added `LegalActionMaskedObservation` and `LegalActionMaskedObservationSpace`, which pair any gym observation with a `Bool` legal-action mask, and `MaskedLogits`, which applies it to policy or Q-network outputs and overrides `QNetwork::sample_random_actions` so DQN/DDQN epsilon-random actions stay legal without any agent flag. `Discrete::sample_batch_masked` samples masked random actions using the backend device RNG. DQN and DDQN epsilon-random actions now sample through the action space on-device, so seeded exploration sequences differ from earlier releases.
- Classic-control environments implement `PerfectStateGym` with saveable runtime and RNG state.
- Replaced `TensorMapMultiGymWrapper` with `InputMapMultiGymWrapper` and `OutputMapMultiGymWrapper`.
  Compose the two wrappers when both directions need mapping.
- Input mapping receives the complete action batch. Output mapping has separate reset and step callbacks;
  the step callback receives the complete `MultiGymStepInfo`, including terminal observations, rewards, flags, and metadata.
  Callbacks return `Result` with a caller-defined mapping error. `TensorMapMultiGymError<E, M = Infallible>`
  separates wrapped environment failures from mapping failures.
  Mapping preserves native tensor kinds and layouts; callbacks control dtypes and devices.
  Space descriptions pass through unchanged, so mapped values must remain consistent with them.
- Added `DeviceMultiGymWrapper::new(gym, environment_device, agent_device)`.
  It sends actions to the environment device and returns observations, rewards, and terminal observations on the agent device.
  Transfers preserve shapes, kinds, and dtypes. Input, output, and device wrappers expose `inner`, `inner_mut`, and `into_inner`.
- Added `RndMultiGymWrapper<G, T, P, B = Tensor<2>>` (with `RndMultiGymConfigurationError` and
  `RndMultiGymError`) for algorithm-agnostic Random Network Distillation over any `MultiGym` whose
  observations implement `ObservationBatch`. It freezes the target network, scores
  `transition_next_observations()`, scales raw intrinsic rewards by the on-device running standard
  deviation of discounted intrinsic returns (non-episodic by default), combines extrinsic and
  intrinsic rewards, and buffers observations with cached target features to update the predictor
  every `update_interval` steps (with optional `update_proportion` masking and gradient clipping).
  Call `flush_predictor_updates()` to train on buffered steps immediately, or `set_training(false)`
  to freeze predictor weights and statistics during evaluation.
- Observation, reward, normalization, statistics, and time-limit wrappers now implement the rank-aware Burn environment traits
  and forward associated space types instead of boxed `Space` values.
  Tensor-read failures use Burn errors where applicable.
- `FrameStackGym` becomes `FrameStackGym<G, BF = 3, S = BoxSpace<BF>>`.
  Its constructor accepts a pre-stacked observation-space type `S`; the space
  must have a leaf shape whose first item axis equals `stack_size`, or it returns
  `FrameStackGymConfigurationError::InvalidObservationSpace`.
  Stacking adds an item axis and preserves native observation kind, including integer and boolean frames.
- Classic-control and Box2D builders in `modurl_gym` remove `.device(...)`. Each environment owns a host RNG seeded through the builder's `.seed(u64)`;
  unseeded environments use OS entropy and do not follow `Device::seed`. Observations, space bounds, and physics remain on CPU.
  LunarLander rendering particles use a separate RNG stream, so rendering no longer changes physics.
- `AntV5`, `HalfCheetahV5`, `HopperV5`, `HumanoidV5`, and `Walker2dV5` remove `.device(...)` from their builders.
  MuJoCo observations and space bounds remain on CPU; environment seeds still control simulation randomness.
  Use a device wrapper around a compatible batched environment for accelerator transfers.

### Models and initialization

- Added `Forward<Input = Tensor<2>>` with associated `Output` and `Error` for fallible model execution on tensor or composite inputs.
  Parameter-owning models also implement Burn's `Module`, which supplies parameter traversal and optimizer integration.
  Implementations exist for `MLP`, `DuelingMLP`, and supported native Burn layers and activations.
- `MLP` and `DuelingMLP` own native Burn layers and parameters instead of Candle layers backed by `VarMap`.
  Builder `.vb(...)` and `.name(...)` are removed. Supply `.options(device)` or `.options((device, dtype))`.
  The configurable constructors are named `builder`; callers still use `Type::builder().option(...).build()`.
- Builder activations use Burn's `Activation` values instead of boxed Candle modules or function callbacks.
  MLP output activation remains optional. Shape-preserving MLP activations reject projected SwiGlu;
  SwiGlu remains usable through its separate `Forward` implementation.
- Removed `MLPInitializer`, `DefaultMLPInitializer`, and `OrthogonalMLPInitializer`.
  Configure `.hidden_initializer(...)`, `.output_initializer(...)`, and optional `.bias_initializer(...)`
  with Burn's `Initializer` instead of `.initializer(...)`.
- Default weights change from Candle linear initialization to Kaiming normal with gain `sqrt(2)`.
  Biases default to input-width-based uniform values; orthogonal weights default to zero biases.
  Explicit bias initialization applies to all linear layers.
- Removed `modurl::init`, including `linear_ortho`, `conv2d_ortho`, and `orthogonal_init`.
  Use native Burn initializers and layer configuration.
- Added `ModelError` for construction and input failures. MLP inputs must match parameter dtype and device,
  as well as feature count. Construction validates feature counts, supported dtypes, initializers, and activation compatibility.

### Policies and distributions

- `ProbabilisticPolicy<A = 2>` declares `type Observation: ObservationBatch`.
  Sampling, mode, and evaluation take owned observation batches. Policy actions remain Float tensors;
  an action map converts them to native environment actions when needed.
- `ExpectationPolicy<A = 2, C = 3>` declares `type Observation: ObservationBatch`, candidate rank `C`, and `CandidateKind`.
  Candidate layouts are `[batch_size, candidate_count, ...event_shape]`;
  weights and log probabilities use `[batch_size, candidate_count, 1]`.
- Added `PolicyTypes`. `ProbabilisticPolicyModel<T>` replaces the distribution-only type parameter and boxed model
  with owned model and distribution types plus observation batch, parameter, and action types.
  The tuple form is `(M, D, (ObservationBatch, Tensor<P>, Tensor<A>))`.
  `new(model, distribution)` constructs a policy directly. Added the `module()` accessor.
  The policy implements Burn's `Module` and visits only the owned model's parameters.
- `ProbabilisticPolicyModelError<ME, DE>` now preserves model and distribution errors separately.
  The policy delegates tensor-contract checks to its components; conversions can be composed explicitly outside or inside the model.
- `Distribution<P = 2, A = 2>` takes rank parameters and owned parameter/action tensors.
  `DifferentiableExpectation<P = 2, A = 2, C = 3>` adds `CandidateKind`.
  `ExpectationTerms<D = 3, K = Float>` stores typed candidate tensors.
- `DistEval::new` and `ExpectationTerms::new` now return `Result<_, DistributionTensorError>`.
  Constructors check relevant dimensions, dtype, and device; expectation terms reject zero candidates.
  Expectation weights must already be normalized.
- Categorical samples and modes remain Float score tensors `[batch_size, categories]`.
  Exact expectations now use Int category indices `[batch_size, categories, 1]`, rather than floating-point indices.
  Added categorical errors for unsupported logit dtypes and category counts outside the index range.
- `GaussianDistribution<A = 2>::new` takes a fixed-size event-shape array instead of `Vec<usize>`.
  Action rank must equal event rank plus one. Scalars require `[1]`; empty event shapes are no longer supported.
  Parameters remain `[batch_size, 2 * event_size]`, with means followed by log standard deviations.
  Candidate rank is inferred through `NextRank`.
- `DistributionTransform` methods now take owned, const-rank Float tensors and preserve rank.
  `AffineTransform<E = 1>` fixes event rank in its type; `from_bounds` takes owned bounds.
  Event dimensions must match exactly; fixed parameters broadcast over documented batch and candidate axes.
  Transformed distributions retain the base distribution's ranks and support Float candidates.
- Distribution and transform error payloads replace Candle tensor errors with `DistributionTensorError`
  or Burn tensor-read errors. Update exhaustive matches and custom transform implementations.

### Objectives, sampling, buffers, and replay

- `bellman_targets` accepts owned Float rewards/next values and a Bool termination mask, all `[batch_size, 1]`.
  It returns `Tensor<2>` directly. Termination blocks bootstrapping; truncation alone does not.
- `clipped_value_loss` accepts owned rank-2 `[batch_size, 1]` tensors and returns a loss tensor `[1]` directly.
  Both objective helpers leave gradient detachment to their callers.
- `sample_u32_inclusive` and `shuffle_with_device_rng` use Burn devices and return `SamplingError`.
  Inclusive integer sampling now rejects endpoints above `2^24 - 1` and reversed ranges.
- Removed `RolloutBuffer` and `RolloutBufferError`; PPO stores rollouts in a `Vec` and batches them itself.
  The public `Experience` trait remains unchanged;
  added `ExperienceBatchError` for incompatible tensor or boolean fields.
- Replay tensor storage uses native rank/kind types and removes autodiff associations from stored experience.
  Public `ExperienceReplay` and `ReplayStorage` method names remain unchanged.
  `ExperienceReplayError::TensorError` and `ReplayStorageError::TensorError`, `MissingBatchDimension`,
  and `ItemShapeMismatch` are removed. `UninitializedEnvironmentCount` becomes `EnvironmentCountNotSet`.
  Added `ReplayStorageError::IndexTooLarge` for indices outside the signed 64-bit range.
  `ReplayStorageError::ObservationBatch` now boxes its error; conversion from `ObservationBatchError` is unchanged.
- Removed `ReplayDeviceStrategy` and `ReplayStorageConfig`. SAC, DDPG, TD3, DQN and DDQN optimize on the device of their model parameters,
  which must share one device (`ModelDevice` otherwise, now also on `QLearningConfigurationError`).
  Replay is stored on that device unless the builder sets `.replay_device(..)`.
  Replay preserves each observation field's native kind and dtype from the first inserted batch,
  rejecting later dtype changes.
  Environment output mapping, model input conversion, or another explicit caller composition can select the representation.
- Replay no longer casts rewards for SAC, DDPG, or TD3. Environment rewards must match the configured
  training dtype and critic outputs; use environment output mapping if the environment needs to emit a different dtype.
- Public Q-learning logs now use Burn tensors: loss `[1]`, selected Q values `[batch_size, 1]`,
  replay rewards `[batch_size, 1]`, and collection rewards `[num_envs, 1]`.
  `QAgentError<GE, ME>` replaces the generic space-error parameter with a model-error parameter;
  space errors use concrete `SpaceError`, and tensor errors use `TensorReadError`.
  Added `QLearningReplayError` and configuration errors for learning rate and observation rank.

### DQN and DDQN

- DQN and DDQN expose the trained online Q-network through `network()`. Save it with Burn's
  `save_file` and reload it through `.online_q_network(...)`. Only model weights are saved;
  replay, optimizer and target-network state are not.
- `DQNAgent<'a, M, S, GE, I = ()>` and `DDQNAgent<'a, M, S, GE, I = ()>` own a concrete Burn model `M`
  and observation space `S`. Native observation kinds, dtypes, and composite `ObservationBatch` layouts are preserved.
- Constructors use `Type::builder()`. Supply `.online_q_network(model)`, a Burn optimizer through `.optimizer(...)`,
  and an explicit `.learning_rate(...)`. Removed `.target_q_network(...)`, `.online_vars(...)`, and `.target_vars(...)`.
- DQN and DDQN have no `.dtype(...)` setting. Replay preserves the environment reward dtype, and learning
  returns an error if the online or target Q-network output uses a different dtype.
  The engine creates a detached target copy and replaces it at each hard-update interval.
- `get_observation_space()` returns `&S`. Both agents implement `Agent<I, 2>`
  with concrete `Discrete` actions and `QAgentError<GE, M::Error>`.
  `act` accepts native observations `[batch_size, ...observation_shape]` and returns U32 Int actions `[batch_size, 1]`.
- DQN still maximizes target-network values. DDQN still selects actions with the online network and evaluates them with the target network.
  Rewards, termination masks, and targets remain `[batch_size, 1]`; only termination suppresses bootstrapping.
- The CartPole executable and Q-learning documentation examples use Burn models, optimizers, and devices.
  The Q grapher accumulates Burn scalars and converts averaged metrics to the existing logger representation.
  CUDA and Metal features enable the corresponding Burn backends.

### Custom MuJoCo environments

- Upgraded `modurl_mujoco` to `mujoco-rs` 7.2.0. MuJoCo 3.17.0 is automatically downloaded
  and statically linked on Linux, Windows, and macOS; no `MUJOCO_DOWNLOAD_DIR` or runtime
  DLL/shared-library configuration is needed. Windows requires MSVC `link.exe` 14.44+
  (Visual Studio 2022 17.14+).
- Added `CustomMujoco<T>`, `MujocoTask`, `MujocoState`, and `TaskStep` in `modurl_mujoco` and its prelude.
  `CustomMujoco::builder()` requires an XML path, task, and fixed observation dimension.
  Optional frame skip defaults to 1; viewer construction remains behind `rendering`.
- `MujocoTask` supplies `observation` and `transition`, with optional `reset_state`, `reset`, and `before_step` hooks.
  Tasks can override `action_dim`, `map_action`, and `physical_control_targets`.
  Default policy actions use `[-1, 1]` and map limited actuators to their XML control ranges.
- `MujocoState` exposes positions, velocities, controls, actuator forces, sensors, contacts per physics substep,
  contact body pairs, body positions and parents, site positions and velocities, site body IDs,
  world contact forces, subtree angular momenta, joint position limits, and the physics timestep.
  `TaskStep` supplies reward, termination, and truncation separately.
- Custom environments expose `seed`, `actuator_count`, `viewer_running`, and `model`.
  Environments loaded from the same XML path share a compiled model while keeping separate simulation state.
- Added `CustomMujoco::edit_model` for fallible numerical physics edits between steps.
  Edits use a private model candidate, persist across resets, and leave the live model unchanged on closure errors or panics.
  Structural model changes require rebuilding the environment. Re-exported `MjModel` and `MjtObjBase` for model inspection and edits.

### Prelude changes

- With `multithreading`, `modurl::prelude` now exports `WorkStealingVectorizedGymWrapper`.
- Exposed `clip_gradients` and `ClipGradientsError` at the crate root and in the prelude.
  The helper clips the global L2 norm of model gradients and rejects invalid limits without modifying gradients.
- Added exports for `Forward`, `ModelError`, `PolicyTypes`, `ActionSpace`, `ObservationSpace`, `ActionMap`, `SpaceError`,
  `DistributionTensorError`, `QLearningReplayError`, `NextRank`, `PrevRank`, and the new input/output/device/RND wrappers
  (`RndMultiGymWrapper`, `RndMultiGymConfigurationError`, `RndMultiGymError`).
- Removed exports for `Space`, `TensorMapMultiGymWrapper`, and the three removed MLP initializer types.
  Buffer and sampling errors remain available through their defining modules.
