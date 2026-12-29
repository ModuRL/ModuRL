# Environment Wrappers

Wrappers change an environment's observations, rewards, metadata, or episode
boundaries while preserving the `Gym` interface. When wrappers are nested, the
innermost wrapper processes a transition first.

## Core Wrappers

These wrappers are available from `modurl::wrappers` and work with any
compatible `Gym`.

| Wrapper | What it does |
| --- | --- |
| `TimeLimitGym` | Sets `truncated` after a fixed number of steps. |
| `RecordEpisodeStatisticsGym` | Adds the completed episode's return and length to `EpisodeStatisticsInfo`. |
| `RecordRawRewardGym` | Copies each reward into `RawRewardInfo` before outer wrappers can change it. |
| `NormalizeObservationGym` | Normalizes each observation component with a running mean and variance, with optional clipping. |
| `NormalizeRewardGym` | Scales rewards by the running standard deviation of discounted rewards, with optional clipping. |
| `FrameStackGym` | Stacks recent observations along a new leading dimension. |
| `MaxAndSkipGym` | Repeats an action, sums its rewards, and max-pools the final two observations. |
| `ClipRewardGym` | Maps each reward to `-1`, `0`, or `1` according to its sign. |

Wrapper order determines which values a wrapper sees. For example, placing
`RecordEpisodeStatisticsGym` inside `ClipRewardGym` records the underlying return
while the agent receives clipped rewards.

### Configuration errors

The following constructors and clipping methods return `Result` instead of
panicking on invalid configuration. Handle the result with `?` or `.expect(...)`
before using the wrapper.

| Method | Error type and rejected configuration |
| --- | --- |
| `TimeLimitGym::new` | `TimeLimitGymConfigurationError::ZeroMaxEpisodeSteps` for a zero step limit. |
| `MaxAndSkipGym::new` | `MaxAndSkipGymConfigurationError::ZeroSkip` for zero action repeats. |
| `FrameStackGym::new` | `FrameStackGymConfigurationError::ZeroStackSize` for a zero stack size, or `FrameStackGymConfigurationError::InvalidObservationSpace` when the supplied observation space has a tuple shape or its leading item axis is missing or differs from the stack size. For a tuple, the error has `leading_axis: None`. |
| `NormalizeRewardGym::new` | `NormalizeRewardGymConfigurationError::InvalidGamma` for a non-finite discount or one outside `0..=1`. |
| `NormalizeRewardGym::with_clip` | `NormalizeRewardGymConfigurationError::InvalidClip` for a non-finite or nonpositive limit. |
| `NormalizeObservationGym::with_clip` | `NormalizeObservationGymConfigurationError::InvalidClip` for a non-finite or nonpositive limit. |

`NormalizeObservationGym::new` remains infallible. For example, clipping requires
handling a result even though creating the observation normalizer does not:

```rust,ignore
let gym = TimeLimitGym::new(gym, 500).expect("nonzero episode limit");
let gym = NormalizeObservationGym::new(gym)
    .with_clip(10.0)
    .expect("finite positive observation clip");
let gym = NormalizeRewardGym::new(gym, 0.99, &device)
    .expect("discount in 0..=1")
    .with_clip(10.0)
    .expect("finite positive reward clip");
```

### Saving normalization statistics

`NormalizeObservationGym` keeps its running mean, variance, and sample count as tensors in
a `RunningMeanStd`, a Burn module; `NormalizeRewardGym` builds one when you call
`statistics()`. Export it with `statistics()`, save it with Burn's `save_file` like a model, and load it with
`try_load_file` into a template from `RunningMeanStd::new(size, &device)`, then pass it to
a new wrapper with `with_statistics` so a trained policy is evaluated or deployed with the
statistics it trained on. Call `with_update_statistics(false)` to keep loaded statistics
fixed during evaluation. The file holds only the statistics, so set the same `with_clip`
limit used in training.

Statistics are kept in `f64` on devices that support it, otherwise in F32. Loading keeps the saved dtype, so load `f64` statistics on a device that supports
`f64`, even if the policy runs on another device. `try_load_file` checks parameter names and shapes but not values, so call
`validate()` before saving and after loading; it also rejects tensors on different devices or with different dtypes.
Loaded statistics own their snapshot, so you can overwrite or delete the checkpoint after loading. Statistics and
model checkpoints are both `.bpk` files but are not interchangeable: each fails to load
into the other.

`NormalizeObservationGym` promotes half-precision (F16 or BF16) statistics to F32 when it
installs or creates them, so updates do not overflow in half precision and an observation
equal to the mean of a zero-variance component gives `0` instead of NaN. For any other value
of that component, its difference from the mean is divided by `sqrt(1e-8)` = `1e-4`, so it
scales by 10,000; set `with_clip` to bound it. `NormalizeRewardGym` keeps its statistics on the host in `f64`, so
stepping a CPU environment never touches the GPU; `statistics()` builds a new
`RunningMeanStd` from them, in `f64` where the device supports it (F32 otherwise, never
half precision), on the device passed to `new` or, if installed via `with_statistics`,
the device of the saved statistics.

`NormalizeObservationGym::statistics()` returns an `Option` because the wrapper sizes
its statistics from the first observation; `NormalizeRewardGym::statistics()` always
has its single component.

| Method | Result |
| --- | --- |
| `RunningMeanStd::from_tensors(mean, variance, count)` / `validate` | `RunningMeanStdError` for empty or mismatched components, tensors on different devices or with different dtypes, a non-finite mean, a negative or non-finite variance, or a nonpositive count. |
| `RunningMeanStd::try_load_file` | Burn's `RecordError` for a missing or corrupt file, a file without statistics, or statistics of a different length than the template. |
| `NormalizeObservationGym::reset` / `step` | `NormalizeObservationGymError::NonLeafShape` if the declared observation shape is a tuple. The wrapper checks before calling the inner gym, even if no statistics were supplied. |
| `NormalizeObservationGym::with_statistics` | Infallible; `reset` and `step` return `NormalizeObservationGymError::StatisticsSizeMismatch` before calling the inner gym when installed or restored statistics differ in length from the declared observation shape (checked once per install), and again if an observation's component count differs. |
| `NormalizeRewardGym::with_statistics` | `NormalizeRewardGymConfigurationError::InvalidStatisticsSize` unless the statistics have exactly one component; `InvalidStatistics` if `validate()` rejects them. |

Both wrappers expose `inner`, `inner_mut`, and `into_inner`. Their saved
`PerfectStateGym` states expose `statistics()` and restore the `update_statistics`
setting. Each wrapped environment keeps its own statistics, so with
`VectorizedGymWrapper` read them from one of `envs()`:

```rust,ignore
// After training: rewards wrap observations, inside a vectorized wrapper.
let reward_gym = &env.envs()[0];
// Check the values first: a NaN reward or observation would otherwise be saved as-is.
let obs_rms = reward_gym.inner().statistics().expect("observed at least once").clone();
obs_rms.validate()?;
obs_rms.save_file("obs_rms.bpk")?;
let reward_rms = reward_gym.statistics();
reward_rms.validate()?;
reward_rms.save_file("reward_rms.bpk")?;

// Evaluation: load into a template of the observation length, then check the values.
// `obs_dim` is the observation's component count, the length the training wrapper saw.
let statistics = RunningMeanStd::new(obs_dim, &device).try_load_file("obs_rms.bpk")?;
statistics.validate()?;
let gym = NormalizeObservationGym::new(gym)
    .with_statistics(statistics)
    .with_update_statistics(false)
    .with_clip(10.0)?;
```

`FrameStackGym<G, BF, S>` uses native Burn tensors. `BF` is the stacked batch
rank. Two `PrevRank` mappings determine the inner observation's single rank. The defaults
stack vectors `[features]` into `[stack_size, features]`. Scalar observations use
`FrameStackGym::<_, 3>::new(...).expect("valid frame stack")` and produce `[stack_size, 1]`.
The supplied space `S` must use the inner observation kind. For `BoxSpace`,
bounds include a size-one batch axis. Invalid rank relationships fail during compilation.

Observation normalization reports host-read failures through
`NormalizeObservationGymError::TensorRead`.

## MultiGym Wrappers

These wrappers are available from `modurl::wrappers` and wrap a batched
`MultiGym`.

| Wrapper | What it does |
| --- | --- |
| `InputMapMultiGymWrapper` | Maps batched actions before forwarding them to the inner `MultiGym`. |
| `OutputMapMultiGymWrapper` | Maps reset observations and complete step results from the inner `MultiGym`. |
| `DeviceMultiGymWrapper` | Transfers actions to the environment device and observations and rewards to the agent device. |
| `RndMultiGymWrapper` | Augments rewards with Random Network Distillation intrinsic novelty bonuses. |

`InputMapMultiGymWrapper` and `OutputMapMultiGymWrapper` callbacks return
`Result` with a caller-defined error type. Callback errors use
`TensorMapMultiGymError::Mapping`; environment errors use
`TensorMapMultiGymError::Gym`. Callbacks must preserve the documented tensor
layouts and kinds. Output callbacks use the observation space's `Batch` type
for batched observations and `Item` type for terminal observations. These types
follow the underlying space.

### Random Network Distillation

`RndMultiGymWrapper<G, B = Tensor<2>>` wraps any `MultiGym` whose
observations implement `ObservationBatch` and adds intrinsic novelty rewards
computed as the per-environment MSE between a frozen random target network
(`.valid().no_grad()`) and a trained predictor network:
`extrinsic_coef * extrinsic + intrinsic_coef * intrinsic`. Like ModuRL's
agents, `RndMultiGymWrapper` does not own its networks or optimizer—callers
own `target_network`, `predictor_network`, and `optimizer` and borrow them via
`RndModels` and `wrapper.bind(models)` (which returns a short-lived
`BoundRndMultiGym` implementing `MultiGym`). Place it outside
`DeviceMultiGymWrapper` on the agent's autodiff device, and keep
`RecordEpisodeStatisticsGym` and `RecordRawRewardGym` inside it so logged
metrics track unmodified extrinsic returns. Observations should be normalized
before reaching the RND networks (via `NormalizeObservationGym` on the inner
environments or inside the target and predictor models), since the wrapper does
not normalize observations internally.

On each `step`, the wrapper runs any pending predictor update before stepping
the inner gym, then passes `transition_next_observations()` directly to both
networks. The target and predictor networks must return matching
`[num_envs, feature_dim]` `Float` outputs. Raw intrinsic rewards are scaled by
the running standard deviation of discounted intrinsic returns (non-episodic by
default) and added to extrinsic rewards.

Detached observations and cached target features are buffered for the next
predictor update every `update_interval` steps while training. Call
`flush_predictor_updates(&mut rnd_models)` (or `bound.flush_predictor_updates()`)
to run a pending partial-buffer update, or `set_training(false)` during
evaluation to freeze predictor weights and running statistics. Invalid builder
or setter parameters return `RndMultiGymConfigurationError`; runtime,
shape-mismatch, and network failures return `RndMultiGymError`.

```rust,ignore
let mut rnd = RndMultiGymWrapper::builder()
    .gym(envs)
    .learning_rate(1e-4)
    .extrinsic_coef(2.0)
    .intrinsic_coef(1.0)
    .update_interval(128)
    .update_proportion(0.25)
    .build()?;

let rnd_models = RndModels::builder()
    .target_network(&target_network)
    .predictor_network(&mut predictor_network)
    .optimizer(&mut rnd_optimizer)
    .build();
let mut rnd_env = rnd.bind(rnd_models);
agent.learn(models, &mut rnd_env, chunk)?;
```

## Atari Wrappers

These wrappers are available from `modurl_ale::wrappers` and implement the
standard Atari preprocessing steps.

| Wrapper | What it does |
| --- | --- |
| `NoopResetGym` | Takes a random number of action `0` no-ops after reset; the default range is 1 through 30. |
| `EpisodicLifeGym` | Reports a lost life as `terminated` while continuing the same game on reset. |
| `FireResetGym` | Takes actions `1` and `2` after reset to start games that require FIRE. |
| `WarpGym` | Converts Atari observations to grayscale and resizes them to 84 by 84 pixels. |

`EpisodicLifeGym` requires metadata that implements `AtariLives`. `AtariInfo`
and `EpisodeStatisticsInfo<I>` provide that implementation when their inner
metadata exposes Atari lives.

Batching adapters such as `VectorizedGymWrapper` and `StackedMultiGym` are
covered in [Use Vectorized Environments](./vectorized-environments.md).
