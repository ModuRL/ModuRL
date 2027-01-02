# Use Vectorized Environments

`MultiGym` steps several environments with one batch of actions. PPO uses
this interface so one rollout step can collect several transitions.

`VectorizedGymWrapper` turns a `Vec<G>` of ordinary `Gym` values into a
vectorized environment:

```rust,ignore
let envs = (0..4)
    .map(|index| CartPoleV1::builder().seed(42 + index).build().unwrap())
    .collect::<Vec<_>>();
let mut env = DeviceMultiGymWrapper::new(
    VectorizedGymWrapper::new(envs)?, Device::flex(), device.clone(),
);
```

With the `multithreading` feature enabled,
`MultithreadedVectorizedGymWrapper` runs each inner `Gym` on a persistent
worker thread. Pass constructors so every inner environment is created on the
thread that owns it, together with representative observation and action
spaces:

```rust,ignore
let constructors = (0..4)
    .map(|index| move || CartPoleV1::builder().seed(42 + index).build().unwrap())
    .collect();
let env = MultithreadedVectorizedGymWrapper::new(
    constructors,
    observation_space,
    action_space,
)?;
let mut env = DeviceMultiGymWrapper::new(env, Device::flex(), device.clone());
```

Each inner environment remains one unit of work. The wrapper preserves the
batching and auto-reset behavior of `VectorizedGymWrapper`. If an inner
environment returns an error, reset the complete batch before stepping it
again.

With the same `multithreading` feature, use `WorkStealingVectorizedGymWrapper`
when you already have a `Vec<G>` of `Send` `Gym` values and want a shared pool
instead of one worker thread per environment. The wrapper uses a persistent
Rayon work-stealing thread pool for resets and steps. An environment can run on
different workers across calls, so use `MultithreadedVectorizedGymWrapper` for
environments that must be created and used on the same thread.

- `WorkStealingVectorizedGymWrapper::new(envs)` uses the available parallelism,
  capped at the number of environments, and falls back to one worker if the
  available parallelism cannot be determined.
- `WorkStealingVectorizedGymWrapper::with_num_threads(envs, num_threads)` lets
  you set the pool size explicitly, for example to use fewer workers than
  environments.

Both constructors reject an empty list with `VectorizedGymError::Empty`.
`with_num_threads` rejects zero workers with `VectorizedGymError::InvalidThreadCount`,
and either constructor can return `VectorizedGymError::ThreadPoolBuild` if Rayon
cannot build the pool. The wrapper preserves environment order and auto-resets
ended environments. If an inner environment returns an error, reset the whole
batch before stepping again.

## Reset Once, Then Step

Before a manual loop, call `reset` once to receive one initial observation per
inner environment. Pass that batch to `Agent::act`, then pass the returned batch
of actions to `MultiGym::step`.

Scalar observations and actions have shape `[1]` in a single `Gym` and
`[num_envs, 1]` in a `MultiGym`. Batching always adds one leading axis.
Rewards retain shape `[num_envs, 1]`; terminal observations retain their unbatched shape.

```rust,ignore
let mut observations = env.reset()?;

loop {
    let actions = agent.act(act_models, &observations, &mut ())?;
    let step = env.step(actions)?;
    observations = step.observations;
}
```

`observations` has one next observation for every inner environment, so it is ready
for the next call to `act`.

## Understand Auto-Reset

When an inner environment returns `terminated` or `truncated`, ModuRL resets that one
environment immediately. The `observations` field then contains the first observation
of its next episode. This lets the next batched step continue without a special
reset branch.

The terminal observation is still available. `terminal_observations` contains an
entry for each inner environment: `Some(observation)` when that environment ended and
`None` when it continued.

If code needs the observation before reset for each transition, call
`transition_next_observations`:

```rust,ignore
let step = env.step(actions)?;
let transition_observations = step.transition_next_observations()?;
let observations_for_the_loop = step.observations;
```

`transition_next_observations` uses a terminal observation where one exists and the normal
next observation otherwise. The second value, `step.observations`, remains the right input
for the following action-selection step.

`PPOAgent::learn` handles this distinction while it collects experience. You
only need it when you write a loop that consumes transitions yourself.

## Use One Shared World for Several Players

A custom `MultiGym` can use batch rows for coupled players instead of
independent simulations. The environment must consume every player's action
before it advances the shared world and must keep termination and reset
behavior consistent across those rows.

For example, a custom two-player game can expose players as the leading tensor
dimension:

```rust,ignore
let mut env = CoupledGame::new()?;
let observations = env.reset()?; // [players, ...observation_shape]
let actions = agent.act(act_models, &observations, &mut ())?; // [players, ...action_shape]
let step = env.step(actions)?; // advances the shared game once
```

For a shared-policy agent, acting on the whole observation batch applies the
same policy to every player and provides self-play without creating duplicate
physics simulations. A coupled implementation should end and reset every
player row together whenever the shared episode ends.

## Stack Several Batched Environments

`StackedMultiGym` combines several homogeneous `MultiGym` values into one flat
batch. For example, four two-player games become eight batch rows:

```rust,ignore
let games = (0..4)
    .map(|seed| {
        let mut game = CoupledGame::new()?;
        game.seed(seed);
        Ok(game)
    })
    .collect::<Result<Vec<_>, GameError>>()?;
let mut env = StackedMultiGym::new(games)?;

let observations = env.reset()?; // [8, ...observation_shape]
let actions = agent.act(act_models, &observations, &mut ())?; // [8, ...action_shape]
let step = env.step(actions)?; // steps each shared game once
```

Rows are ordered first by inner gym and then by that gym's own row order.
`group_offsets()` maps the flattened rows back to their inner gyms. All inner
gyms must expose the same observation and action shape trees, and each inner
gym keeps responsibility for its own auto-reset behavior. At construction,
`StackedMultiGymError::IncompatibleObservationShape` and
`StackedMultiGymError::IncompatibleActionShape` report mismatched spaces
with `Shape` values in the `expected` and `actual` fields before any inner gym
resets or steps. The stack checks action
batch size before stepping and validates each group's step and reset observation
shapes, reward shape, and metadata lengths before concatenating. Dtypes and devices
must still match the spaces and tensors used by each inner gym.

With the `multithreading` feature enabled,
`MultithreadedStackedMultiGym` runs each inner `MultiGym` on a persistent
worker thread. Pass constructors so every inner gym is created on the thread
that owns it, together with representative observation and action spaces:

```rust,ignore
let constructors = (0..4)
    .map(|seed| move || {
        let mut game = CoupledGame::new().unwrap();
        game.seed(seed);
        game
    })
    .collect();
let mut env = MultithreadedStackedMultiGym::new(
    constructors,
    observation_space,
    action_space,
)?;
```

The threaded stack uses the same shape checks and errors. The whole inner gym
remains one unit of work, so coupled player rows are never
split across threads. If an inner gym returns an error, reset the complete
stack before stepping it again.

Next, read [Build a Custom Gym Environment](./custom-gym-environment.md) to
provide your own single-environment implementation.
