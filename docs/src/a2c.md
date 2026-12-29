# A2C

`A2CAgent` implements synchronous Advantage Actor-Critic by configuring an
inner PPO agent. The wrapper disables policy and value clipping, performs one
optimization epoch, and uses the complete rollout as one minibatch. These
algorithm-defining settings cannot be changed through the A2C builder.

The remaining defaults follow Stable-Baselines3 A2C: `gamma` is `0.99`, the
advantage estimator is `GAE` with lambda `1.0`, advantages and returns are not
normalized, `vf_coef` is `0.5`, `ent_coef` is `0.0`, and gradient clipping is
`0.5`. The application supplies Burn models, optimizers, and explicit learning
rates as part of its network configuration.

Use `SharedPPOConfig` (with `SharedPPOModels` / `SharedPPOActModels`) when the
actor and critic share a model, or `SeparatePPOConfig` (with `SeparatePPOModels`)
when they have independent models and optimizers. Pass the configuration to
`.network_config(...)` when building `A2CAgent`. A2C also provides typed errors,
log entries, and the `A2CLogger` trait. Pass an A2C logger directly to the
agent's `logger` builder field.

The agent and network config builders return `A2CConfigurationError`
on invalid configuration. During training, invalid environment counts are reported as
`A2CError::ConfigurationError`.
The caller owns the Burn models and `ModuleOptimizer`s and borrows them per call.
The separate builder requires `actor_learning_rate` and `critic_learning_rate`;
the shared builder requires `learning_rate`.
Learning-rate schedules must implement `Send + Sync`.
The agent builder requires both `action_space` and `observation_space`.
A2C has no `dtype` setting. Models preserve native observations and must produce
critic values with the environment reward dtype.
`reset_current_observations()` clears observations retained between training calls.
Scalar actions and statistics use `[batch_size, 1]`.

`batch_size` is the total number of transitions in one rollout, across every
vectorized environment. Choose a value divisible by the environment count so
the agent performs exactly one full-batch update.

The MuJoCo example uses a separate Gaussian actor and critic. Run it with one
of the supported environment features:

```console
cargo run -p examples --example a2c_mujoco --features ant
cargo run -p examples --example a2c_mujoco --features half-cheetah
cargo run -p examples --example a2c_mujoco --features hopper
cargo run -p examples --example a2c_mujoco --features walker2d
```

Choose one command for the environment you want to train. Read
[PPO](./ppo.md) for the underlying on-policy training model.

Add `rendering` alongside the environment feature to open a viewer, for
example `--features ant,rendering`. A2C writes TensorBoard events below
`runs/a2c_mujoco/` and also displays terminal graphs. If several environment
features are enabled by an additive feature build, the example uses `ant`,
`half-cheetah`, `hopper`, then `walker2d` as its selection priority.
