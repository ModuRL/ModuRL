# PPO

`PPOAgent` is a ModuRL agent that implements Proximal Policy Optimization
(PPO). It collects transitions from a `MultiGym`, then updates a stochastic
policy and a value model from that experience.

The separate-network PPO configuration owns the policy and value models, such
as Burn `MLP` models. Each model has its own `ModuleOptimizer` and explicit
learning rate. `SharedPPONetwork` is also
available when a configuration needs one shared model followed by separate
policy and value heads.

`SeparatePPONetwork::builder()` requires `actor_learning_rate` and
`critic_learning_rate`. `SharedPPONetwork::builder()` requires `learning_rate`.
Both network builders return `Result`. PPO's agent builder requires `action_space`
and `observation_space` and also returns `Result`. The constructor names remain `new`.

Pass a `SeparatePPONetwork` or `SharedPPONetwork` directly to `.network_info(network)`.

PPO estimates advantages with `GAE` (lambda `0.95`) by default. Pass any
`AdvantageEstimator` to `.advantage_estimator(..)`, for example
`.advantage_estimator(GAE::new(0.9)?)`. An estimator returns an
`AdvantageEstimate` with the advantages and the critic's value targets; `GAE`
uses `values + advantages` as those targets.
The built-in `NStep::new(n)?` estimator is an alternative for n-step returns.
Use `GAE::new(0.95)?.with_value_lambda(1.0)?` to use a separate lambda for value targets.
The built-in `UPGO::new(GAE::new(0.95)?)` estimator is also available for upgoing policy updates.

The agent infers its model group from `PPONetwork::ModelGroup`.
Custom `PPONetwork<O, L>` implementations must set `ModelGroup` to
`PPOModelGroup<Self, O, Self::Latent, Tensor<L>>`.
The network must implement `Module`. Its module operations must traverse model parameters and training flags.
PPO calls `Module::valid()` and removes autodiff from inference observations without changing their kind or dtype.
It reuses one validation network for collection and fixed value estimates, then releases it before optimizer updates.
The built-in networks supply these implementations directly. Their learning-rate schedules must implement `Send + Sync`.
Schedules are shared through `Arc` when a validation network is created.
Observations can be a single native tensor or a composite `ObservationBatch` such as a 2- to 12-tuple of tensors;
each field keeps its native kind and dtype.
Models perform any required conversions. Separate models accept `O` directly;
shared trunks map `O` into the latent type expected by the actor and critic heads. The compiler rejects incompatible types.
PPO has no `dtype` setting: critic outputs must match the environment reward dtype.
Training rejects mismatches without casting rewards or critic outputs. Returns and advantages share the reward dtype.
Values, log probabilities, and advantages use `[batch_size, 1]`.
Losses use `[1]`. Raw reward logs preserve the environment's reward dtype.
`reset_current_observations()` clears observations retained between training calls.

Start with [Getting Started](./getting-started.md) for the complete CartPole
program. Then read [Understand a PPO Training Run](./understand-ppo-training.md)
before changing its configuration.

The continuous-control example supports `ant`, `half-cheetah`, `hopper`, and
`walker2d`. Normally enable one environment feature; `rendering` may be added
to that feature to open a viewer. Cargo features are additive, so builds that
enable several environment features use the priority `ant`, `half-cheetah`,
`hopper`, then `walker2d`. PPO writes TensorBoard events below
`runs/ppo_mujoco/` and also displays terminal graphs.

PPO can use any compatible `Distribution` implementation. ModuRL currently
supplies categorical and Gaussian distributions, and applications can define
their own. [Models, Policies, and
Distributions](./models-policies-and-distributions.md) explains the extension
point, the built-in tensor layouts, and how sampled representations become
environment actions.

For value-based agents in discrete action spaces, read [Value-Based
Training](./q-learning.md).

Atari training saves Burn checkpoints with the `.bpk` extension.
`ppo_atari_play` loads the shared encoder, actor, and critic from that checkpoint.
Candle safetensors checkpoints require conversion before use.
`agent.network().models()` returns a snapshot of the current owned models for saving.
For shared networks, the snapshot contains the encoder, actor head, and critic head.
For separate networks, it contains the actor and critic.
