//! Twin Delayed Deep Deterministic Policy Gradient with a critic ensemble.

use super::{
    CriticCountRequirement, DeterministicActorCriticAgent,
    DeterministicActorCriticCollectionLogEntry, DeterministicActorCriticConfigurationError,
    DeterministicActorCriticError, DeterministicActorCriticLogEntry,
    DeterministicActorCriticLogger, DeterministicActorCriticModelFor,
    DeterministicActorCriticModelGroup, DeterministicActorCriticModelTypes,
    DeterministicActorCriticModels, DeterministicActorCriticStrategy,
};
use crate::{
    agents::{
        Agent,
        action_value_critic::{
            ActionValueCriticAggregationMode, ActionValueCriticError, ActionValueCriticNetwork,
            aggregate_critic_values,
        },
        online_target::OnlineTarget,
    },
    gym::{MultiGym, MultiGymStepInfo},
    models::Forward,
    parameter_schedule::{ParameterSchedule, ScheduleProgress},
    spaces::{ActionMap, ObservationSpace},
    tensor_rank::NextRank,
};
use bon::bon;
use burn::{
    module::Module,
    optim::ModuleOptimizer,
    tensor::{DType, Device, Float, Tensor},
};
use std::{fmt::Debug, sync::Arc};

/// Receives TD3 replay-update and collection metrics.
pub trait TD3Logger<I = (), const A: usize = 2> {
    /// Records metrics from one replay optimization with rank-A action batches.
    fn log(&mut self, entry: &DeterministicActorCriticLogEntry<A>);

    /// Records metrics from one vectorized environment step.
    fn log_collection(&mut self, _entry: &DeterministicActorCriticCollectionLogEntry<I>) {}
}

struct TD3LoggingInfo<'a, I, const A: usize> {
    logger: &'a mut dyn TD3Logger<I, A>,
}

impl<I, const A: usize> DeterministicActorCriticLogger<I, A> for Option<TD3LoggingInfo<'_, I, A>> {
    fn log_update(&mut self, entry: &DeterministicActorCriticLogEntry<A>) {
        if let Some(info) = self {
            info.logger.log(entry);
        }
    }

    fn log_collection(&mut self, entry: &DeterministicActorCriticCollectionLogEntry<I>) {
        if let Some(info) = self {
            info.logger.log_collection(entry);
        }
    }
}

pub(crate) struct TD3Strategy {
    target_policy_noise: f64,
    target_noise_clip: f64,
    actor_update_interval: usize,
    target_aggregation_mode: ActionValueCriticAggregationMode,
    actor_aggregation_mode: Option<ActionValueCriticAggregationMode>,
}

impl DeterministicActorCriticStrategy for TD3Strategy {
    fn critic_count_requirement(&self) -> CriticCountRequirement {
        CriticCountRequirement::NonEmpty
    }

    fn actor_update_interval(&self) -> usize {
        self.actor_update_interval
    }

    fn target_policy_noise(&self) -> f64 {
        self.target_policy_noise
    }

    fn target_noise_clip(&self) -> f64 {
        self.target_noise_clip
    }

    /// Combines critic targets [batch_size, 1] with the configured elementwise aggregation; preserves dtype and device.
    fn aggregate_target_values(
        &self,
        values: Vec<Tensor<2>>,
    ) -> Result<Tensor<2>, ActionValueCriticError> {
        aggregate_critic_values::<2, 3>(&values, self.target_aggregation_mode)
    }

    /// Combines actor-objective Q tensors shaped `[batch_size, 1]` using the
    /// configured mode, or selects the first tensor for canonical TD3.
    fn aggregate_actor_values(
        &self,
        values: Vec<Tensor<2>>,
    ) -> Result<Tensor<2>, ActionValueCriticError> {
        match self.actor_aggregation_mode {
            Some(mode) => aggregate_critic_values::<2, 3>(&values, mode),
            None => values
                .into_iter()
                .next()
                .ok_or(ActionValueCriticError::NoCriticValues),
        }
    }
}

/// Borrowed actor, critics, and optimizers passed into TD3 `learn` / `learn_from_timesteps`.
#[derive(bon::Builder)]
pub struct TD3Models<'m, M: Module, N: Module> {
    pub(crate) actor: &'m mut OnlineTarget<M>,
    pub(crate) actor_optimizer: &'m mut ModuleOptimizer,
    pub(crate) critics: &'m mut [OnlineTarget<N>],
    pub(crate) critic_optimizers: &'m mut [ModuleOptimizer],
}

/// Trains one deterministic actor and a nonempty critic ensemble with bounded continuous actions.
/// Targets use the minimum Q value by default; the actor uses the first critic.
/// Target-policy noise defaults to 0.2 with a 0.5 componentwise clip. Actor and target updates occur every second replay update.
/// Native observations keep their structure and dtypes. Actions and training statistics use the configured floating-point dtype.
/// Rank A includes action batch and event axes.
pub struct TD3Agent<
    'a,
    G: DeterministicActorCriticModelTypes,
    OS,
    AS,
    GE,
    I = (),
    const A: usize = 2,
> {
    inner: DeterministicActorCriticAgent<G, OS, AS, TD3Strategy, GE, A>,
    logging_info: Option<TD3LoggingInfo<'a, I, A>>,
}

#[bon]
impl<'a, G: DeterministicActorCriticModelTypes, OS, AS, GE, I, const A: usize>
    TD3Agent<'a, G, OS, AS, GE, I, A>
{
    /// Returns the training horizon and number of collected timesteps.
    pub fn schedule_progress(&self) -> ScheduleProgress {
        self.inner.schedule_progress()
    }

    /// Restores schedule progress, including the timestep used for warmup.
    pub fn set_schedule_progress(&mut self, progress: ScheduleProgress) {
        self.inner.set_schedule_progress(progress);
    }

    /// Builds a TD3 agent; actor, critics, and optimizers are borrowed per `act` / `learn` call.
    /// Float actions use [batch_size, ...action_shape].
    /// Models must share one optimization device. Models perform any observation dtype conversion explicitly.
    /// Environment rewards must match the critic output dtype and are never cast by replay.
    /// Returns typed errors for invalid configuration or space shapes.
    #[builder]
    pub fn new<M, N, AE: Debug, CE: Debug, SE: Debug, const C: usize>(
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        actor_learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        #[builder(with = |schedules: impl IntoIterator<Item = impl ParameterSchedule + Send + Sync + 'static>| schedules.into_iter().map(|schedule| Arc::new(schedule) as Arc<dyn ParameterSchedule + Send + Sync>).collect())]
        critic_learning_rates: Vec<Arc<dyn ParameterSchedule + Send + Sync>>,
        action_space: AS,
        observation_space: OS,
        replay_device: Option<Device>,
        logger: Option<&'a mut dyn TD3Logger<I, A>>,
        #[builder(default = 0.99)] gamma: f64,
        #[builder(default = 0.005)] tau: f64,
        #[builder(default = 0.1)] exploration_noise: f64,
        /// Standard deviation of Gaussian noise applied only to target policy outputs.
        #[builder(default = 0.2)]
        target_policy_noise: f64,
        /// Componentwise absolute limit for target-policy noise.
        #[builder(default = 0.5)]
        target_noise_clip: f64,
        /// Replay-update interval between actor and target updates.
        #[builder(default = 2)]
        actor_update_interval: usize,
        /// Elementwise combination of target Q values [batch_size, 1].
        #[builder(default = ActionValueCriticAggregationMode::Min)]
        target_aggregation_mode: ActionValueCriticAggregationMode,
        /// Optional combination of actor-objective Q values [batch_size, 1]; omission selects the first critic.
        actor_aggregation_mode: Option<ActionValueCriticAggregationMode>,
        #[builder(default = 1_000_000)] replay_capacity: usize,
        #[builder(default = 256)] batch_size: usize,
        #[builder(default = 1)] update_frequency: usize,
        #[builder(default = 1_000)] training_start: usize,
        training_horizon: Option<usize>,
        #[builder(default = DType::F32)] dtype: DType,
    ) -> Result<Self, DeterministicActorCriticConfigurationError>
    where
        OS: ObservationSpace,
        AS: ActionMap<A, A, Kind = Float, Error = SE>,
        Tensor<A>: NextRank<Next = Tensor<C>>,
        M: Module
            + Forward<OS::Batch, Output = Tensor<A>, Error = AE>
            + DeterministicActorCriticModelFor<N, OS::Batch, Tensor<A>, Tensor<C>, ModelGroup = G>,
        N: ActionValueCriticNetwork<OS::Batch, A, C, ActionKind = Float, Error = CE>,
        G: DeterministicActorCriticModelTypes<Actor = M, Critic = N>,
        GE: Debug,
    {
        let strategy = TD3Strategy {
            target_policy_noise,
            target_noise_clip,
            actor_update_interval,
            target_aggregation_mode,
            actor_aggregation_mode,
        };

        let inner = DeterministicActorCriticAgent::builder()
            .actor_learning_rate(actor_learning_rate)
            .critic_learning_rates(critic_learning_rates)
            .strategy(strategy)
            .action_space(action_space)
            .observation_space(observation_space)
            .maybe_replay_device(replay_device)
            .gamma(gamma)
            .tau(tau)
            .exploration_noise(exploration_noise)
            .replay_capacity(replay_capacity)
            .batch_size(batch_size)
            .update_frequency(update_frequency)
            .training_start(training_start)
            .maybe_training_horizon(training_horizon)
            .dtype(dtype)
            .build()?;
        Ok(Self {
            inner,
            logging_info: logger.map(|logger| TD3LoggingInfo { logger }),
        })
    }
}

impl<M, N, OS, AS, GE, I, AE: Debug, CE: Debug, SE: Debug, const A: usize, const C: usize>
    TD3Agent<
        '_,
        DeterministicActorCriticModelGroup<M, N, OS::Batch, Tensor<A>, Tensor<C>>,
        OS,
        AS,
        GE,
        I,
        A,
    >
where
    OS: ObservationSpace,
    AS: ActionMap<A, A, Kind = Float, Error = SE>,
    Tensor<A>: NextRank<Next = Tensor<C>>,
    M: Module + Forward<OS::Batch, Output = Tensor<A>, Error = AE>,
    N: ActionValueCriticNetwork<OS::Batch, A, C, ActionKind = Float, Error = CE>,
    GE: Debug,
{
    /// Returns the bounded action-space contract.
    pub fn get_action_space(&self) -> &AS {
        self.inner.get_action_space()
    }

    /// Returns the native observation-space contract.
    pub fn get_observation_space(&self) -> &OS {
        self.inner.get_observation_space()
    }

    /// Maps native observations to Float actions [batch_size, ...action_shape].
    /// Preserves the batch axis and actor gradients. Transfers inputs to the optimization device and applies the action transform without noise.
    pub fn act_deterministic(
        &mut self,
        actor: &M,
        observations: &OS::Batch,
    ) -> Result<Tensor<A>, DeterministicActorCriticError<AE, GE, SE, CE>> {
        self.inner.act_deterministic(actor, observations)
    }
}

impl<M, N, OS, AS, GE, I, AE: Debug, CE: Debug, SE: Debug, const A: usize, const C: usize>
    Agent<I, A>
    for TD3Agent<
        '_,
        DeterministicActorCriticModelGroup<M, N, OS::Batch, Tensor<A>, Tensor<C>>,
        OS,
        AS,
        GE,
        I,
        A,
    >
where
    OS: ObservationSpace,
    AS: ActionMap<A, A, Kind = Float, Error = SE>,
    Tensor<A>: NextRank<Next = Tensor<C>>,
    M: Module + Forward<OS::Batch, Output = Tensor<A>, Error = AE>,
    N: ActionValueCriticNetwork<OS::Batch, A, C, ActionKind = Float, Error = CE>,
    GE: Debug,
{
    type Error = DeterministicActorCriticError<AE, GE, SE, CE>;
    type Env<'e> = dyn MultiGym<I, A, Error = GE, ActionSpace = AS, ObservationSpace = OS> + 'e;
    type ActionSpace = AS;
    type ObservationSpace = OS;
    type ActContext<'c> = ();
    type TrainingActions = Tensor<A>;
    type ActModels<'m>
        = &'m M
    where
        Self: 'm;
    type TrainModels<'m>
        = TD3Models<'m, M, N>
    where
        Self: 'm;

    /// Maps native observations to Float exploration actions [batch_size, ...action_shape].
    /// Preserves input structure and dtypes; returned actions use the configured dtype and optimization device.
    fn act_for_training<'m>(
        &mut self,
        models: &'m M,
        observations: &OS::Batch,
        _context: &mut Self::ActContext<'_>,
    ) -> Result<Tensor<A>, Self::Error>
    where
        Self: 'm,
    {
        self.inner.training_actions(models, observations)
    }

    /// Maps observations to exploration-noised policy actions [batch_size, ...action_shape]; never uses warmup random actions.
    fn act<'m>(
        &mut self,
        models: &'m M,
        observations: &OS::Batch,
        _context: &mut Self::ActContext<'_>,
    ) -> Result<Tensor<A>, Self::Error>
    where
        Self: 'm,
    {
        Ok(self.inner.act(models, observations)?.without_autodiff())
    }

    /// Trains from native observation batches, Float action batches, and rewards [num_envs, 1].
    /// Replay and progress persist across calls; truncations bootstrap from terminal observations.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "td3.learn",
            target = "modurl::performance",
            skip_all,
            fields(num_timesteps)
        )
    )]
    fn learn<'m>(
        &mut self,
        models: TD3Models<'m, M, N>,
        env: &mut Self::Env<'_>,
        num_timesteps: usize,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        let models = DeterministicActorCriticModels {
            actor: models.actor,
            actor_optimizer: models.actor_optimizer,
            critics: models.critics,
            critic_optimizers: models.critic_optimizers,
        };
        self.inner
            .learn(models, env, num_timesteps, &mut self.logging_info)
    }

    /// Stores one caller-collected batch of transitions with action shape `[num_envs, ...action_shape]`.
    fn learn_from_timesteps<'m>(
        &mut self,
        models: TD3Models<'m, M, N>,
        observations: &OS::Batch,
        actions: Tensor<A>,
        step: MultiGymStepInfo<I, OS::Batch>,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        let models = DeterministicActorCriticModels {
            actor: models.actor,
            actor_optimizer: models.actor_optimizer,
            critics: models.critics,
            critic_optimizers: models.critic_optimizers,
        };
        self.inner
            .learn_from_timesteps(models, observations, actions, step, &mut self.logging_info)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        agents::action_value_critic::ScalarStateActionCritic,
        agents::test_support::FixedContinuousEnv, gym::VectorizedGymWrapper, models::MLP,
        spaces::BoxSpace,
    };
    use burn::{nn::Tanh, optim::SgdConfig, tensor::Device};

    struct DTypeEnv {
        inner: FixedContinuousEnv,
        dtype: DType,
    }

    impl crate::gym::Gym for DTypeEnv {
        type Error = std::convert::Infallible;
        type ActionSpace = BoxSpace<2>;
        type ObservationSpace = BoxSpace<2>;

        /// Accepts Float actions [1] and returns observations [4] in the fixture dtype; rewards remain F32.
        fn step(&mut self, action: Tensor<1>) -> Result<crate::gym::StepInfo, Self::Error> {
            let mut step = self.inner.step(action)?;
            step.observation = step.observation.cast(self.dtype) + 1.0;
            Ok(step)
        }

        /// Returns native Float observations [4] in the fixture dtype.
        fn reset(&mut self) -> Result<crate::gym::ResetInfo, Self::Error> {
            let mut reset = self.inner.reset()?;
            reset.observation = reset.observation.cast(self.dtype) + 1.0;
            Ok(reset)
        }

        fn action_space(&self) -> Self::ActionSpace {
            self.inner.action_space()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            self.inner.observation_space()
        }
    }

    #[derive(Default)]
    struct Logger {
        updates: usize,
        collections: usize,
        actor_updates: Vec<bool>,
    }

    impl TD3Logger for Logger {
        fn log(&mut self, entry: &DeterministicActorCriticLogEntry) {
            self.updates += 1;
            self.actor_updates.push(entry.actor_updated);
            assert_eq!(entry.critic_losses.len(), 3);
            assert_eq!(entry.critic_q_values[0].dims(), [1, 1]);
            assert_eq!(entry.bellman_targets.dims(), [1, 1]);
            assert_eq!(entry.policy_actions.is_some(), entry.actor_updated);
            assert_eq!(entry.actor_loss.is_some(), entry.actor_updated);
            assert_eq!(entry.policy_q_values.is_some(), entry.actor_updated);
            assert_eq!(
                entry.actor_learning_rate,
                entry.actor_updated.then_some(0.01)
            );
        }

        fn log_collection(&mut self, entry: &DeterministicActorCriticCollectionLogEntry) {
            self.collections += 1;
            assert_eq!(entry.collection_rewards.dims(), [2, 1]);
        }
    }

    #[test]
    fn builder_rejects_empty_ensembles_and_invalid_target_settings() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        type Critic = ScalarStateActionCritic<MLP>;
        let build = |critic_lrs: Vec<f64>, interval, noise, clip| {
            TD3Agent::<
                DeterministicActorCriticModelGroup<MLP, Critic, Tensor<2>, Tensor<2>, Tensor<3>>,
                _,
                _,
                std::convert::Infallible,
            >::builder()
            .actor_learning_rate(0.01)
            .critic_learning_rates(critic_lrs)
            .actor_update_interval(interval)
            .target_policy_noise(noise)
            .target_noise_clip(clip)
            .action_space(BoxSpace::new_with_universal_bounds(
                [1, 1],
                -1.0,
                1.0,
                &device,
            ))
            .observation_space(BoxSpace::new_unbounded([1, 4], &device))
            .training_horizon(4)
            .build()
        };
        assert!(matches!(
            build(vec![], 2, 0.2, 0.5),
            Err(DeterministicActorCriticConfigurationError::NoCritics)
        ));
        assert!(matches!(
            build(vec![0.01], 0, 0.2, 0.5),
            Err(DeterministicActorCriticConfigurationError::ZeroActorUpdateInterval)
        ));
        assert!(matches!(
            build(vec![0.01], 2, f64::NAN, 0.5),
            Err(DeterministicActorCriticConfigurationError::InvalidTargetPolicyNoise)
        ));
        assert!(matches!(
            build(vec![0.01], 2, 0.2, -0.5),
            Err(DeterministicActorCriticConfigurationError::InvalidTargetNoiseClip)
        ));
    }

    #[test]
    fn aggregation_preserves_modes_and_canonical_actor_selection() {
        let device = Device::flex();
        for dtype in [DType::F32, DType::F64] {
            let values = || {
                vec![1.0, 3.0, 2.0]
                    .into_iter()
                    .map(|value| Tensor::full([2, 1], value, (&device, dtype)))
                    .collect()
            };
            for (mode, expected) in [
                (ActionValueCriticAggregationMode::Min, 1.0),
                (ActionValueCriticAggregationMode::Mean, 2.0),
                (ActionValueCriticAggregationMode::Median, 2.0),
                (ActionValueCriticAggregationMode::Max, 3.0),
            ] {
                let strategy = TD3Strategy {
                    target_policy_noise: 0.2,
                    target_noise_clip: 0.5,
                    actor_update_interval: 2,
                    target_aggregation_mode: mode,
                    actor_aggregation_mode: Some(mode),
                };
                for result in [
                    strategy.aggregate_target_values(values()).unwrap(),
                    strategy.aggregate_actor_values(values()).unwrap(),
                ] {
                    assert_eq!(result.dims(), [2, 1]);
                    assert_eq!(result.dtype(), dtype);
                    assert_eq!(
                        result
                            .into_data()
                            .convert::<f64>()
                            .try_to_vec::<f64>()
                            .unwrap(),
                        [expected, expected]
                    );
                }
                assert!(matches!(
                    strategy.aggregate_target_values(vec![]),
                    Err(ActionValueCriticError::NoCriticValues)
                ));
            }
            let strategy = TD3Strategy {
                target_policy_noise: 0.2,
                target_noise_clip: 0.5,
                actor_update_interval: 2,
                target_aggregation_mode: ActionValueCriticAggregationMode::Min,
                actor_aggregation_mode: None,
            };
            assert_eq!(
                strategy
                    .aggregate_actor_values(values())
                    .unwrap()
                    .into_data()
                    .convert::<f64>()
                    .try_to_vec::<f64>()
                    .unwrap(),
                [1.0, 1.0]
            );
            assert!(matches!(
                strategy.aggregate_actor_values(vec![]),
                Err(ActionValueCriticError::NoCriticValues)
            ));
        }
    }

    #[test]
    fn td3_act_for_training_uses_random_warmup_actions() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let actor = MLP::builder()
            .input_size(4)
            .output_size(1)
            .hidden_layer_sizes(vec![4])
            .output_activation(Tanh)
            .options((&device, DType::F32))
            .build()
            .unwrap();
        type Critic = ScalarStateActionCritic<MLP>;
        let mut agent = TD3Agent::<
            DeterministicActorCriticModelGroup<MLP, Critic, Tensor<2>, Tensor<2>, Tensor<3>>,
            _,
            _,
            std::convert::Infallible,
        >::builder()
        .actor_learning_rate(0.01)
        .critic_learning_rates(vec![0.01])
        .action_space(BoxSpace::new_with_universal_bounds(
            [1, 1],
            -1.0,
            1.0,
            &device,
        ))
        .observation_space(BoxSpace::new_unbounded([1, 4], &device))
        .dtype(DType::F32)
        .exploration_noise(0.0)
        .training_start(100)
        .training_horizon(4)
        .build()
        .unwrap();
        let observations = Tensor::zeros([2, 4], &device);

        device.seed(153);
        let actions = agent
            .act_for_training(&actor, &observations, &mut ())
            .unwrap();
        device.seed(153);
        let expected = agent.inner.random_actions(observations.dims()[0]).unwrap();

        assert_eq!(actions.to_data(), expected.to_data());
    }

    #[test]
    fn public_builder_trains_ensembles_and_delays_actor_and_targets() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        for dtype in [DType::F32, DType::F64] {
            let device = Device::flex().autodiff();
            let mut actor = OnlineTarget::new(
                MLP::builder()
                    .input_size(4)
                    .output_size(1)
                    .hidden_layer_sizes(vec![4])
                    .hidden_initializer(burn::nn::Initializer::Constant { value: 0.1 })
                    .output_initializer(burn::nn::Initializer::Constant { value: 0.1 })
                    .output_activation(Tanh)
                    .options((&device, dtype))
                    .build()
                    .unwrap(),
            );
            let make_critic = || {
                OnlineTarget::new(ScalarStateActionCritic::new(
                    MLP::builder()
                        .input_size(5)
                        .output_size(1)
                        .hidden_layer_sizes(vec![4])
                        .hidden_initializer(burn::nn::Initializer::Constant { value: 0.1 })
                        .output_initializer(burn::nn::Initializer::Constant { value: 0.1 })
                        .options((&device, dtype))
                        .build()
                        .unwrap(),
                ))
            };
            let mut critics = vec![make_critic(), make_critic(), make_critic()];
            let mut actor_opt = SgdConfig::new().init();
            let mut critic_opts = vec![
                SgdConfig::new().init(),
                SgdConfig::new().init(),
                SgdConfig::new().init(),
            ];
            let env = VectorizedGymWrapper::new(vec![
                DTypeEnv {
                    inner: FixedContinuousEnv::new(device.clone()),
                    dtype,
                },
                DTypeEnv {
                    inner: FixedContinuousEnv::new(device.clone()),
                    dtype,
                },
            ])
            .unwrap();
            let mut env = crate::wrappers::OutputMapMultiGymWrapper::new(
                env,
                Ok::<_, std::convert::Infallible>,
                |mut step| {
                    step.rewards = step.rewards.cast(dtype);
                    Ok(step)
                },
            );
            let mut logger = Logger::default();
            let mut agent = TD3Agent::builder()
                .actor_learning_rate(0.01)
                .critic_learning_rates(vec![0.01, 0.01, 0.01])
                .action_space(BoxSpace::new_with_universal_bounds(
                    [1, 1],
                    -1.0,
                    1.0,
                    &device,
                ))
                .observation_space(env.observation_space())
                .dtype(dtype)
                .exploration_noise(0.0)
                .replay_capacity(4)
                .batch_size(1)
                .training_start(0)
                .training_horizon(4)
                .actor_update_interval(3)
                .target_aggregation_mode(ActionValueCriticAggregationMode::Mean)
                .actor_aggregation_mode(ActionValueCriticAggregationMode::Median)
                .logger(&mut logger)
                .build()
                .unwrap();
            let observations = Tensor::ones([2, 4], (&device, dtype));
            let actions = agent
                .act_deterministic(actor.online(), &observations)
                .unwrap();
            assert_eq!(actions.dims(), [2, 1]);
            assert_eq!(actions.dtype(), dtype);
            assert!(!actions.is_require_grad());
            assert!(matches!(
                agent.act_deterministic(actor.online(), &Tensor::zeros([2, 3], (&device, dtype))),
                Err(DeterministicActorCriticError::Shape { .. })
            ));
            if dtype == DType::F64 {
                assert!(matches!(
                    agent.act_deterministic(
                        actor.online(),
                        &Tensor::zeros([2, 4], (&device, DType::F32))
                    ),
                    Err(DeterministicActorCriticError::ActorError(
                        crate::models::ModelError::InputDType { .. }
                    ))
                ));
            }
            let target_before = actor
                .target()
                .forward(observations.clone())
                .unwrap()
                .into_data();
            agent
                .learn(
                    TD3Models::builder()
                        .actor(&mut actor)
                        .actor_optimizer(&mut actor_opt)
                        .critics(&mut critics)
                        .critic_optimizers(&mut critic_opts)
                        .build(),
                    &mut env,
                    2,
                )
                .unwrap();
            assert_eq!(
                actor
                    .target()
                    .forward(observations.clone())
                    .unwrap()
                    .into_data(),
                target_before
            );
            agent
                .learn(
                    TD3Models::builder()
                        .actor(&mut actor)
                        .actor_optimizer(&mut actor_opt)
                        .critics(&mut critics)
                        .critic_optimizers(&mut critic_opts)
                        .build(),
                    &mut env,
                    2,
                )
                .unwrap();
            assert_ne!(
                actor
                    .target()
                    .forward(observations.clone())
                    .unwrap()
                    .into_data(),
                target_before
            );
            assert_eq!(agent.inner.optimization_steps, 4);

            let observations = env.reset().unwrap();
            let actions = agent
                .act_for_training(actor.online(), &observations, &mut ())
                .unwrap();
            let step = env.step(actions.clone()).unwrap();
            agent
                .learn_from_timesteps(
                    TD3Models::builder()
                        .actor(&mut actor)
                        .actor_optimizer(&mut actor_opt)
                        .critics(&mut critics)
                        .critic_optimizers(&mut critic_opts)
                        .build(),
                    &observations,
                    actions,
                    step,
                )
                .unwrap();
            assert_eq!(logger.updates, 6);
            assert_eq!(logger.collections, 3);
            assert_eq!(&logger.actor_updates[..4], [false, false, true, false]);
        }
    }
}
