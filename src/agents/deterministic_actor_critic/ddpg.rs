//! Deep Deterministic Policy Gradient with owned models and replay.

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
        action_value_critic::{ActionValueCriticError, ActionValueCriticNetwork},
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

/// Receives DDPG replay-update and collection metrics.
pub trait DDPGLogger<I = (), const A: usize = 2> {
    /// Records metrics from one replay optimization with rank-A action batches.
    fn log(&mut self, entry: &DeterministicActorCriticLogEntry<A>);

    /// Records metrics from one vectorized environment step.
    fn log_collection(&mut self, _entry: &DeterministicActorCriticCollectionLogEntry<I>) {}
}

struct DDPGLoggingInfo<'a, I, const A: usize> {
    logger: &'a mut dyn DDPGLogger<I, A>,
}

impl<I, const A: usize> DeterministicActorCriticLogger<I, A> for Option<DDPGLoggingInfo<'_, I, A>> {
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

pub(crate) struct DDPGStrategy;

impl DeterministicActorCriticStrategy for DDPGStrategy {
    fn critic_count_requirement(&self) -> CriticCountRequirement {
        CriticCountRequirement::Exact(1)
    }

    fn actor_update_interval(&self) -> usize {
        1
    }

    fn target_policy_noise(&self) -> f64 {
        0.0
    }

    fn target_noise_clip(&self) -> f64 {
        0.0
    }

    /// Returns the sole critic target tensor shaped `[batch, 1]`.
    fn aggregate_target_values(
        &self,
        values: Vec<Tensor<2>>,
    ) -> Result<Tensor<2>, ActionValueCriticError> {
        values
            .into_iter()
            .next()
            .ok_or(ActionValueCriticError::NoCriticValues)
    }

    /// Returns the sole actor-objective Q tensor shaped `[batch_size, 1]`.
    fn aggregate_actor_values(
        &self,
        values: Vec<Tensor<2>>,
    ) -> Result<Tensor<2>, ActionValueCriticError> {
        values
            .into_iter()
            .next()
            .ok_or(ActionValueCriticError::NoCriticValues)
    }
}

/// Borrowed actor, critic, and optimizers passed into DDPG `learn` / `learn_from_timesteps`.
#[derive(bon::Builder)]
pub struct DDPGModels<'m, M: Module, N: Module> {
    pub(crate) actor: &'m mut OnlineTarget<M>,
    pub(crate) actor_optimizer: &'m mut ModuleOptimizer,
    pub(crate) critic: &'m mut OnlineTarget<N>,
    pub(crate) critic_optimizer: &'m mut ModuleOptimizer,
}

/// Trains one deterministic actor and one critic with bounded continuous actions.
/// Native observations keep their structure and dtypes. Actions, critic outputs, and environment rewards must match the configured floating-point dtype.
/// Rank A includes action batch and event axes.
pub struct DDPGAgent<
    'a,
    G: DeterministicActorCriticModelTypes,
    OS,
    AS,
    GE,
    I = (),
    const A: usize = 2,
> {
    inner: DeterministicActorCriticAgent<G, OS, AS, DDPGStrategy, GE, A>,
    logging_info: Option<DDPGLoggingInfo<'a, I, A>>,
}

#[bon]
impl<'a, G: DeterministicActorCriticModelTypes, OS, AS, GE, I, const A: usize>
    DDPGAgent<'a, G, OS, AS, GE, I, A>
{
    /// Returns the training horizon and number of collected timesteps.
    pub fn schedule_progress(&self) -> ScheduleProgress {
        self.inner.schedule_progress()
    }

    /// Restores schedule progress, including the timestep used for warmup.
    pub fn set_schedule_progress(&mut self, progress: ScheduleProgress) {
        self.inner.set_schedule_progress(progress);
    }

    /// Builds a DDPG agent; actor, critic, and optimizers are borrowed per `act` / `learn` call.
    /// Float actions use [batch_size, ...action_shape].
    /// Models must share one optimization device. Models perform any observation dtype conversion explicitly.
    /// Returns typed errors for invalid configuration or space shapes.
    #[builder]
    pub fn new<M, N, AE: Debug, CE: Debug, SE: Debug, const C: usize>(
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        actor_learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        critic_learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        action_space: AS,
        observation_space: OS,
        replay_device: Option<Device>,
        logger: Option<&'a mut dyn DDPGLogger<I, A>>,
        #[builder(default = 0.99)] gamma: f64,
        #[builder(default = 0.005)] tau: f64,
        #[builder(default = 0.1)] exploration_noise: f64,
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
        let inner = DeterministicActorCriticAgent::builder()
            .actor_learning_rate(actor_learning_rate)
            .critic_learning_rates(vec![critic_learning_rate])
            .strategy(DDPGStrategy)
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
            logging_info: logger.map(|logger| DDPGLoggingInfo { logger }),
        })
    }
}

impl<M, N, OS, AS, GE, I, AE: Debug, CE: Debug, SE: Debug, const A: usize, const C: usize>
    DDPGAgent<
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
    for DDPGAgent<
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
        = DDPGModels<'m, M, N>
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
            name = "ddpg.learn",
            target = "modurl::performance",
            skip_all,
            fields(num_timesteps)
        )
    )]
    fn learn<'m>(
        &mut self,
        models: DDPGModels<'m, M, N>,
        env: &mut Self::Env<'_>,
        num_timesteps: usize,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        let models = DeterministicActorCriticModels {
            actor: models.actor,
            actor_optimizer: models.actor_optimizer,
            critics: std::slice::from_mut(models.critic),
            critic_optimizers: std::slice::from_mut(models.critic_optimizer),
        };
        self.inner
            .learn(models, env, num_timesteps, &mut self.logging_info)
    }

    /// Stores one caller-collected batch of transitions with action shape `[num_envs, ...action_shape]`.
    fn learn_from_timesteps<'m>(
        &mut self,
        models: DDPGModels<'m, M, N>,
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
            critics: std::slice::from_mut(models.critic),
            critic_optimizers: std::slice::from_mut(models.critic_optimizer),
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
        agents::test_support::FixedContinuousEnv,
        gym::{VectorizedGymError, VectorizedGymWrapper},
        models::MLP,
        spaces::BoxSpace,
    };
    use burn::{
        module::{Module, ModuleVisitor, Param},
        nn::Tanh,
        optim::SgdConfig,
        tensor::{Device, Tensor},
    };

    struct DTypeEnv<G> {
        inner: G,
        dtype: DType,
    }

    impl<G> crate::gym::Gym for DTypeEnv<G>
    where
        G: crate::gym::Gym<
                Error = std::convert::Infallible,
                ActionSpace = BoxSpace<2>,
                ObservationSpace = BoxSpace<2>,
            >,
    {
        type Error = std::convert::Infallible;
        type ActionSpace = BoxSpace<2>;
        type ObservationSpace = BoxSpace<2>;

        /// Accepts Float actions [1] and returns observations in the fixture dtype; rewards remain F32.
        fn step(&mut self, action: Tensor<1>) -> Result<crate::gym::StepInfo, Self::Error> {
            let mut step = self.inner.step(action)?;
            step.observation = step.observation.cast(self.dtype);
            Ok(step)
        }

        /// Returns native Float observations in the fixture dtype.
        fn reset(&mut self) -> Result<crate::gym::ResetInfo, Self::Error> {
            let mut reset = self.inner.reset()?;
            reset.observation = reset.observation.cast(self.dtype);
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
    }

    impl DDPGLogger for Logger {
        fn log(&mut self, entry: &DeterministicActorCriticLogEntry) {
            self.updates += 1;
            assert!(entry.actor_updated);
            assert_eq!(entry.critic_losses.len(), 1);
            assert_eq!(entry.critic_q_values[0].dims(), [1, 1]);
            assert_eq!(entry.bellman_targets.dims(), [1, 1]);
            assert_eq!(entry.policy_actions.as_ref().unwrap().dims(), [1, 1]);
            assert!(!entry.actor_loss.as_ref().unwrap().is_require_grad());
            assert_eq!(entry.actor_learning_rate, Some(0.01));
        }

        fn log_collection(&mut self, entry: &DeterministicActorCriticCollectionLogEntry) {
            self.collections += 1;
            assert_eq!(entry.collection_rewards.dims(), [2, 1]);
        }
    }

    #[test]
    fn public_builder_and_agent_train_one_critic_every_update() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        for dtype in [DType::F32, DType::F64] {
            let device = Device::flex().autodiff();
            let mut actor = OnlineTarget::new(
                MLP::builder()
                    .input_size(4)
                    .output_size(1)
                    .hidden_layer_sizes(vec![4])
                    .output_activation(Tanh)
                    .options((&device, dtype))
                    .build()
                    .unwrap(),
            );
            let mut critic = OnlineTarget::new(ScalarStateActionCritic::new(
                MLP::builder()
                    .input_size(5)
                    .output_size(1)
                    .hidden_layer_sizes(vec![4])
                    .options((&device, dtype))
                    .build()
                    .unwrap(),
            ));
            let mut actor_opt = SgdConfig::new().init();
            let mut critic_opt = SgdConfig::new().init();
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
            let mut agent = DDPGAgent::builder()
                .actor_learning_rate(0.01)
                .critic_learning_rate(0.01)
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
                .logger(&mut logger)
                .build()
                .unwrap();
            let observations = Tensor::zeros([2, 4], (&device, dtype));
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
            agent
                .learn(
                    DDPGModels::builder()
                        .actor(&mut actor)
                        .actor_optimizer(&mut actor_opt)
                        .critic(&mut critic)
                        .critic_optimizer(&mut critic_opt)
                        .build(),
                    &mut env,
                    2,
                )
                .unwrap();
            agent
                .learn(
                    DDPGModels::builder()
                        .actor(&mut actor)
                        .actor_optimizer(&mut actor_opt)
                        .critic(&mut critic)
                        .critic_optimizer(&mut critic_opt)
                        .build(),
                    &mut env,
                    2,
                )
                .unwrap();
            assert_eq!(agent.inner.optimization_steps, 4);

            let observations = env.reset().unwrap();
            let actions = agent
                .act_for_training(actor.online(), &observations, &mut ())
                .unwrap();
            let step = env.step(actions.clone()).unwrap();
            agent
                .learn_from_timesteps(
                    DDPGModels::builder()
                        .actor(&mut actor)
                        .actor_optimizer(&mut actor_opt)
                        .critic(&mut critic)
                        .critic_optimizer(&mut critic_opt)
                        .build(),
                    &observations,
                    actions,
                    step,
                )
                .unwrap();
            assert_eq!(logger.updates, 6);
            assert_eq!(logger.collections, 3);
        }
    }

    #[test]
    fn ddpg_act_for_training_uses_random_warmup_actions() {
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
        let mut agent = DDPGAgent::<
            DeterministicActorCriticModelGroup<MLP, Critic, Tensor<2>, Tensor<2>, Tensor<3>>,
            _,
            _,
            std::convert::Infallible,
        >::builder()
        .actor_learning_rate(0.01)
        .critic_learning_rate(0.01)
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
    fn ddpg_act_for_training_rejects_invalid_warmup_observations() {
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
        let mut agent = DDPGAgent::<
            DeterministicActorCriticModelGroup<MLP, Critic, Tensor<2>, Tensor<2>, Tensor<3>>,
            _,
            _,
            std::convert::Infallible,
        >::builder()
        .actor_learning_rate(0.01)
        .critic_learning_rate(0.01)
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
        let observations = Tensor::zeros([2, 3], &device);

        assert!(
            agent
                .act_for_training(&actor, &observations, &mut ())
                .is_err()
        );
    }

    #[test]
    fn ddpg_act_uses_policy_during_warmup() {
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
        let mut agent = DDPGAgent::<
            DeterministicActorCriticModelGroup<MLP, Critic, Tensor<2>, Tensor<2>, Tensor<3>>,
            _,
            _,
            std::convert::Infallible,
        >::builder()
        .actor_learning_rate(0.01)
        .critic_learning_rate(0.01)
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
        let actions = agent.act(&actor, &observations, &mut ()).unwrap();
        device.seed(153);
        let expected = agent
            .inner
            .act(&actor, &observations)
            .unwrap()
            .without_autodiff();

        assert_eq!(actions.to_data(), expected.to_data());
    }

    #[test]
    fn caller_collected_training_matches_learn() {
        struct Parameters(Vec<f32>);

        impl ModuleVisitor for Parameters {
            /// Visits rank-D Float parameter values while preserving their tensor shape.
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0
                    .extend(param.val().into_data().try_to_vec::<f32>().unwrap());
            }
        }

        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let env_device = device.clone().without_autodiff();
        let build_env = || {
            VectorizedGymWrapper::new(vec![
                DTypeEnv {
                    inner: super::super::tests::EpisodeEnv {
                        device: env_device.clone(),
                        truncate: false,
                        steps: 0,
                    },
                    dtype: DType::F32,
                },
                DTypeEnv {
                    inner: super::super::tests::EpisodeEnv {
                        device: env_device.clone(),
                        truncate: false,
                        steps: 0,
                    },
                    dtype: DType::F32,
                },
            ])
            .unwrap()
        };
        let build_models = || {
            let actor = OnlineTarget::new(
                MLP::builder()
                    .input_size(1)
                    .output_size(1)
                    .hidden_layer_sizes(vec![4])
                    .output_activation(Tanh)
                    .options((&device, DType::F32))
                    .build()
                    .unwrap(),
            );
            let critic = OnlineTarget::new(ScalarStateActionCritic::new(
                MLP::builder()
                    .input_size(2)
                    .output_size(1)
                    .hidden_layer_sizes(vec![4])
                    .options((&device, DType::F32))
                    .build()
                    .unwrap(),
            ));
            let actor_opt = SgdConfig::new().init();
            let critic_opt = SgdConfig::new().init();
            (actor, critic, actor_opt, critic_opt)
        };
        let build_agent = |observation_space: BoxSpace<2>| {
            DDPGAgent::<_, _, _, VectorizedGymError<std::convert::Infallible>>::builder()
                .actor_learning_rate(0.01)
                .critic_learning_rate(0.01)
                .action_space(BoxSpace::new_with_universal_bounds(
                    [1, 1],
                    -1.0,
                    1.0,
                    &device,
                ))
                .observation_space(observation_space)
                .dtype(DType::F32)
                .exploration_noise(0.0)
                .replay_capacity(4)
                .batch_size(2)
                .update_frequency(6)
                .training_start(0)
                .training_horizon(8)
                .build()
                .unwrap()
        };

        device.seed(153);
        let mut learned_env = build_env();
        let (mut l_actor, mut l_critic, mut l_aopt, mut l_copt) = build_models();
        let mut learned_agent = build_agent(learned_env.observation_space());
        learned_agent
            .learn(
                DDPGModels::builder()
                    .actor(&mut l_actor)
                    .actor_optimizer(&mut l_aopt)
                    .critic(&mut l_critic)
                    .critic_optimizer(&mut l_copt)
                    .build(),
                &mut learned_env,
                6,
            )
            .unwrap();
        assert_eq!(learned_agent.inner.optimization_steps, 1);
        let mut learned_parameters = Parameters(Vec::new());
        l_actor.online().visit(&mut learned_parameters);
        l_critic.online().visit(&mut learned_parameters);

        device.seed(153);
        let mut caller_env = build_env();
        let (mut c_actor, mut c_critic, mut c_aopt, mut c_copt) = build_models();
        let mut caller_agent = build_agent(caller_env.observation_space());
        let mut observations = caller_env.reset().unwrap();
        for _ in 0..3 {
            let actions = caller_agent
                .act_for_training(c_actor.online(), &observations, &mut ())
                .unwrap();
            let step = caller_env.step(actions.clone()).unwrap();
            let next_observations = step.observations.clone();
            caller_agent
                .learn_from_timesteps(
                    DDPGModels::builder()
                        .actor(&mut c_actor)
                        .actor_optimizer(&mut c_aopt)
                        .critic(&mut c_critic)
                        .critic_optimizer(&mut c_copt)
                        .build(),
                    &observations,
                    actions,
                    step,
                )
                .unwrap();
            observations = next_observations;
        }
        assert_eq!(caller_agent.inner.optimization_steps, 1);
        let mut caller_parameters = Parameters(Vec::new());
        c_actor.online().visit(&mut caller_parameters);
        c_critic.online().visit(&mut caller_parameters);

        assert_eq!(learned_parameters.0, caller_parameters.0);
    }
}
