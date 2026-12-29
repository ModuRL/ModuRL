use bon::bon;
use burn::tensor::{Bool, Device, Int, Tensor};
use std::sync::Arc;

use super::{
    QAgentError, QCollectionLogEntry, QLearningAgent, QLearningConfigurationError, QLearningLogger,
    QLearningTarget, QLogEntry, QModels, QNetwork,
};
use crate::{
    agents::Agent,
    gym::{MultiGym, MultiGymStepInfo},
    objectives::bellman_targets,
    parameter_schedule::{LinearSchedule, ParameterSchedule, ScheduleProgress},
    spaces::{Discrete, ObservationSpace},
};

pub trait DQNLogger<I = ()> {
    fn log(&mut self, info: &QLogEntry);

    fn log_collection(&mut self, _info: &QCollectionLogEntry<I>) {}
}

struct DQNLoggingInfo<'a, I> {
    logger: &'a mut dyn DQNLogger<I>,
}

impl<I> QLearningLogger<I> for Option<DQNLoggingInfo<'_, I>> {
    fn log_update(&mut self, entry: &QLogEntry) {
        if let Some(info) = self {
            info.logger.log(entry);
        }
    }

    fn log_collection(&mut self, entry: &QCollectionLogEntry<I>) {
        if let Some(info) = self {
            info.logger.log_collection(entry);
        }
    }
}

struct DQNTarget;

impl QLearningTarget for DQNTarget {
    fn requires_online_next_q_values() -> bool {
        false
    }

    /// Computes Float targets [batch_size, 1] from rewards and Bool termination flags [batch_size, 1].
    /// Q tensors use [batch_size, action_count], the reward dtype, and the reward device.
    /// The target network supplies the maximum next-action value.
    /// The shared training loop detaches the targets before computing the loss.
    fn target_q_values(
        rewards: &Tensor<2>,
        next_terminated: &Tensor<2, Bool>,
        _online_next_q_values: Option<&Tensor<2>>,
        target_next_q_values: &Tensor<2>,
        gamma: f64,
    ) -> Tensor<2> {
        bellman_targets(
            rewards.clone(),
            next_terminated.clone(),
            target_next_q_values.clone().max_dim(1),
            gamma,
        )
    }
}

/// Deep Q-Network agent that borrows caller-owned models and optimizers per call via [`QModels`].
/// Supports any [`ObservationBatch`](crate::observation_batch::ObservationBatch) (tensors, tuples, or custom batches).
/// Native observation kinds and dtypes are preserved.
/// The model returns Float Q values `[batch_size, action_count]`; selected Int actions use `[batch_size, 1]`.
pub struct DQNAgent<'a, M, S, GE, I = ()>
where
    S: ObservationSpace,
{
    inner: QLearningAgent<M, S, GE, DQNTarget>,
    logging_info: Option<DQNLoggingInfo<'a, I>>,
}

#[bon]
impl<'a, M, S, GE, I, ME: std::fmt::Debug> DQNAgent<'a, M, S, GE, I>
where
    S: ObservationSpace,
    M: QNetwork<S::Batch, Error = ME>,
    GE: std::fmt::Debug,
{
    /// Creates an agent for native observations `[batch_size, ...item_shape]` and Int actions `[batch_size, 1]`.
    /// The target model starts as a detached copy of the online model and receives periodic hard updates.
    /// Model parameters and Q outputs must use the optimization device. Q outputs must match the environment reward dtype.
    /// Replay preserves native observations and rewards in their first-batch dtypes.
    /// Construction returns an error for invalid sizes, schedules, or learning rate.
    /// Random actions are sampled via [`QNetwork::sample_random_actions`] (for example, [`MaskedLogits`](crate::models::MaskedLogits) samples only legal actions).
    #[builder]
    pub fn new(
        action_space: Discrete,
        observation_space: S,
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        #[builder(default = 1000)] target_update_interval: usize,
        #[builder(
            default = Box::new(LinearSchedule::new(1.0, 0.1)),
            with = |schedule: impl ParameterSchedule + 'static| Box::new(schedule)
        )]
        epsilon_schedule: Box<dyn ParameterSchedule>,
        #[builder(default = 10000)] replay_capacity: usize,
        #[builder(default = 32)] batch_size: usize,
        #[builder(default = 0.99)] gamma: f64,
        #[builder(default = 4)] update_frequency: usize,
        #[builder(default = 1000)] training_start: usize,
        training_horizon: Option<usize>,
        logger: Option<&'a mut dyn DQNLogger<I>>,
        replay_device: Option<Device>,
    ) -> Result<Self, QLearningConfigurationError> {
        let inner = QLearningAgent::<M, S, GE, DQNTarget>::builder()
            .action_space(action_space)
            .observation_space(observation_space)
            .learning_rate(learning_rate)
            .target_update_interval(target_update_interval)
            .epsilon_schedule(move |progress| epsilon_schedule.value(progress))
            .replay_capacity(replay_capacity)
            .batch_size(batch_size)
            .gamma(gamma)
            .update_frequency(update_frequency)
            .training_start(training_start)
            .maybe_training_horizon(training_horizon)
            .maybe_replay_device(replay_device)
            .build()?;
        Ok(Self {
            inner,
            logging_info: logger.map(|logger| DQNLoggingInfo { logger }),
        })
    }

    /// Returns the training horizon and number of collected timesteps.
    pub fn schedule_progress(&self) -> ScheduleProgress {
        self.inner.schedule_progress()
    }

    /// Restores schedule progress and updates epsilon for the next action.
    /// Returns an error without changing progress if the new epsilon is invalid.
    pub fn set_schedule_progress(
        &mut self,
        progress: ScheduleProgress,
    ) -> Result<(), QLearningConfigurationError> {
        self.inner.set_schedule_progress(progress)
    }

    pub fn get_action_space(&self) -> &Discrete {
        self.inner.get_action_space()
    }

    pub fn get_observation_space(&self) -> &S {
        self.inner.get_observation_space()
    }
}

impl<M, S, GE, I> Agent<I, 2> for DQNAgent<'_, M, S, GE, I>
where
    S: ObservationSpace,
    M: QNetwork<S::Batch>,
    M::Error: std::fmt::Debug,
    GE: std::fmt::Debug,
{
    type Error = QAgentError<GE, M::Error>;
    type Env<'e> =
        dyn MultiGym<I, 2, Error = GE, ActionSpace = Discrete, ObservationSpace = S> + 'e;
    type ActionSpace = Discrete;
    type ObservationSpace = S;
    type ActContext<'c> = ();
    type TrainingActions = Tensor<2, Int>;
    type ActModels<'m>
        = &'m M
    where
        Self: 'm;
    type TrainModels<'m>
        = QModels<'m, M>
    where
        Self: 'm;

    /// Selects U32 Int actions `[batch_size, 1]` for observations `[batch_size, ...item_shape]`.
    /// Transfers observations to the optimization device and preserves their kinds and dtypes.
    fn act_for_training<'m>(
        &mut self,
        models: &'m M,
        observations: &S::Batch,
        _context: &mut Self::ActContext<'_>,
    ) -> Result<Tensor<2, Int>, Self::Error>
    where
        Self: 'm,
    {
        self.inner.act(models, observations)
    }

    /// Trains with native observations `[num_envs, ...item_shape]` and Int actions `[num_envs, 1]`.
    /// Uses terminal observations for targets and keeps termination distinct from truncation.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "dqn.learn",
            target = "modurl::performance",
            skip_all,
            fields(num_timesteps)
        )
    )]
    fn learn<'m>(
        &mut self,
        models: QModels<'m, M>,
        env: &mut Self::Env<'_>,
        num_timesteps: usize,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        self.inner
            .learn(models, env, num_timesteps, &mut self.logging_info)
    }

    /// Stores one caller-collected batch with observations `[num_envs, ...item_shape]`.
    fn learn_from_timesteps<'m>(
        &mut self,
        models: QModels<'m, M>,
        observations: &S::Batch,
        actions: Tensor<2, Int>,
        step: MultiGymStepInfo<I, S::Batch>,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        self.inner
            .learn_from_timesteps(models, observations, actions, step, &mut self.logging_info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        agents::q_learning::tests::{ObservationFixture, network},
        agents::test_support::FixedEnv,
        gym::{VectorizedGymError, VectorizedGymWrapper},
        models::{Forward, MaskedLogits},
        observation_batch::{LegalActionMaskedObservation, ObservationBatch},
        parameter_schedule::ConstantSchedule,
        spaces::{BoxSpace, LegalActionMaskedObservationSpace},
        wrappers::OutputMapMultiGymWrapper,
    };
    use burn::{
        module::Module,
        optim::SgdConfig,
        tensor::{DType, Device, Int, Tensor},
    };
    use std::{
        convert::Infallible,
        marker::PhantomData,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    #[derive(Default)]
    struct RecordingLogger {
        update_timesteps: Vec<usize>,
        collection_timesteps: Vec<usize>,
    }

    impl DQNLogger for RecordingLogger {
        fn log(&mut self, entry: &QLogEntry) {
            assert_eq!(entry.q_values.dims(), [1, 1]);
            assert_eq!(entry.replay_rewards.dims(), [1, 1]);
            assert_eq!(entry.q_values.dtype(), entry.replay_rewards.dtype());
            self.update_timesteps.push(entry.collection_timestep);
        }

        fn log_collection(&mut self, entry: &QCollectionLogEntry) {
            assert_eq!(entry.collection_rewards.dims(), [2, 1]);
            self.collection_timesteps.push(entry.collection_timestep);
        }
    }

    #[test]
    fn public_agent_runs_actions_collection_training_and_logging() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        for dtype in [DType::F32, DType::F64] {
            let device = Device::flex().autodiff();
            let env = VectorizedGymWrapper::new(vec![
                FixedEnv::new(device.clone().without_autodiff()),
                FixedEnv::new(device.clone().without_autodiff()),
            ])
            .unwrap();
            let mut env = OutputMapMultiGymWrapper::new(
                env,
                Ok::<_, Infallible>,
                move |mut step: MultiGymStepInfo| {
                    step.rewards = step.rewards.cast(dtype);
                    Ok::<_, Infallible>(step)
                },
            );
            let mut q_net =
                crate::agents::online_target::OnlineTarget::new(network(&device, dtype));
            let mut optimizer = SgdConfig::new().init();
            let mut logger = RecordingLogger::default();
            let mut agent = DQNAgent::builder()
                .action_space(Discrete::new(2).unwrap())
                .observation_space(env.observation_space())
                .learning_rate(0.01)
                .epsilon_schedule(ConstantSchedule::new(0.0))
                .replay_capacity(4)
                .batch_size(1)
                .training_start(1)
                .update_frequency(1)
                .target_update_interval(2)
                .training_horizon(4)
                .logger(&mut logger)
                .build()
                .unwrap();
            assert_eq!(agent.get_action_space().get_possible_values(), 2);
            assert_eq!(
                agent.get_observation_space().shape().as_leaf().unwrap(),
                [4]
            );
            let actions = agent
                .act(q_net.online(), &Tensor::zeros([2, 4], &device), &mut ())
                .unwrap();
            assert_eq!(actions.dims(), [2, 1]);
            assert_eq!(actions.into_data().try_to_vec::<u32>().unwrap(), [1, 1]);
            let initial_parameters = q_net.online().values.val().into_data();
            let models = QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build();
            agent.learn(models, &mut env, 2).unwrap();
            assert_eq!(agent.inner.optimization_steps, 2);
            let updated_parameters = q_net.online().values.val().into_data();
            assert_ne!(initial_parameters, updated_parameters);

            let observations = env.reset().unwrap();
            let actions = agent
                .act_for_training(q_net.online(), &observations, &mut ())
                .unwrap();
            let step = env.step(actions.clone()).unwrap();
            let models = QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build();
            agent
                .learn_from_timesteps(models, &observations, actions, step)
                .unwrap();
            assert_eq!(agent.inner.schedule_progress.elapsed_steps(), 4);
            assert_eq!(logger.collection_timesteps, [2, 4]);
            assert_eq!(logger.update_timesteps, [1, 2, 3, 4]);
        }
    }

    #[test]
    fn legal_action_mask_restricts_random_actions() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let model = MaskedLogits::new(network(&device, DType::F32));
        let mut agent = DQNAgent::<_, _, std::convert::Infallible, ()>::builder()
            .action_space(Discrete::new(2).unwrap())
            .observation_space(LegalActionMaskedObservationSpace::new(
                BoxSpace::new_unbounded([1, 1], &device),
                2,
            ))
            .learning_rate(0.01)
            .epsilon_schedule(ConstantSchedule::new(1.0))
            .build()
            .unwrap();
        let observations = LegalActionMaskedObservation::new(
            Tensor::<2>::zeros([32, 1], &device),
            Tensor::<2, Bool>::from_data([[false, true]], &device).expand([32, 2]),
        );
        let actions = agent.act(&model, &observations, &mut ()).unwrap();
        assert!(
            actions
                .into_data()
                .try_to_vec::<u32>()
                .unwrap()
                .into_iter()
                .all(|action| action == 1)
        );
    }

    #[test]
    fn caller_collected_training_matches_learn() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let build_env = || {
            VectorizedGymWrapper::new(vec![
                FixedEnv::new(device.clone().without_autodiff()),
                FixedEnv::new(device.clone().without_autodiff()),
            ])
            .unwrap()
        };
        let build_agent = |observation_space| {
            DQNAgent::<_, _, VectorizedGymError<Infallible>>::builder()
                .action_space(Discrete::new(2).unwrap())
                .observation_space(observation_space)
                .learning_rate(0.01)
                .epsilon_schedule(ConstantSchedule::new(0.0))
                .replay_capacity(4)
                .batch_size(2)
                .training_start(1)
                .update_frequency(6)
                .target_update_interval(2)
                .training_horizon(8)
                .build()
                .unwrap()
        };

        device.seed(153);
        let mut learned_env = build_env();
        let mut learned_q =
            crate::agents::online_target::OnlineTarget::new(network(&device, DType::F32));
        let mut learned_opt = SgdConfig::new().init();
        let mut learned_agent = build_agent(learned_env.observation_space());
        learned_agent
            .learn(
                QModels::builder()
                    .network(&mut learned_q)
                    .optimizer(&mut learned_opt)
                    .build(),
                &mut learned_env,
                6,
            )
            .unwrap();
        assert_eq!(learned_agent.inner.optimization_steps, 1);
        let learned_parameters = learned_q.online().values.val().into_data();

        device.seed(153);
        let mut caller_env = build_env();
        let mut caller_q =
            crate::agents::online_target::OnlineTarget::new(network(&device, DType::F32));
        let mut caller_opt = SgdConfig::new().init();
        let mut caller_agent = build_agent(caller_env.observation_space());
        let mut observations = caller_env.reset().unwrap();
        for _ in 0..3 {
            let actions = caller_agent
                .act_for_training(caller_q.online(), &observations, &mut ())
                .unwrap();
            let step = caller_env.step(actions.clone()).unwrap();
            let next_observations = step.observations.clone();
            caller_agent
                .learn_from_timesteps(
                    QModels::builder()
                        .network(&mut caller_q)
                        .optimizer(&mut caller_opt)
                        .build(),
                    &observations,
                    actions,
                    step,
                )
                .unwrap();
            observations = next_observations;
        }
        assert_eq!(caller_agent.inner.optimization_steps, 1);
        assert_eq!(
            learned_parameters,
            caller_q.online().values.val().into_data()
        );
    }

    #[test]
    fn dqn_counts_stored_transitions_when_update_fails() {
        #[derive(Module, Debug)]
        struct FailingQNetwork {
            inner: crate::agents::q_learning::tests::TestNetwork,
            #[module(skip)]
            forward_calls: Arc<AtomicUsize>,
        }

        impl<const R: usize> Forward<Tensor<R>> for FailingQNetwork {
            type Output = Tensor<2>;
            type Error = crate::models::ModelError;

            /// Returns an error for observations shaped `[batch_size, ...observation_shape]`.
            fn forward(&self, _observations: Tensor<R>) -> Result<Tensor<2>, Self::Error> {
                self.forward_calls.fetch_add(1, Ordering::Relaxed);
                Err(crate::models::ModelError::InputDevice)
            }
        }

        impl<const R: usize> QNetwork<Tensor<R>> for FailingQNetwork where Tensor<R>: ObservationBatch {}

        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let calls = Arc::new(AtomicUsize::new(0));
        let mut env = VectorizedGymWrapper::new(vec![
            FixedEnv::new(device.clone().without_autodiff()),
            FixedEnv::new(device.clone().without_autodiff()),
        ])
        .unwrap();
        let mut q_net = crate::agents::online_target::OnlineTarget::new(FailingQNetwork {
            inner: network(&device, DType::F32),
            forward_calls: calls.clone(),
        });
        let mut optimizer = SgdConfig::new().init();
        let mut agent = DQNAgent::<_, _, VectorizedGymError<Infallible>>::builder()
            .action_space(Discrete::new(2).unwrap())
            .observation_space(env.observation_space())
            .learning_rate(0.01)
            .epsilon_schedule(ConstantSchedule::new(0.0))
            .replay_capacity(4)
            .batch_size(2)
            .training_start(0)
            .update_frequency(1)
            .target_update_interval(10)
            .training_horizon(10)
            .build()
            .unwrap();

        let observations = env.reset().unwrap();
        let actions = Tensor::<2, Int>::zeros([2, 1], &observations.device());
        let step = env.step(actions.clone()).unwrap();
        assert!(
            agent
                .learn_from_timesteps(
                    QModels::builder()
                        .network(&mut q_net)
                        .optimizer(&mut optimizer)
                        .build(),
                    &observations,
                    actions,
                    step,
                )
                .is_err()
        );
        assert!(calls.load(Ordering::Relaxed) > 0);
        assert_eq!(agent.inner.schedule_progress.elapsed_steps(), 2);
    }

    #[test]
    fn dqn_syncs_target_after_update_fails() {
        #[derive(Module, Debug)]
        struct FailOnFourthForwardNetwork {
            inner: crate::agents::q_learning::tests::TestNetwork,
            #[module(skip)]
            forward_calls: Arc<AtomicUsize>,
        }

        impl<const R: usize> Forward<Tensor<R>> for FailOnFourthForwardNetwork {
            type Output = Tensor<2>;
            type Error = crate::models::ModelError;

            /// Maps observations `[batch_size, ...observation_shape]` to Q-values `[batch_size, actions]`; fails the second update after the first has changed the online parameters.
            fn forward(&self, observations: Tensor<R>) -> Result<Tensor<2>, Self::Error> {
                if self.forward_calls.fetch_add(1, Ordering::Relaxed) == 3 {
                    Err(crate::models::ModelError::InputDevice)
                } else {
                    Ok(self.inner.forward(observations).unwrap())
                }
            }
        }

        impl<const R: usize> QNetwork<Tensor<R>> for FailOnFourthForwardNetwork where
            Tensor<R>: ObservationBatch
        {
        }

        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let calls = Arc::new(AtomicUsize::new(0));
        let mut env = VectorizedGymWrapper::new(vec![
            FixedEnv::new(device.clone().without_autodiff()),
            FixedEnv::new(device.clone().without_autodiff()),
        ])
        .unwrap();
        let mut q_net =
            crate::agents::online_target::OnlineTarget::new(FailOnFourthForwardNetwork {
                inner: network(&device, DType::F32),
                forward_calls: calls.clone(),
            });
        let mut optimizer = SgdConfig::new().init();
        let mut agent = DQNAgent::<_, _, VectorizedGymError<Infallible>>::builder()
            .action_space(Discrete::new(2).unwrap())
            .observation_space(env.observation_space())
            .learning_rate(0.01)
            .epsilon_schedule(ConstantSchedule::new(0.0))
            .replay_capacity(4)
            .batch_size(2)
            .training_start(0)
            .update_frequency(1)
            .target_update_interval(2)
            .training_horizon(10)
            .build()
            .unwrap();

        let initial_parameters = q_net.online().inner.values.val().into_data();
        let observations = env.reset().unwrap();
        let actions = Tensor::<2, Int>::zeros([2, 1], &observations.device());
        let step = env.step(actions.clone()).unwrap();
        assert!(
            agent
                .learn_from_timesteps(
                    QModels::builder()
                        .network(&mut q_net)
                        .optimizer(&mut optimizer)
                        .build(),
                    &observations,
                    actions,
                    step,
                )
                .is_err()
        );
        assert_eq!(calls.load(Ordering::Relaxed), 4);
        assert_eq!(agent.inner.schedule_progress.elapsed_steps(), 2);

        let online_parameters = q_net.online().inner.values.val().into_data();
        assert_ne!(online_parameters, initial_parameters);
        assert_eq!(
            q_net.target().inner.values.val().into_data(),
            online_parameters
        );
    }

    #[test]
    fn caller_collected_steps_advance_the_epsilon_schedule() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let mut env = VectorizedGymWrapper::new(vec![
            FixedEnv::new(device.clone().without_autodiff()),
            FixedEnv::new(device.clone().without_autodiff()),
        ])
        .unwrap();
        let mut q_net =
            crate::agents::online_target::OnlineTarget::new(network(&device, DType::F32));
        let mut optimizer = SgdConfig::new().init();
        let mut agent = DQNAgent::<_, _, VectorizedGymError<Infallible>>::builder()
            .action_space(Discrete::new(2).unwrap())
            .observation_space(env.observation_space())
            .learning_rate(0.01)
            .epsilon_schedule(crate::parameter_schedule::LinearSchedule::new(1.0, 0.0))
            .replay_capacity(8)
            .batch_size(1)
            .training_start(10)
            .update_frequency(1)
            .target_update_interval(2)
            .training_horizon(4)
            .build()
            .unwrap();
        let mut observations = env.reset().unwrap();
        for expected_epsilon in [0.5, 0.0] {
            let actions = agent
                .act_for_training(q_net.online(), &observations, &mut ())
                .unwrap();
            let step = env.step(actions.clone()).unwrap();
            let next_observations = step.observations.clone();
            agent
                .learn_from_timesteps(
                    QModels::builder()
                        .network(&mut q_net)
                        .optimizer(&mut optimizer)
                        .build(),
                    &observations,
                    actions,
                    step,
                )
                .unwrap();
            assert_eq!(agent.inner.current_epsilon, expected_epsilon);
            observations = next_observations;
        }
        let mut saved = ScheduleProgress::new(Some(8)).unwrap();
        saved.set_elapsed_steps(2);
        agent.set_schedule_progress(saved).unwrap();
        assert_eq!(agent.schedule_progress(), saved);
        assert_eq!(agent.inner.current_epsilon, 0.75);
        let actions = agent
            .act_for_training(q_net.online(), &observations, &mut ())
            .unwrap();
        let step = env.step(actions.clone()).unwrap();
        agent
            .learn_from_timesteps(
                QModels::builder()
                    .network(&mut q_net)
                    .optimizer(&mut optimizer)
                    .build(),
                &observations,
                actions,
                step,
            )
            .unwrap();
        assert_eq!(agent.schedule_progress().elapsed_steps(), 4);
        assert_eq!(agent.inner.current_epsilon, 0.5);
    }

    #[test]
    fn public_agent_accepts_native_boolean_observations_with_extra_item_axes() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let model = network(&device, DType::F64);
        let mut agent = DQNAgent::<_, _, VectorizedGymError<Infallible>, ()>::builder()
            .action_space(Discrete::new(2).unwrap())
            .observation_space(ObservationFixture::<3, Bool> { _kind: PhantomData })
            .learning_rate(0.01)
            .epsilon_schedule(ConstantSchedule::new(0.0))
            .replay_capacity(4)
            .batch_size(1)
            .training_horizon(4)
            .build()
            .unwrap();
        let observations = Tensor::<3, Bool>::from_data([[[true]], [[false]]], &device);
        let actions = agent.act(&model, &observations, &mut ()).unwrap();
        assert_eq!(actions.dims(), [2, 1]);
        assert_eq!(actions.into_data().try_to_vec::<u32>().unwrap(), [1, 1]);
    }

    #[test]
    fn targets_use_target_max_and_mask_termination() {
        for dtype in [DType::F32, DType::F64] {
            let device = Device::flex().autodiff();
            let rewards = Tensor::<2>::from_data([[1.0f64], [2.0]], (&device, dtype));
            let terminated = Tensor::<2, Bool>::from_data([[false], [true]], &device);
            let target =
                Tensor::<2>::from_data([[10.0f64, 1.0, 3.0], [2.0, 4.0, 0.0]], (&device, dtype))
                    .require_grad();

            let values = DQNTarget::target_q_values(&rewards, &terminated, None, &target, 0.9);
            assert_eq!(values.dims(), [2, 1]);
            assert_eq!(values.dtype(), dtype);
            let data = values
                .clone()
                .into_data()
                .convert::<f64>()
                .try_to_vec::<f64>()
                .unwrap();
            assert!((data[0] - 10.0).abs() < 1e-6);
            assert_eq!(data[1], 2.0);
            // Detachment belongs to the shared training loop, not the target formula.
            let gradients = values.sum().backward();
            let target_gradient = target
                .grad(&gradients)
                .unwrap()
                .into_data()
                .convert::<f64>()
                .try_to_vec::<f64>()
                .unwrap();
            assert!((target_gradient[0] - 0.9).abs() < 1e-6);
            assert_eq!(&target_gradient[3..], &[0.0; 3]);
        }
    }

    #[test]
    fn selected_values_and_bellman_targets_preserve_mean_squared_error() {
        let device = Device::flex();
        let q_values = Tensor::<2>::from_data([[1.0f32, 5.0, 2.0], [7.0, 3.0, 4.0]], &device);
        let actions = Tensor::<2, Int>::from_data([[1i32], [2]], &device);
        let rewards = Tensor::<2>::from_data([[1.0f32], [2.0]], &device);
        let terminated = Tensor::<2, Bool>::from_data([[false], [true]], &device);
        let target_values = Tensor::<2>::from_data([[10.0f32, 1.0, 3.0], [2.0, 4.0, 0.0]], &device);
        let selected = super::super::selected_action_q_values(&q_values, &actions);
        let targets = DQNTarget::target_q_values(&rewards, &terminated, None, &target_values, 0.9);
        let loss = (selected - targets).square().mean();
        assert!((loss.into_scalar::<f32>() - 14.5).abs() < 1e-6);
    }
}
