use bon::bon;
use burn::tensor::{Bool, Device, Int, Tensor};
use std::sync::Arc;

use super::{
    QAgentError, QCollectionLogEntry, QLearningAgent, QLearningConfigurationError, QLearningLogger,
    QLearningTarget, QLogEntry, QModels, QNetwork, selected_action_q_values,
};
use crate::{
    agents::Agent,
    gym::{MultiGym, MultiGymStepInfo},
    objectives::bellman_targets,
    parameter_schedule::{LinearSchedule, ParameterSchedule, ScheduleProgress},
    spaces::{Discrete, ObservationSpace},
};

pub trait DDQNLogger<I = ()> {
    fn log(&mut self, info: &QLogEntry);

    fn log_collection(&mut self, _info: &QCollectionLogEntry<I>) {}
}

struct DDQNLoggingInfo<'a, I> {
    logger: &'a mut dyn DDQNLogger<I>,
}

impl<I> QLearningLogger<I> for Option<DDQNLoggingInfo<'_, I>> {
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

struct DDQNTarget;

impl QLearningTarget for DDQNTarget {
    fn requires_online_next_q_values() -> bool {
        true
    }

    /// Computes Float targets [batch_size, 1] from rewards and Bool termination flags [batch_size, 1].
    /// Q tensors use [batch_size, action_count], the reward dtype, and the reward device.
    /// The online network selects next actions; the target network supplies their values.
    /// The shared training loop detaches the targets before computing the loss.
    fn target_q_values(
        rewards: &Tensor<2>,
        next_terminated: &Tensor<2, Bool>,
        online_next_q_values: Option<&Tensor<2>>,
        target_next_q_values: &Tensor<2>,
        gamma: f64,
    ) -> Tensor<2> {
        let online_next_q_values = online_next_q_values
            .expect("DDQN target calculation requires online next-observation Q values");
        let next_actions = online_next_q_values.clone().argmax(1);
        let next_q_values = selected_action_q_values(target_next_q_values, &next_actions);
        bellman_targets(
            rewards.clone(),
            next_terminated.clone(),
            next_q_values,
            gamma,
        )
    }
}

/// Double Deep Q-Network agent that borrows caller-owned models and optimizers per call via [`QModels`].
/// Supports any [`ObservationBatch`](crate::observation_batch::ObservationBatch) (tensors, tuples, or custom batches).
/// Native observation kinds and dtypes are preserved.
/// The model returns Float Q values `[batch_size, action_count]`; selected Int actions use `[batch_size, 1]`.
pub struct DDQNAgent<'a, M, S, GE, I = ()>
where
    S: ObservationSpace,
{
    inner: QLearningAgent<M, S, GE, DDQNTarget>,
    logging_info: Option<DDQNLoggingInfo<'a, I>>,
}

#[bon]
impl<'a, M, S, GE, I, ME: std::fmt::Debug> DDQNAgent<'a, M, S, GE, I>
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
        logger: Option<&'a mut dyn DDQNLogger<I>>,
        replay_device: Option<Device>,
    ) -> Result<Self, QLearningConfigurationError> {
        let inner = QLearningAgent::<M, S, GE, DDQNTarget>::builder()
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
            logging_info: logger.map(|logger| DDQNLoggingInfo { logger }),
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

impl<M, S, GE, I> Agent<I, 2> for DDQNAgent<'_, M, S, GE, I>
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
            name = "ddqn.learn",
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
        models::MaskedLogits,
        parameter_schedule::ConstantSchedule,
        spaces::{BoxSpace, LegalActionMaskedObservationSpace},
        wrappers::OutputMapMultiGymWrapper,
    };
    use burn::{
        optim::SgdConfig,
        tensor::{DType, Device},
    };
    use std::{convert::Infallible, marker::PhantomData};

    #[derive(Default)]
    struct RecordingLogger {
        update_timesteps: Vec<usize>,
        collection_timesteps: Vec<usize>,
    }

    impl DDQNLogger for RecordingLogger {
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
            let mut agent = DDQNAgent::builder()
                .action_space(Discrete::new(2).unwrap())
                .observation_space(env.observation_space())
                .learning_rate(0.01)
                .epsilon_schedule(|t| if t == 0.25 { f64::NAN } else { 0.0 })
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

            let saved = agent.schedule_progress();
            agent
                .set_schedule_progress(ScheduleProgress::new(None).unwrap())
                .unwrap();
            agent.set_schedule_progress(saved).unwrap();
            let mut invalid = saved;
            invalid.set_elapsed_steps(1);
            assert!(matches!(
                agent.set_schedule_progress(invalid),
                Err(QLearningConfigurationError::InvalidEpsilon)
            ));
            assert_eq!(agent.schedule_progress(), saved);
            assert_eq!(agent.inner.current_epsilon, 0.0);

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
    fn masked_logits_can_back_a_ddqn_q_network() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let model = MaskedLogits::new(network(&device, DType::F32));
        let mut agent = DDQNAgent::<_, _, std::convert::Infallible, ()>::builder()
            .action_space(Discrete::new(2).unwrap())
            .observation_space(LegalActionMaskedObservationSpace::new(
                BoxSpace::new_unbounded([1, 1], &device),
                2,
            ))
            .learning_rate(0.01)
            .build()
            .unwrap();
        let observations = crate::observation_batch::LegalActionMaskedObservation::new(
            Tensor::<2>::zeros([2, 1], &device),
            Tensor::<2, Bool>::from_data([[false, true], [true, false]], &device),
        );
        let _ = agent.act(&model, &observations, &mut ()).unwrap();
    }

    #[test]
    fn public_agent_accepts_native_boolean_observations_with_extra_item_axes() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let model = network(&device, DType::F64);
        let mut agent = DDQNAgent::<_, _, VectorizedGymError<Infallible>, ()>::builder()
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
    fn targets_select_online_actions_and_evaluate_target_values() {
        for dtype in [DType::F32, DType::F64] {
            let device = Device::flex().autodiff();
            let rewards = Tensor::<2>::from_data([[1.0f64], [2.0]], (&device, dtype));
            let terminated = Tensor::<2, Bool>::from_data([[false], [true]], &device);
            let target =
                Tensor::<2>::from_data([[5.0f64, 7.0, 9.0], [4.0, 8.0, 6.0]], (&device, dtype))
                    .require_grad();
            let online =
                Tensor::<2>::from_data([[3.0f64, 100.0, 0.0], [10.0, 2.0, 1.0]], (&device, dtype));
            let values =
                DDQNTarget::target_q_values(&rewards, &terminated, Some(&online), &target, 0.9);
            assert_eq!(values.dims(), [2, 1]);
            assert_eq!(values.dtype(), dtype);
            let data = values
                .clone()
                .into_data()
                .convert::<f64>()
                .try_to_vec::<f64>()
                .unwrap();
            assert!((data[0] - 7.3).abs() < 1e-6);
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
            assert!((target_gradient[1] - 0.9).abs() < 1e-6);
            assert_eq!(&target_gradient[3..], &[0.0; 3]);
        }
    }
}
