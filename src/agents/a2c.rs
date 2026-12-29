//! Advantage Actor-Critic implemented as a constrained PPO configuration.
//!
//! A2C disables policy and value clipping, uses one optimization epoch,
//! and trains on the complete rollout as one minibatch.

use super::{
    Agent,
    ppo::{
        PPOAgent, PPOConfigurationError, PPOError, PPOModelGroup, PPOModelTypes, PPONetwork,
        PolicySamples,
    },
};
use crate::{
    advantage_estimation::{AdvantageEstimator, GAE},
    buffers::experience::ExperienceBatchError,
    gym::{MultiGym, MultiGymStepInfo},
    observation_batch::ObservationBatchError,
    parameter_schedule::{ParameterSchedule, ScheduleProgress},
    sampling::SamplingError,
    spaces::{ActionMap, ObservationSpace},
    tensor_rank::NextRank,
};
use bon::bon;
use burn::tensor::{DType, Tensor, TensorReadError};

pub use super::ppo::{
    PPOCollectionLogEntry as A2CCollectionLogEntry, PPOEpisodeLogEntry as A2CEpisodeLogEntry,
    PPOLogEntry as A2CLogEntry, PPOLogger as A2CLogger,
};

/// Invalid A2C agent, network, or rollout configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum A2CConfigurationError {
    #[error("batch size must be nonzero")]
    ZeroBatchSize,
    #[error("training horizon must be nonzero")]
    ZeroTrainingHorizon,
    #[error("gamma must be finite and in 0..=1")]
    InvalidGamma,
    #[error("value coefficient must be finite and nonnegative")]
    InvalidValueCoefficient,
    #[error("entropy coefficient must be finite and nonnegative")]
    InvalidEntropyCoefficient,
    #[error("learning rate must be finite and positive")]
    InvalidLearningRate,
    #[error("the environment count must be nonzero")]
    ZeroEnvironments,
    #[error("batch size must be divisible by the environment count")]
    BatchNotDivisibleByEnvironmentCount,
}

impl A2CConfigurationError {
    fn from_ppo(error: PPOConfigurationError) -> Self {
        match error {
            PPOConfigurationError::ZeroBatchSize => Self::ZeroBatchSize,
            PPOConfigurationError::ZeroTrainingHorizon => Self::ZeroTrainingHorizon,
            PPOConfigurationError::InvalidGamma => Self::InvalidGamma,
            PPOConfigurationError::InvalidValueCoefficient => Self::InvalidValueCoefficient,
            PPOConfigurationError::InvalidEntropyCoefficient => Self::InvalidEntropyCoefficient,
            PPOConfigurationError::InvalidLearningRate => Self::InvalidLearningRate,
            PPOConfigurationError::ZeroEnvironments => Self::ZeroEnvironments,
            PPOConfigurationError::BatchNotDivisibleByEnvironmentCount => {
                Self::BatchNotDivisibleByEnvironmentCount
            }
            PPOConfigurationError::ZeroMiniBatchSize | PPOConfigurationError::ZeroEpochs => {
                unreachable!(
                    "A2C uses one epoch and PPO validates batch size before minibatch size"
                )
            }
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum A2CError<AE, GE, SE>
where
    AE: std::fmt::Debug,
    GE: std::fmt::Debug,
    SE: std::fmt::Debug,
{
    #[error("critic dtype {critic:?} must match environment reward dtype {reward:?}")]
    CriticRewardDTypeMismatch { critic: DType, reward: DType },
    #[error(
        "advantage estimates must match rollout values: shape {expected:?}, dtype {dtype:?}, and device"
    )]
    AdvantageEstimateMismatch { expected: [usize; 3], dtype: DType },
    #[error("network failed: {0}")]
    NetworkError(#[source] AE),
    #[error("gym failed: {0}")]
    GymError(#[source] GE),
    #[error("reading A2C tensor data failed: {0}")]
    TensorError(#[from] TensorReadError),
    #[error("rollout batching failed: {0}")]
    ExperienceBatch(#[from] ExperienceBatchError),
    #[error("observation batching failed: {0}")]
    ObservationBatch(#[from] ObservationBatchError),
    #[error("minibatch sampling failed: {0}")]
    Sampling(#[from] SamplingError),
    #[error("space operation failed: {0}")]
    SpaceError(#[source] SE),
    #[error("invalid A2C configuration: {0}")]
    ConfigurationError(#[from] A2CConfigurationError),
    #[error(
        "termination batches differ in length: {terminated} termination flags and {truncated} truncation flags"
    )]
    MismatchedTerminationBatch { terminated: usize, truncated: usize },
    #[error("batch length mismatch for {field}: expected {expected}, got {actual}")]
    BatchLengthMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("no prepared rollout is available")]
    MissingPreparedRollout,
    #[error("old value estimates are missing")]
    MissingOldValues,
}

impl<AE: std::fmt::Debug, GE: std::fmt::Debug, SE: std::fmt::Debug> A2CError<AE, GE, SE> {
    fn from_ppo(error: PPOError<AE, GE, SE>) -> Self {
        match error {
            PPOError::CriticRewardDTypeMismatch { critic, reward } => {
                Self::CriticRewardDTypeMismatch { critic, reward }
            }
            PPOError::AdvantageEstimateMismatch { expected, dtype } => {
                Self::AdvantageEstimateMismatch { expected, dtype }
            }
            PPOError::NetworkError(error) => Self::NetworkError(error),
            PPOError::GymError(error) => Self::GymError(error),
            PPOError::TensorError(error) => Self::TensorError(error),
            PPOError::ExperienceBatch(error) => Self::ExperienceBatch(error),
            PPOError::ObservationBatch(error) => Self::ObservationBatch(error),
            PPOError::Sampling(error) => Self::Sampling(error),
            PPOError::SpaceError(error) => Self::SpaceError(error),
            PPOError::ConfigurationError(error) => A2CConfigurationError::from_ppo(error).into(),
            PPOError::MismatchedTerminationBatch {
                terminated,
                truncated,
            } => Self::MismatchedTerminationBatch {
                terminated,
                truncated,
            },
            PPOError::BatchLengthMismatch {
                field,
                expected,
                actual,
            } => Self::BatchLengthMismatch {
                field,
                expected,
                actual,
            },
            PPOError::MissingPreparedRollout => Self::MissingPreparedRollout,
            PPOError::MissingOldValues => Self::MissingOldValues,
        }
    }
}

/// Advantage Actor-Critic agent with one unclipped full-rollout update.
pub struct A2CAgent<'a, G: PPOModelTypes, OS, AS, GE, I = (), const A: usize = 2> {
    pub(crate) inner: PPOAgent<'a, G, OS, AS, GE, I, A>,
}

#[bon]
impl<'a, G: PPOModelTypes, OS, AS, GE, I, const A: usize> A2CAgent<'a, G, OS, AS, GE, I, A> {
    /// Returns the training horizon and elapsed timesteps for completed rollouts.
    pub fn schedule_progress(&self) -> ScheduleProgress {
        self.inner.schedule_progress()
    }

    /// Restores schedule progress without changing any buffered rollout data.
    pub fn set_schedule_progress(&mut self, progress: ScheduleProgress) {
        self.inner.set_schedule_progress(progress);
    }

    /// Builds A2C with one unclipped optimization epoch over the complete rollout.
    /// Policy actions have rank L and environment actions have rank A.
    /// Models and optimizers are borrowed per `act` / `learn` call.
    /// Batch size must be divisible by the environment count.
    #[builder]
    pub fn new<N, const L: usize>(
        action_space: AS,
        observation_space: OS,
        network_config: N,
        #[builder(default = 0.99)] gamma: f64,
        #[builder(
            default = Box::new(GAE::new(1.0).unwrap()),
            with = |estimator: impl AdvantageEstimator + 'static| Box::new(estimator)
        )]
        advantage_estimator: Box<dyn AdvantageEstimator>,
        #[builder(default = false)] normalize_advantage: bool,
        #[builder(default = false)] normalize_returns: bool,
        #[builder(default = 0.5)] vf_coef: f64,
        #[builder(default = 0.0)] ent_coef: f64,
        #[builder(default = 1024)] batch_size: usize,
        #[builder(default = 0.5)] gradient_clip: f64,
        training_horizon: Option<usize>,
        logger: Option<&'a mut dyn A2CLogger<I>>,
    ) -> Result<Self, A2CConfigurationError>
    where
        N: PPONetwork<OS::Batch, L, ModelGroup = G>,
        G: PPOModelTypes<Network = N, Observation = OS::Batch, Action = Tensor<L>>,
        OS: ObservationSpace,
        AS: ActionMap<L, A>,
        AS::Error: std::fmt::Debug,
        Tensor<L>: NextRank,
        GE: std::fmt::Debug,
    {
        let inner = PPOAgent::builder()
            .action_space(action_space)
            .observation_space(observation_space)
            .network_config(network_config)
            .clipped(false)
            .clip_value_loss(false)
            .gamma(gamma)
            .advantage_estimator(advantage_estimator)
            .normalize_advantage(normalize_advantage)
            .normalize_returns(normalize_returns)
            .vf_coef(vf_coef)
            .ent_coef(ent_coef)
            .batch_size(batch_size)
            .mini_batch_size(batch_size)
            .num_epochs(1)
            .gradient_clip(gradient_clip)
            .maybe_training_horizon(training_horizon)
            .maybe_logger(logger)
            .build()
            .map_err(A2CConfigurationError::from_ppo)?;
        Ok(Self { inner })
    }
}

impl<'a, N, OS, AS, GE, I, const L: usize, const A: usize>
    A2CAgent<'a, PPOModelGroup<N, OS::Batch, N::Latent, Tensor<L>>, OS, AS, GE, I, A>
where
    N: PPONetwork<OS::Batch, L>,
    OS: ObservationSpace,
    AS: ActionMap<L, A>,
    AS::Error: std::fmt::Debug,
    Tensor<L>: NextRank,
    GE: std::fmt::Debug,
{
    /// Replaces the learning-rate schedule with an `f64` or any `ParameterSchedule`, continuing from the current training progress.
    /// Rejects a nonpositive or non-finite rate at the current progress.
    pub fn set_learning_rate(
        &mut self,
        learning_rate: impl ParameterSchedule + Send + Sync + 'static,
    ) -> Result<(), A2CConfigurationError> {
        self.inner
            .set_learning_rate(learning_rate)
            .map_err(A2CConfigurationError::from_ppo)
    }

    /// Maps observation batches `OS::Batch` to rank-A deterministic environment actions, preserving the batch axis.
    /// Inputs must meet the model's dtype and device contract.
    pub fn act_deterministic<'m>(
        &mut self,
        models: N::ActModels<'m>,
        observations: &OS::Batch,
    ) -> Result<AS::Batch, A2CError<N::Error, GE, AS::Error>>
    where
        N: 'm,
    {
        self.inner
            .act_deterministic(models, observations)
            .map_err(A2CError::from_ppo)
    }

    pub fn reset_current_observations(&mut self) {
        self.inner.reset_current_observations();
    }
}

impl<'a, N, OS, AS, GE, I, const L: usize, const A: usize, const BL: usize> Agent<I, A>
    for A2CAgent<'a, PPOModelGroup<N, OS::Batch, N::Latent, Tensor<L>>, OS, AS, GE, I, A>
where
    N: PPONetwork<OS::Batch, L>,
    OS: ObservationSpace,
    AS: ActionMap<L, A> + Clone,
    AS::Error: std::fmt::Debug,
    Tensor<L>: NextRank<Next = Tensor<BL>>,
    GE: std::fmt::Debug,
{
    type Error = A2CError<N::Error, GE, AS::Error>;
    type Env<'e> = dyn MultiGym<I, A, Error = GE, ActionSpace = AS, ObservationSpace = OS> + 'e;
    type ActionSpace = AS;
    type ObservationSpace = OS;
    type ActContext<'c> = ();
    type TrainingActions = PolicySamples<AS, A2CError<N::Error, GE, AS::Error>, L, A>;
    type ActModels<'m>
        = N::ActModels<'m>
    where
        Self: 'm;
    type TrainModels<'m>
        = N::TrainModels<'m>
    where
        Self: 'm;

    /// Selects policy samples `[batch_size, ...policy_shape]` from observation batches `OS::Batch`.
    fn act_for_training<'m>(
        &mut self,
        models: Self::ActModels<'m>,
        observations: &OS::Batch,
        context: &mut Self::ActContext<'_>,
    ) -> Result<Self::TrainingActions, Self::Error>
    where
        Self: 'm,
    {
        Ok(self
            .inner
            .act_for_training(models, observations, context)
            .map_err(A2CError::from_ppo)?
            .with_error(A2CError::SpaceError))
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "a2c.learn",
            target = "modurl::performance",
            skip_all,
            fields(num_timesteps)
        )
    )]
    /// Trains with observation batches `OS::Batch`.
    /// Terminal observations are unbatched items (`<OS::Batch as ObservationBatch>::Item`) preserving kind, dtype, and device.
    fn learn<'m>(
        &mut self,
        models: Self::TrainModels<'m>,
        env: &mut Self::Env<'_>,
        num_timesteps: usize,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        self.inner
            .learn(models, env, num_timesteps)
            .map_err(A2CError::from_ppo)
    }

    /// Stores a caller-collected batch with observation shape `[num_envs, ...observation_shape]`.
    fn learn_from_timesteps<'m>(
        &mut self,
        models: Self::TrainModels<'m>,
        observations: &OS::Batch,
        training_actions: Self::TrainingActions,
        step: MultiGymStepInfo<I, OS::Batch>,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        self.inner
            .learn_from_timesteps(
                models,
                observations,
                training_actions.with_error(PPOError::SpaceError),
                step,
            )
            .map_err(A2CError::from_ppo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::ppo::{
        SeparatePPOConfig, SeparatePPOModels, SharedPPOConfig, SharedPPOModels,
    };
    use crate::parameter_schedule::ParameterSchedule;
    use crate::{
        agents::{ToEnvironmentActions, test_support::FixedEnv},
        distributions::CategoricalDistribution,
        gym::{VectorizedGymError, VectorizedGymWrapper},
        models::{MLP, probabilistic_model::ProbabilisticPolicyModel},
        prelude::A2CConfigurationError,
    };
    use burn::{
        module::{Module, ModuleVisitor, Param},
        optim::{ModuleOptimizer, SgdConfig},
        tensor::{DType, Device},
    };
    use std::sync::{Arc, Mutex};

    type Actor = ProbabilisticPolicyModel<(
        MLP,
        CategoricalDistribution,
        (Tensor<2>, Tensor<2>, Tensor<2>),
    )>;

    fn actor(device: &Device) -> Actor {
        ProbabilisticPolicyModel::new(model(2, device), CategoricalDistribution)
    }

    fn sgd() -> ModuleOptimizer {
        SgdConfig::new().init()
    }

    fn separate_config(learning_rate: f64) -> SeparatePPOConfig<Actor, MLP> {
        SeparatePPOConfig::builder()
            .actor_learning_rate(learning_rate)
            .critic_learning_rate(1e-3)
            .build()
            .unwrap()
    }

    struct SeparateModels {
        actor: Actor,
        critic: MLP,
        actor_optimizer: ModuleOptimizer,
        critic_optimizer: ModuleOptimizer,
    }

    impl SeparateModels {
        fn new(device: &Device) -> Self {
            Self {
                actor: actor(device).train(),
                critic: model(1, device).train(),
                actor_optimizer: sgd(),
                critic_optimizer: sgd(),
            }
        }

        fn train(&mut self) -> SeparatePPOModels<'_, Actor, MLP> {
            SeparatePPOModels::builder()
                .actor(&mut self.actor)
                .actor_optimizer(&mut self.actor_optimizer)
                .critic(&mut self.critic)
                .critic_optimizer(&mut self.critic_optimizer)
                .build()
        }
    }

    #[derive(Default)]
    struct RecordingLogger {
        updates: usize,
        collections: usize,
        advantages: Vec<f32>,
    }

    impl A2CLogger for RecordingLogger {
        fn log(&mut self, entry: &A2CLogEntry) {
            self.updates += 1;
            assert_eq!(entry.epoch, 0);
            assert_eq!(entry.advantages.dims(), [2, 1]);
            self.advantages = entry.advantages.to_data().try_to_vec().unwrap();
        }

        fn log_collection(&mut self, _entry: &A2CCollectionLogEntry) {
            self.collections += 1;
        }
    }

    fn model(output: usize, device: &Device) -> MLP {
        MLP::builder()
            .input_size(4)
            .output_size(output)
            .hidden_layer_sizes(vec![2])
            .options((device, DType::F32))
            .build()
            .unwrap()
    }

    #[test]
    fn configuration_errors_are_a2c_specific() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let mut env = VectorizedGymWrapper::new(vec![
            FixedEnv::new(device.clone()),
            FixedEnv::new(device.clone()),
        ])
        .unwrap();
        assert!(matches!(
            SeparatePPOConfig::<Actor, MLP>::builder()
                .actor_learning_rate(f64::NAN)
                .critic_learning_rate(1e-3)
                .build(),
            Err(PPOConfigurationError::InvalidLearningRate)
        ));

        let build_agent = |batch_size| {
            A2CAgent::<_, _, _, VectorizedGymError<std::convert::Infallible>>::builder()
                .action_space(env.action_space())
                .observation_space(env.observation_space())
                .network_config(separate_config(1e-3))
                .batch_size(batch_size)
                .build()
        };
        assert!(matches!(
            build_agent(0),
            Err(A2CConfigurationError::ZeroBatchSize)
        ));

        let mut agent = build_agent(3).unwrap();
        assert_eq!(
            agent.set_learning_rate(0.0),
            Err(A2CConfigurationError::InvalidLearningRate)
        );
        let mut models = SeparateModels::new(&device);
        assert!(matches!(
            agent.learn(models.train(), &mut env, 1),
            Err(A2CError::ConfigurationError(
                A2CConfigurationError::BatchNotDivisibleByEnvironmentCount
            ))
        ));
    }

    #[test]
    fn public_agent_runs_one_full_rollout_update_and_forwards_actions() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let mut env = VectorizedGymWrapper::new(vec![
            FixedEnv::new(device.clone()),
            FixedEnv::new(device.clone()),
        ])
        .unwrap();
        let mut models = SeparateModels::new(&device);
        let mut logger = RecordingLogger::default();
        let mut agent =
            A2CAgent::<_, _, _, VectorizedGymError<std::convert::Infallible>>::builder()
                .action_space(env.action_space())
                .observation_space(env.observation_space())
                .network_config(separate_config(1e-3))
                .batch_size(2)
                .training_horizon(4)
                .logger(&mut logger)
                .build()
                .unwrap();
        let mut saved = ScheduleProgress::new(Some(8)).unwrap();
        saved.set_elapsed_steps(2);
        agent.set_schedule_progress(saved);
        assert_eq!(agent.schedule_progress(), saved);
        agent.learn(models.train(), &mut env, 2).unwrap();
        assert_eq!(agent.schedule_progress().get_elapsed_fraction(), 0.5);
        let observations = Tensor::zeros([2, 4], (&device, DType::F32));
        assert_eq!(
            agent
                .act(&models.actor, &observations, &mut ())
                .unwrap()
                .dims(),
            [2, 1]
        );
        assert_eq!(
            agent
                .act_deterministic(&models.actor, &observations)
                .unwrap()
                .dims(),
            [2, 1]
        );
        agent.set_learning_rate(0.25).unwrap();
        agent.reset_current_observations();
        assert_eq!(logger.updates, 1);
        assert_eq!(logger.collections, 1);
        assert!(logger.advantages.iter().any(|value| value.abs() > 1e-6));
    }

    #[test]
    fn invalid_gradient_clip_fails_when_training() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let mut env = VectorizedGymWrapper::from(FixedEnv::new(device.clone()));
        let mut models = SeparateModels::new(&device);
        let mut agent = A2CAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .network_config(separate_config(1e-3))
            .batch_size(2)
            .gradient_clip(-1.0)
            .build()
            .unwrap();
        assert!(matches!(
            agent.learn(models.train(), &mut env, 2),
            Err(A2CError::NetworkError(
                crate::agents::ppo::PPONetworkError::ClipGradients(
                    crate::ClipGradientsError::InvalidMaxNorm
                )
            ))
        ));
    }

    #[test]
    fn shared_configuration_runs_one_full_rollout_update() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let mut env = VectorizedGymWrapper::new(vec![
            FixedEnv::new(device.clone()),
            FixedEnv::new(device.clone()),
        ])
        .unwrap();
        let mut shared = model(4, &device);
        let mut actor_head = actor(&device);
        let mut critic_head = model(1, &device);
        let mut optimizer = sgd();
        let mut logger = RecordingLogger::default();
        let mut agent = A2CAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .network_config(
                SharedPPOConfig::<MLP, Actor, MLP>::builder()
                    .learning_rate(1e-3)
                    .build()
                    .unwrap(),
            )
            .batch_size(2)
            .training_horizon(4)
            .logger(&mut logger)
            .build()
            .unwrap();
        let before = critic_head.clone();
        agent
            .learn(
                SharedPPOModels::builder()
                    .shared(&mut shared)
                    .actor(&mut actor_head)
                    .critic(&mut critic_head)
                    .optimizer(&mut optimizer)
                    .build(),
                &mut env,
                2,
            )
            .unwrap();
        let mut before_parameters = Parameters(Vec::new());
        before.visit(&mut before_parameters);
        let mut after_parameters = Parameters(Vec::new());
        critic_head.visit(&mut after_parameters);
        assert_ne!(before_parameters.0, after_parameters.0);
        assert_eq!(logger.updates, 1);
        assert_eq!(logger.collections, 1);
    }

    #[test]
    fn network_configs_forward_custom_schedules_to_ppo() {
        struct RecordingSchedule {
            progress: Arc<Mutex<Vec<f64>>>,
        }

        impl ParameterSchedule for RecordingSchedule {
            fn value(&self, progress: f64) -> f64 {
                self.progress.lock().unwrap().push(progress);
                1e-3 * (1.0 - progress)
            }
        }

        let shared_progress = Arc::new(Mutex::new(Vec::new()));
        let actor_progress = Arc::new(Mutex::new(Vec::new()));
        let critic_progress = Arc::new(Mutex::new(Vec::new()));
        let mut shared = SharedPPOConfig::<MLP, Actor, MLP>::builder()
            .learning_rate(RecordingSchedule {
                progress: shared_progress.clone(),
            })
            .build()
            .unwrap();
        let mut separate = SeparatePPOConfig::<Actor, MLP>::builder()
            .actor_learning_rate(RecordingSchedule {
                progress: actor_progress.clone(),
            })
            .critic_learning_rate(RecordingSchedule {
                progress: critic_progress.clone(),
            })
            .build()
            .unwrap();
        let mut progress = crate::parameter_schedule::ScheduleProgress::new(Some(8)).unwrap();
        progress.advance_steps(2);
        PPONetwork::<Tensor<2>, 2>::update_learning_rates(&mut shared, &progress);
        PPONetwork::<Tensor<2>, 2>::update_learning_rates(&mut separate, &progress);
        assert_eq!(*shared_progress.lock().unwrap(), [0.0, 0.25]);
        assert_eq!(*actor_progress.lock().unwrap(), [0.0, 0.25]);
        assert_eq!(*critic_progress.lock().unwrap(), [0.0, 0.25]);
    }

    #[test]
    fn caller_collected_rollout_rejects_environment_count_changes() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let mut env = VectorizedGymWrapper::new(vec![
            FixedEnv::new(device.clone()),
            FixedEnv::new(device.clone()),
        ])
        .unwrap();
        let mut models = SeparateModels::new(&device);
        let mut agent =
            A2CAgent::<_, _, _, VectorizedGymError<std::convert::Infallible>>::builder()
                .action_space(env.action_space())
                .observation_space(env.observation_space())
                .network_config(separate_config(1e-3))
                .batch_size(4)
                .training_horizon(8)
                .build()
                .unwrap();

        let observations = env.reset().unwrap();
        let actions = agent
            .act_for_training(&models.actor, &observations, &mut ())
            .unwrap();
        let bad_step = env.step(actions.to_environment_actions().unwrap()).unwrap();
        let bad_actions = PolicySamples::new(
            Tensor::zeros([1, 1], &device),
            env.action_space(),
            A2CError::SpaceError,
        );
        assert!(matches!(
            agent.learn_from_timesteps(models.train(), &observations, bad_actions, bad_step),
            Err(A2CError::BatchLengthMismatch {
                field: "training actions",
                expected: 2,
                actual: 1,
            })
        ));

        let observations = env.reset().unwrap();
        let actions = agent
            .act_for_training(&models.actor, &observations, &mut ())
            .unwrap();
        let step = env.step(actions.to_environment_actions().unwrap()).unwrap();
        let next_observations = step.observations.clone();
        agent
            .learn_from_timesteps(models.train(), &observations, actions, step)
            .unwrap();

        let mut single_env = VectorizedGymWrapper::from(FixedEnv::new(device.clone()));
        let single_observations = single_env.reset().unwrap();
        let single_actions = agent
            .act_for_training(&models.actor, &single_observations, &mut ())
            .unwrap();
        let single_step = single_env
            .step(single_actions.to_environment_actions().unwrap())
            .unwrap();
        assert!(matches!(
            agent.learn_from_timesteps(
                models.train(),
                &single_observations,
                single_actions,
                single_step
            ),
            Err(A2CError::BatchLengthMismatch {
                field: "environment count",
                expected: 2,
                actual: 1,
            })
        ));

        let actions = agent
            .act_for_training(&models.actor, &next_observations, &mut ())
            .unwrap();
        let step = env.step(actions.to_environment_actions().unwrap()).unwrap();
        agent
            .learn_from_timesteps(models.train(), &next_observations, actions, step)
            .unwrap();
    }

    struct Parameters(Vec<f32>);

    impl ModuleVisitor for Parameters {
        /// Visits parameter values while preserving their tensor shape.
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0
                .extend(param.val().into_data().try_to_vec::<f32>().unwrap());
        }
    }

    #[test]
    fn caller_collected_rollout_matches_learn() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let build_env = || {
            VectorizedGymWrapper::new(vec![
                FixedEnv::new(device.clone()),
                FixedEnv::new(device.clone()),
            ])
            .unwrap()
        };
        let build_agent = |action_space, observation_space| {
            A2CAgent::<_, _, _, VectorizedGymError<std::convert::Infallible>>::builder()
                .action_space(action_space)
                .observation_space(observation_space)
                .network_config(separate_config(1e-3))
                .batch_size(4)
                .training_horizon(8)
                .build()
                .unwrap()
        };

        device.seed(153);
        let mut learned_env = build_env();
        let mut learned_models = SeparateModels::new(&device);
        let mut learned_agent =
            build_agent(learned_env.action_space(), learned_env.observation_space());
        learned_agent
            .learn(learned_models.train(), &mut learned_env, 4)
            .unwrap();

        device.seed(153);
        let mut caller_env = build_env();
        let mut caller_models = SeparateModels::new(&device);
        let mut caller_agent =
            build_agent(caller_env.action_space(), caller_env.observation_space());
        let mut observations = caller_env.reset().unwrap();
        for _ in 0..2 {
            let actions = caller_agent
                .act_for_training(&caller_models.actor, &observations, &mut ())
                .unwrap();
            let step = caller_env
                .step(actions.to_environment_actions().unwrap())
                .unwrap();
            let next_observations = step.observations.clone();
            caller_agent
                .learn_from_timesteps(caller_models.train(), &observations, actions, step)
                .unwrap();
            observations = next_observations;
        }

        let mut learned_parameters = Parameters(Vec::new());
        learned_models.actor.visit(&mut learned_parameters);
        learned_models.critic.visit(&mut learned_parameters);
        let mut caller_parameters = Parameters(Vec::new());
        caller_models.actor.visit(&mut caller_parameters);
        caller_models.critic.visit(&mut caller_parameters);
        assert_eq!(learned_parameters.0, caller_parameters.0);
    }
}
