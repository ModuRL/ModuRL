//! Advantage Actor-Critic implemented as a constrained PPO configuration.
//!
//! A2C disables policy and value clipping, uses one optimization epoch,
//! and trains on the complete rollout as one minibatch.

use super::{
    Agent,
    ppo::{
        PPOAgent, PPOConfigurationError, PPOError, PPOModelGroup, PPOModelTypes, PPONetwork,
        PolicySamples, SeparatePPONetwork, SharedPPONetwork,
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
use burn::{
    module::Module,
    optim::ModuleOptimizer,
    tensor::{DType, Tensor, TensorReadError},
};
use std::sync::Arc;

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

/// Owns a shared model and separate actor and critic heads for A2C.
pub struct SharedA2CNetwork<T: Module, A: Module, C: Module> {
    inner: SharedPPONetwork<T, A, C>,
}

#[bon]
impl<T: Module, A: Module, C: Module> SharedA2CNetwork<T, A, C> {
    /// Owns the models and optimizer. Model shapes, dtype, and device must meet the PPO network contract.
    /// Rejects nonpositive or non-finite learning rates. Learning-rate schedules must implement `Send + Sync`.
    #[builder]
    pub fn new(
        #[builder(into)] optimizer: ModuleOptimizer,
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        shared_network: T,
        critic_head: C,
        actor_head: A,
    ) -> Result<Self, A2CConfigurationError> {
        Ok(Self {
            inner: SharedPPONetwork::builder()
                .optimizer(optimizer)
                .learning_rate(move |progress| learning_rate.value(progress))
                .shared_network(shared_network)
                .critic_head(critic_head)
                .actor_head(actor_head)
                .build()
                .map_err(A2CConfigurationError::from_ppo)?,
        })
    }
}

/// Owns separate actor and critic models for A2C.
pub struct SeparateA2CNetwork<A: Module, C: Module> {
    inner: SeparatePPONetwork<A, C>,
}

#[bon]
impl<A: Module, C: Module> SeparateA2CNetwork<A, C> {
    /// Owns the models and optimizers. Models must meet the separate PPO network contract.
    /// Rejects nonpositive or non-finite learning rates. Learning-rate schedules must implement `Send + Sync`.
    #[builder]
    pub fn new(
        #[builder(into)] actor_optimizer: ModuleOptimizer,
        #[builder(into)] critic_optimizer: ModuleOptimizer,
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        actor_learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        critic_learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        actor_network: A,
        critic_network: C,
        #[builder(default = false)] combined_loss: bool,
    ) -> Result<Self, A2CConfigurationError> {
        Ok(Self {
            inner: SeparatePPONetwork::builder()
                .actor_optimizer(actor_optimizer)
                .critic_optimizer(critic_optimizer)
                .actor_learning_rate(move |progress| actor_learning_rate.value(progress))
                .critic_learning_rate(move |progress| critic_learning_rate.value(progress))
                .actor_network(actor_network)
                .critic_network(critic_network)
                .combined_loss(combined_loss)
                .build()
                .map_err(A2CConfigurationError::from_ppo)?,
        })
    }
}

/// Contains an owned A2C network configuration.
pub struct A2CNetworkInfo<N> {
    inner: N,
}

impl<T: Module, A: Module, C: Module> A2CNetworkInfo<SharedPPONetwork<T, A, C>> {
    pub fn shared(network: SharedA2CNetwork<T, A, C>) -> Self {
        Self {
            inner: network.inner,
        }
    }
}

impl<A: Module, C: Module> A2CNetworkInfo<SeparatePPONetwork<A, C>> {
    pub fn separate(network: SeparateA2CNetwork<A, C>) -> Self {
        Self {
            inner: network.inner,
        }
    }
}

impl<T: Module, A: Module, C: Module> From<SharedA2CNetwork<T, A, C>>
    for A2CNetworkInfo<SharedPPONetwork<T, A, C>>
{
    fn from(network: SharedA2CNetwork<T, A, C>) -> Self {
        Self::shared(network)
    }
}

impl<A: Module, C: Module> From<SeparateA2CNetwork<A, C>>
    for A2CNetworkInfo<SeparatePPONetwork<A, C>>
{
    fn from(network: SeparateA2CNetwork<A, C>) -> Self {
        Self::separate(network)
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
    /// Models must share a device. Critic outputs must use the environment reward dtype.
    /// Batch size must be divisible by the environment count.
    #[builder]
    pub fn new<N, const L: usize>(
        action_space: AS,
        observation_space: OS,
        network_info: A2CNetworkInfo<N>,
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
            .network_info(network_info.inner)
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
    pub fn act_deterministic(
        &mut self,
        observations: &OS::Batch,
    ) -> Result<AS::Batch, A2CError<N::Error, GE, AS::Error>> {
        self.inner
            .act_deterministic(observations)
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

    /// Selects policy samples `[batch_size, ...policy_shape]` from observation batches `OS::Batch`.
    fn act_for_training(
        &mut self,
        observations: &OS::Batch,
        context: &mut Self::ActContext<'_>,
    ) -> Result<Self::TrainingActions, Self::Error> {
        Ok(self
            .inner
            .act_for_training(observations, context)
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
    fn learn(&mut self, env: &mut Self::Env<'_>, num_timesteps: usize) -> Result<(), Self::Error> {
        self.inner
            .learn(env, num_timesteps)
            .map_err(A2CError::from_ppo)
    }

    /// Stores a caller-collected batch with observation shape `[num_envs, ...observation_shape]`.
    fn learn_from_timesteps(
        &mut self,
        observations: &OS::Batch,
        training_actions: Self::TrainingActions,
        step: MultiGymStepInfo<I, OS::Batch>,
    ) -> Result<(), Self::Error> {
        self.inner
            .learn_from_timesteps(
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
    use crate::{
        agents::{ToEnvironmentActions, test_support::FixedEnv},
        distributions::CategoricalDistribution,
        gym::{VectorizedGymError, VectorizedGymWrapper},
        models::{MLP, probabilistic_model::ProbabilisticPolicyModel},
        prelude::A2CConfigurationError,
    };
    use burn::{
        module::{Module, ModuleVisitor, Param},
        optim::SgdConfig,
        tensor::{DType, Device},
    };
    use std::sync::Mutex;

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
        let build_network = |learning_rate| {
            SeparateA2CNetwork::builder()
                .actor_network(ProbabilisticPolicyModel::new(
                    model(2, &device),
                    CategoricalDistribution,
                ))
                .critic_network(model(1, &device))
                .actor_optimizer(SgdConfig::new().init())
                .critic_optimizer(SgdConfig::new().init())
                .actor_learning_rate(learning_rate)
                .critic_learning_rate(1e-3)
                .build()
        };
        assert!(matches!(
            build_network(f64::NAN),
            Err(A2CConfigurationError::InvalidLearningRate)
        ));

        let build_agent = |batch_size| {
            A2CAgent::<_, _, _, VectorizedGymError<std::convert::Infallible>>::builder()
                .action_space(env.action_space())
                .observation_space(env.observation_space())
                .network_info(build_network(1e-3).unwrap().into())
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
        assert!(matches!(
            agent.learn(&mut env, 1),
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
        let network = SeparateA2CNetwork::builder()
            .actor_network(ProbabilisticPolicyModel::new(
                model(2, &device),
                CategoricalDistribution,
            ))
            .critic_network(model(1, &device))
            .actor_optimizer(SgdConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
            .actor_learning_rate(1e-3)
            .critic_learning_rate(1e-3)
            .build()
            .unwrap();
        let mut logger = RecordingLogger::default();
        let mut agent =
            A2CAgent::<_, _, _, VectorizedGymError<std::convert::Infallible>>::builder()
                .action_space(env.action_space())
                .observation_space(env.observation_space())
                .network_info(network.into())
                .batch_size(2)
                .training_horizon(4)
                .logger(&mut logger)
                .build()
                .unwrap();
        let mut saved = ScheduleProgress::new(Some(8)).unwrap();
        saved.set_elapsed_steps(2);
        agent.set_schedule_progress(saved);
        assert_eq!(agent.schedule_progress(), saved);
        agent.learn(&mut env, 2).unwrap();
        assert_eq!(agent.schedule_progress().get_elapsed_fraction(), 0.5);
        let observations = Tensor::zeros([2, 4], (&device, DType::F32));
        assert_eq!(agent.act(&observations, &mut ()).unwrap().dims(), [2, 1]);
        assert_eq!(
            agent.act_deterministic(&observations).unwrap().dims(),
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
        let network = SeparateA2CNetwork::builder()
            .actor_network(ProbabilisticPolicyModel::new(
                model(2, &device),
                CategoricalDistribution,
            ))
            .critic_network(model(1, &device))
            .actor_optimizer(SgdConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
            .actor_learning_rate(1e-3)
            .critic_learning_rate(1e-3)
            .build()
            .unwrap();
        let mut agent = A2CAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .network_info(network.into())
            .batch_size(2)
            .gradient_clip(-1.0)
            .build()
            .unwrap();
        assert!(matches!(
            agent.learn(&mut env, 2),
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
        let network = SharedA2CNetwork::builder()
            .shared_network(model(4, &device))
            .actor_head(ProbabilisticPolicyModel::new(
                model(2, &device),
                CategoricalDistribution,
            ))
            .critic_head(model(1, &device))
            .optimizer(SgdConfig::new().init())
            .learning_rate(1e-3)
            .build()
            .unwrap();
        let mut logger = RecordingLogger::default();
        let mut agent = A2CAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .network_info(A2CNetworkInfo::shared(network))
            .batch_size(2)
            .training_horizon(4)
            .logger(&mut logger)
            .build()
            .unwrap();
        agent.learn(&mut env, 2).unwrap();
        assert_eq!(logger.updates, 1);
        assert_eq!(logger.collections, 1);
    }

    #[test]
    fn network_builders_forward_custom_schedules_to_ppo() {
        struct RecordingSchedule {
            progress: Arc<Mutex<Vec<f64>>>,
        }

        impl ParameterSchedule for RecordingSchedule {
            fn value(&self, progress: f64) -> f64 {
                self.progress.lock().unwrap().push(progress);
                1e-3 * (1.0 - progress)
            }
        }

        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let shared_progress = Arc::new(Mutex::new(Vec::new()));
        let actor_progress = Arc::new(Mutex::new(Vec::new()));
        let critic_progress = Arc::new(Mutex::new(Vec::new()));
        let mut shared = SharedA2CNetwork::builder()
            .shared_network(model(4, &device))
            .actor_head(ProbabilisticPolicyModel::new(
                model(2, &device),
                CategoricalDistribution,
            ))
            .critic_head(model(1, &device))
            .optimizer(SgdConfig::new().init())
            .learning_rate(RecordingSchedule {
                progress: shared_progress.clone(),
            })
            .build()
            .unwrap();
        let mut separate = SeparateA2CNetwork::builder()
            .actor_network(ProbabilisticPolicyModel::new(
                model(2, &device),
                CategoricalDistribution,
            ))
            .critic_network(model(1, &device))
            .actor_optimizer(SgdConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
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
        PPONetwork::<Tensor<2>, 2>::update_learning_rates(&mut shared.inner, &progress);
        PPONetwork::<Tensor<2>, 2>::update_learning_rates(&mut separate.inner, &progress);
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
        let network = SeparateA2CNetwork::builder()
            .actor_network(ProbabilisticPolicyModel::new(
                model(2, &device),
                CategoricalDistribution,
            ))
            .critic_network(model(1, &device))
            .actor_optimizer(SgdConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
            .actor_learning_rate(1e-3)
            .critic_learning_rate(1e-3)
            .build()
            .unwrap();
        let mut agent =
            A2CAgent::<_, _, _, VectorizedGymError<std::convert::Infallible>>::builder()
                .action_space(env.action_space())
                .observation_space(env.observation_space())
                .network_info(network.into())
                .batch_size(4)
                .training_horizon(8)
                .build()
                .unwrap();

        let observations = env.reset().unwrap();
        let actions = agent.act_for_training(&observations, &mut ()).unwrap();
        let bad_step = env.step(actions.to_environment_actions().unwrap()).unwrap();
        let bad_actions = PolicySamples::new(
            Tensor::zeros([1, 1], &device),
            env.action_space(),
            A2CError::SpaceError,
        );
        assert!(matches!(
            agent.learn_from_timesteps(&observations, bad_actions, bad_step),
            Err(A2CError::BatchLengthMismatch {
                field: "training actions",
                expected: 2,
                actual: 1,
            })
        ));

        let observations = env.reset().unwrap();
        let actions = agent.act_for_training(&observations, &mut ()).unwrap();
        let step = env.step(actions.to_environment_actions().unwrap()).unwrap();
        let next_observations = step.observations.clone();
        agent
            .learn_from_timesteps(&observations, actions, step)
            .unwrap();

        let mut single_env = VectorizedGymWrapper::from(FixedEnv::new(device.clone()));
        let single_observations = single_env.reset().unwrap();
        let single_actions = agent
            .act_for_training(&single_observations, &mut ())
            .unwrap();
        let single_step = single_env
            .step(single_actions.to_environment_actions().unwrap())
            .unwrap();
        assert!(matches!(
            agent.learn_from_timesteps(&single_observations, single_actions, single_step),
            Err(A2CError::BatchLengthMismatch {
                field: "environment count",
                expected: 2,
                actual: 1,
            })
        ));

        let actions = agent.act_for_training(&next_observations, &mut ()).unwrap();
        let step = env.step(actions.to_environment_actions().unwrap()).unwrap();
        agent
            .learn_from_timesteps(&next_observations, actions, step)
            .unwrap();
    }

    #[test]
    fn caller_collected_rollout_matches_learn() {
        struct Parameters(Vec<f32>);

        impl ModuleVisitor for Parameters {
            /// Visits parameter values while preserving their tensor shape.
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0
                    .extend(param.val().into_data().try_to_vec::<f32>().unwrap());
            }
        }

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
            let network = SeparateA2CNetwork::builder()
                .actor_network(ProbabilisticPolicyModel::new(
                    model(2, &device),
                    CategoricalDistribution,
                ))
                .critic_network(model(1, &device))
                .actor_optimizer(SgdConfig::new().init())
                .critic_optimizer(SgdConfig::new().init())
                .actor_learning_rate(1e-3)
                .critic_learning_rate(1e-3)
                .build()
                .unwrap();
            A2CAgent::<_, _, _, VectorizedGymError<std::convert::Infallible>>::builder()
                .action_space(action_space)
                .observation_space(observation_space)
                .network_info(network.into())
                .batch_size(4)
                .training_horizon(8)
                .build()
                .unwrap()
        };

        device.seed(153);
        let mut learned_env = build_env();
        let mut learned_agent =
            build_agent(learned_env.action_space(), learned_env.observation_space());
        learned_agent.learn(&mut learned_env, 4).unwrap();

        device.seed(153);
        let mut caller_env = build_env();
        let mut caller_agent =
            build_agent(caller_env.action_space(), caller_env.observation_space());
        let mut observations = caller_env.reset().unwrap();
        for _ in 0..2 {
            let actions = caller_agent
                .act_for_training(&observations, &mut ())
                .unwrap();
            let step = caller_env
                .step(actions.to_environment_actions().unwrap())
                .unwrap();
            let next_observations = step.observations.clone();
            caller_agent
                .learn_from_timesteps(&observations, actions, step)
                .unwrap();
            observations = next_observations;
        }

        let learned_network = learned_agent.inner.network();
        let mut learned_parameters = Parameters(Vec::new());
        learned_network.visit(&mut learned_parameters);
        let learned_latent = learned_network
            .forward_observations(Tensor::zeros([2, 4], &device))
            .unwrap();
        let learned_snapshot = (
            learned_network
                .forward_values(learned_latent.clone())
                .unwrap()
                .into_data(),
            learned_network.mode(learned_latent).unwrap().into_data(),
        );
        let caller_network = caller_agent.inner.network();
        let caller_latent = caller_network
            .forward_observations(Tensor::zeros([2, 4], &device))
            .unwrap();
        let caller_snapshot = (
            caller_network
                .forward_values(caller_latent.clone())
                .unwrap()
                .into_data(),
            caller_network.mode(caller_latent).unwrap().into_data(),
        );
        assert_eq!(learned_snapshot, caller_snapshot);

        let mut caller_parameters = Parameters(Vec::new());
        caller_network.visit(&mut caller_parameters);
        assert_eq!(learned_parameters.0, caller_parameters.0);
    }
}
