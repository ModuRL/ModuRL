use crate::tensor_rank::TensorBatchTypes;
mod network;

pub use network::*;

#[cfg(test)]
mod tests;

use bon::bon;
use burn::module::Module;
use burn::tensor::{DType, Device, Int, Tensor, TensorData, TensorReadError};
use std::{marker::PhantomData, sync::Arc};

use crate::{
    advantage_estimation::{AdvantageEstimator, GAE},
    buffers::experience::{self, Experience, ExperienceBatchError},
    gym::{MultiGym, MultiGymStepInfo},
    objectives::clipped_value_loss,
    observation_batch::{ObservationBatch, ObservationBatchError},
    parameter_schedule::{
        ConstantSchedule, ParameterSchedule, ScheduleProgress, ScheduleProgressError,
    },
    sampling::{SamplingError, shuffle_with_device_rng},
    spaces::{ActionMap, ActionSpace, ObservationSpace},
    tensor_operations::{clamp_with_boundary_gradients, normalize_tensor},
    tensor_rank::NextRank,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PPOConfigurationError {
    #[error("batch size must be nonzero")]
    ZeroBatchSize,
    #[error("minibatch size must be nonzero")]
    ZeroMiniBatchSize,
    #[error("the number of optimization epochs must be nonzero")]
    ZeroEpochs,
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

#[derive(Debug, thiserror::Error)]
pub enum PPOError<AE, GE, SE>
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
    #[error("reading PPO tensor data failed: {0}")]
    TensorError(#[from] TensorReadError),
    #[error("rollout batching failed: {0}")]
    ExperienceBatch(#[from] ExperienceBatchError),
    #[error("observation batching failed: {0}")]
    ObservationBatch(#[from] ObservationBatchError),
    #[error("minibatch sampling failed: {0}")]
    Sampling(#[from] SamplingError),
    #[error("space operation failed: {0}")]
    SpaceError(#[source] SE),
    #[error("invalid PPO configuration: {0}")]
    ConfigurationError(#[source] PPOConfigurationError),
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

impl<AE, GE, SE> From<PPOConfigurationError> for PPOError<AE, GE, SE>
where
    AE: std::fmt::Debug,
    GE: std::fmt::Debug,
    SE: std::fmt::Debug,
{
    fn from(error: PPOConfigurationError) -> Self {
        Self::ConfigurationError(error)
    }
}

use super::{Agent, ToEnvironmentActions};

/// Policy samples shaped `[num_envs, ...policy_shape]` with their action-space mapping.
pub struct PolicySamples<AS: ActionSpace<A>, E, const L: usize, const A: usize> {
    neurons: Tensor<L>,
    space: AS,
    map_error: fn(AS::Error) -> E,
}

impl<AS: ActionSpace<A>, E, const L: usize, const A: usize> PolicySamples<AS, E, L, A> {
    /// Wraps policy samples shaped `[num_envs, ...policy_shape]`.
    pub(crate) fn new(neurons: Tensor<L>, space: AS, map_error: fn(AS::Error) -> E) -> Self {
        Self {
            neurons,
            space,
            map_error,
        }
    }

    /// Returns policy samples shaped `[num_envs, ...policy_shape]`.
    pub fn neurons(&self) -> &Tensor<L> {
        &self.neurons
    }

    pub(crate) fn with_error<F>(self, map_error: fn(AS::Error) -> F) -> PolicySamples<AS, F, L, A> {
        PolicySamples {
            neurons: self.neurons,
            space: self.space,
            map_error,
        }
    }
}

impl<AS: ActionSpace<A>, E, const L: usize, const A: usize> Clone for PolicySamples<AS, E, L, A>
where
    AS: Clone,
{
    fn clone(&self) -> Self {
        Self {
            neurons: self.neurons.clone(),
            space: self.space.clone(),
            map_error: self.map_error,
        }
    }
}

impl<AS: ActionSpace<A>, E, const L: usize, const A: usize> std::fmt::Debug
    for PolicySamples<AS, E, L, A>
where
    AS: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PolicySamples")
            .field("neurons", &self.neurons)
            .field("space", &self.space)
            .finish()
    }
}

impl<AS, E, const L: usize, const A: usize> ToEnvironmentActions for PolicySamples<AS, E, L, A>
where
    AS: ActionMap<L, A>,
{
    type Actions = <AS as TensorBatchTypes>::Batch;
    type Error = E;

    fn to_environment_actions(&self) -> Result<Self::Actions, Self::Error> {
        self.space
            .tensor_from_neurons(self.neurons.clone())
            .map_err(self.map_error)
    }
}

#[derive(Debug, Clone)]
struct PPOPreparedExperience {
    advantages: Tensor<2>,
    returns: Tensor<2>,
    /// V(s) under the rollout-collection network, for PPO2-style value-loss clipping.
    old_values: Option<Tensor<2>>,
}

#[derive(Debug, Clone)]
struct PPOExperience<O: ObservationBatch = Tensor<2>, A: NextRank = Tensor<2>> {
    observations: O,
    next_observations: O,
    actions: A,
    rewards: Tensor<2>,
    training_rewards: Tensor<2>,
    next_terminated: Vec<bool>,
    next_truncated: Vec<bool>,
    log_probs: Tensor<2>,
    values: Tensor<2>,
    prepared: Option<PPOPreparedExperience>,
}

struct PPOCollectionAction<AS: TensorBatchTypes, const L: usize> {
    policy_actions: Tensor<L>,
    environment_actions: AS::Batch,
    log_probs: Tensor<2>,
    values: Tensor<2>,
}

struct PPOPreparedRolloutBatch {
    advantages: Tensor<3>,
    returns: Tensor<3>,
    old_values: Option<Tensor<3>>,
}

struct PPORolloutBatch<O: ObservationBatch, A: NextRank> {
    observations: O,
    actions: A::Next,
    rewards: Tensor<3>,
    log_probs: Tensor<3>,
    prepared: Option<PPOPreparedRolloutBatch>,
}

#[derive(Debug, thiserror::Error)]
enum PPORolloutBatchError {
    #[error(transparent)]
    Experience(#[from] ExperienceBatchError),
    #[error(transparent)]
    Observation(#[from] ObservationBatchError),
}

impl<AE, GE, SE> From<PPORolloutBatchError> for PPOError<AE, GE, SE>
where
    AE: std::fmt::Debug,
    GE: std::fmt::Debug,
    SE: std::fmt::Debug,
{
    fn from(error: PPORolloutBatchError) -> Self {
        match error {
            PPORolloutBatchError::Experience(error) => Self::ExperienceBatch(error),
            PPORolloutBatchError::Observation(error) => Self::ObservationBatch(error),
        }
    }
}

impl PPOPreparedRolloutBatch {
    /// Stacks prepared Float statistics `[environment_count, 1]` into `[time, environment_count, 1]`.
    /// Each field must share shape, dtype, and device across time. Retains gradient connections.
    /// Returns `None` if no transition has prepared statistics; mixed preparation violates an internal invariant.
    fn batch<O: ObservationBatch, A: NextRank>(
        experiences: &[PPOExperience<O, A>],
    ) -> Result<Option<Self>, ExperienceBatchError> {
        let prepared = experiences
            .iter()
            .map(|experience| experience.prepared.as_ref())
            .collect::<Option<Vec<_>>>();
        let Some(prepared) = prepared else {
            assert!(
                experiences
                    .iter()
                    .all(|experience| experience.prepared.is_none()),
                "PPO rollout preparation must be all-or-nothing"
            );
            return Ok(None);
        };

        let old_values = prepared
            .iter()
            .map(|prepared| prepared.old_values.clone())
            .collect::<Option<Vec<_>>>();

        Ok(Some(Self {
            advantages: experience::stack_tensor_field(&prepared, |item| item.advantages.clone())?,
            returns: experience::stack_tensor_field(&prepared, |item| item.returns.clone())?,
            old_values: old_values
                .map(|old_values| experience::stack_tensor_field(&old_values, Clone::clone))
                .transpose()?,
        }))
    }
}

#[bon]
impl<O: ObservationBatch, A: NextRank> PPOExperience<O, A> {
    /// Creates one vectorized rollout transition.
    ///
    /// `observations` and `next_observations` are `[env_count, ...observation_shape]`.
    /// `actions` is `[env_count, ...action_shape]`; `rewards`, `log_probs`, and detached collection `values` are `[env_count, 1]`.
    /// `rewards` preserves the environment values for logging.
    /// Training rewards [env_count, 1] include terminal-value corrections for nonterminal truncations and retain the reward dtype.
    /// Observations preserve their native kind and dtype. Other fields preserve their Float dtype and device; collection detaches stored experience.
    /// PPO training data is added internally after rollout collection.
    #[builder]
    fn new(
        observations: O,
        next_observations: O,
        actions: A,
        rewards: Tensor<2>,
        training_rewards: Tensor<2>,
        next_terminated: Vec<bool>,
        next_truncated: Vec<bool>,
        log_probs: Tensor<2>,
        values: Tensor<2>,
    ) -> Self {
        Self {
            observations,
            next_observations,
            actions,
            rewards,
            training_rewards,
            next_terminated,
            next_truncated,
            log_probs,
            values,
            prepared: None,
        }
    }
}

impl<O: ObservationBatch, const A: usize, const BA: usize> experience::Experience
    for PPOExperience<O, Tensor<A>>
where
    Tensor<A>: NextRank<Next = Tensor<BA>>,
{
    type Batch = PPORolloutBatch<O, Tensor<A>>;
    type Error = PPORolloutBatchError;

    /// Concatenates observations into `[time * environment_count, ...item_shape]` and stacks actions and statistics across time.
    /// Training statistics become `[time, environment_count, 1]` without changing environment order.
    /// Each field must share shape, dtype, and device across time. Preserves gradient connections.
    fn batch(experiences: &[Self]) -> Result<Self::Batch, Self::Error> {
        let first = experiences
            .first()
            .ok_or(ExperienceBatchError::EmptyBatch)?;
        let expected_env_count = first.observations.batch_size();
        for (index, item) in experiences.iter().enumerate().skip(1) {
            let actual_env_count = item.observations.batch_size();
            if actual_env_count != expected_env_count {
                return Err(ExperienceBatchError::ShapeMismatch {
                    index,
                    expected: vec![expected_env_count],
                    actual: vec![actual_env_count],
                }
                .into());
            }
        }
        Ok(PPORolloutBatch {
            observations: O::cat(
                experiences
                    .iter()
                    .map(|experience| experience.observations.clone())
                    .collect(),
            )?,
            actions: experience::stack_tensor_field(experiences, |experience| {
                experience.actions.clone()
            })?,
            rewards: experience::stack_tensor_field(experiences, |experience| {
                experience.rewards.clone()
            })?,
            log_probs: experience::stack_tensor_field(experiences, |experience| {
                experience.log_probs.clone()
            })?,
            prepared: PPOPreparedRolloutBatch::batch(experiences)?,
        })
    }
}

struct PPOLoggingInfo<'a, I> {
    logger: &'a mut dyn PPOLogger<I>,
    epoch: usize,
    timestep: usize,
}

impl<'a, I> PPOLoggingInfo<'a, I> {
    fn new(logger: &'a mut dyn PPOLogger<I>) -> Self {
        Self {
            logger,
            epoch: 0,
            timestep: 0,
        }
    }
}

/// Losses, mean entropy, and explained variance use Float `[1]` tensors.
/// Minibatch rewards, returns, advantages, and KL estimates use `[batch_size, 1]`.
/// Rewards retain the environment dtype. Returns, advantages, and explained variance share the environment reward dtype.
/// Policy statistics and actor loss use the policy's output dtype. All tensors use the model device.
pub struct PPOLogEntry {
    pub actor_loss: Tensor<1>,
    pub critic_loss: Tensor<1>,
    pub entropy: Tensor<1>,
    pub kl_divergence: Tensor<2>,
    pub explained_variance: Tensor<1>,
    pub rewards: Tensor<2>,
    pub epoch: usize,
    pub timestep: usize,
    pub returns: Tensor<2>,
    pub advantages: Tensor<2>,
}

/// Raw Float rewards `[environment_count, 1]` and metadata in environment-slot order.
pub struct PPOCollectionLogEntry<I = ()> {
    pub collection_rewards: Tensor<2>,
    pub infos: Vec<I>,
    pub collection_timestep: usize,
    pub completed_episodes: Vec<PPOEpisodeLogEntry>,
}

pub struct PPOEpisodeLogEntry {
    pub environment_index: usize,
    pub episode_return: f32,
    pub episode_length: usize,
    pub terminated: bool,
    pub truncated: bool,
    pub collection_timestep: usize,
}

#[derive(Clone)]
struct PPOEpisodeTracker {
    returns: Vec<f32>,
    lengths: Vec<usize>,
}

impl PPOEpisodeTracker {
    fn new(environment_count: usize) -> Self {
        Self {
            returns: vec![0.0; environment_count],
            lengths: vec![0; environment_count],
        }
    }

    fn environment_count(&self) -> usize {
        self.returns.len()
    }

    fn clear(&mut self) {
        self.returns.clear();
        self.lengths.clear();
    }

    fn record(
        &mut self,
        environment_index: usize,
        reward: f32,
        terminated: bool,
        truncated: bool,
        collection_timestep: usize,
    ) -> Option<PPOEpisodeLogEntry> {
        self.returns[environment_index] += reward;
        self.lengths[environment_index] += 1;
        if !terminated && !truncated {
            return None;
        }

        let entry = PPOEpisodeLogEntry {
            environment_index,
            episode_return: self.returns[environment_index],
            episode_length: self.lengths[environment_index],
            terminated,
            truncated,
            collection_timestep,
        };
        self.returns[environment_index] = 0.0;
        self.lengths[environment_index] = 0;
        Some(entry)
    }
}

pub trait PPOLogger<I = ()> {
    fn log(&mut self, info: &PPOLogEntry);

    /// Opt out of collection telemetry and its device-to-host reward reads.
    fn log_collections(&self) -> bool {
        true
    }

    fn log_collection(&mut self, _info: &PPOCollectionLogEntry<I>) {}
}

#[derive(Clone)]
struct PPOLosses {
    actor_loss: Tensor<1>,
    critic_loss: Tensor<1>,
}

/// Averages every axis of rank-D Float `values` and returns population variance `[1]`.
/// Preserves the floating-point dtype, device, and gradient connections.
fn population_variance<const D: usize>(values: &Tensor<D>) -> Tensor<1> {
    let mean = values.clone().mean().unsqueeze::<D>();
    (values.clone() - mean).square().mean()
}

/// Returns explained variance `[1]` for matching rank-D Float statistics.
/// Inputs use `[sample_count, 1]` or `[time, env_count, 1]`, with matching dtype and device.
/// Averages every axis and retains gradient connections. Constant returns produce NaN.
fn compute_explained_variance<const D: usize>(
    returns: &Tensor<D>,
    rollout_values: &Tensor<D>,
) -> Tensor<1> {
    let return_variance = population_variance(returns);
    let residuals = returns.clone() - rollout_values.clone();
    let residual_variance = population_variance(&residuals);
    let explained_variance = 1.0f64 - residual_variance / return_variance.clone();
    explained_variance.mask_fill(return_variance.equal_elem(0.0), f64::NAN)
}

/// PPO agent that borrows caller-owned Burn models and optimizers per call with explicit action and observation spaces.
/// The model group contains native observation, latent, and policy-action tensor types, each including the batch axis.
pub struct PPOAgent<'a, G: PPOModelTypes, OS, AS, GE, I = (), const A: usize = 2> {
    clipped: bool,
    clip_value_loss: bool,
    gamma: f64,
    advantage_estimator: Box<dyn AdvantageEstimator>,
    clip_range: Box<dyn ParameterSchedule>,
    normalize_advantage: bool,
    normalize_returns: bool,
    vf_coef: f64,
    ent_coef: f64,
    action_space: AS,
    observation_space: OS,
    network_config: G::Network,
    rollout_device: Option<Device>,
    advantage_device: Option<Device>,
    rollout_buffer: Vec<PPOExperience<G::Observation, G::Action>>,
    mini_batch_size: usize,
    num_epochs: usize,
    batch_size: usize,
    schedule_progress: ScheduleProgress,
    logging_info: Option<PPOLoggingInfo<'a, I>>,
    gradient_clip: f64,
    current_observations: Option<G::Observation>,
    episode_tracker: PPOEpisodeTracker,
    _phantom: PhantomData<GE>,
}

impl<G: PPOModelTypes, OS, AS, GE, I, const A: usize> PPOAgent<'_, G, OS, AS, GE, I, A> {
    pub fn get_action_space(&self) -> &AS {
        &self.action_space
    }

    pub fn get_observation_space(&self) -> &OS {
        &self.observation_space
    }

    /// Returns the training horizon and elapsed timesteps for completed rollouts.
    pub fn schedule_progress(&self) -> ScheduleProgress {
        self.schedule_progress
    }

    /// Restores schedule progress without changing any buffered rollout data.
    pub fn set_schedule_progress(&mut self, progress: ScheduleProgress) {
        self.schedule_progress = progress;
    }

    pub fn reset_current_observations(&mut self) {
        self.current_observations = None;
        self.episode_tracker.clear();
    }
}

#[bon]
impl<'a, G: PPOModelTypes, OS, AS, GE, I, const A: usize> PPOAgent<'a, G, OS, AS, GE, I, A> {
    /// Builds PPO for observation batches from `OS` and rank-A environment-action batches.
    /// Preserves observation kind and dtype. Policy actions have rank L.
    /// Models own input conversions and must share a device. Critic outputs must match reward dtype; tensor kinds must agree at compile time.
    /// With `rollout_device`, `learn` uses a validation model on that device and expects the environment to return tensors there.
    /// With `advantage_device`, the advantage estimator runs on that device instead of the collection device.
    #[builder]
    pub fn new<N, const L: usize>(
        action_space: AS,
        observation_space: OS,
        network_config: N,
        #[builder(default = true)] clipped: bool,
        // PPO2/CleanRL-style value-loss clipping. Disabled by default because
        // its usefulness is task- and reward-scale-dependent.
        // research has shown it's often harmful
        #[builder(default = false)] clip_value_loss: bool,
        #[builder(default = 0.99)] gamma: f64,
        #[builder(
            default = Box::new(GAE::new(0.95).unwrap()),
            with = |estimator: impl AdvantageEstimator + 'static| Box::new(estimator)
        )]
        advantage_estimator: Box<dyn AdvantageEstimator>,
        #[builder(
            default = Box::new(ConstantSchedule::new(0.1)),
            with = |schedule: impl ParameterSchedule + 'static| Box::new(schedule)
        )]
        clip_range: Box<dyn ParameterSchedule>,
        #[builder(default = true)] normalize_advantage: bool,
        #[builder(default = false)] normalize_returns: bool,
        #[builder(default = 0.5)] vf_coef: f64,
        #[builder(default = 0.01)] ent_coef: f64,
        #[builder(default = 1024)] batch_size: usize,
        #[builder(default = 128)] mini_batch_size: usize,
        #[builder(default = 4)] num_epochs: usize,
        #[builder(default = 0.5)] gradient_clip: f64,
        training_horizon: Option<usize>,
        rollout_device: Option<Device>,
        advantage_device: Option<Device>,
        logger: Option<&'a mut dyn PPOLogger<I>>,
    ) -> Result<Self, PPOConfigurationError>
    where
        N: PPONetwork<OS::Batch, L, ModelGroup = G>,
        G: PPOModelTypes<Network = N, Observation = OS::Batch, Action = Tensor<L>>,
        OS: ObservationSpace,
        AS: ActionMap<L, A>,
        AS::Error: std::fmt::Debug,
        Tensor<L>: NextRank,
        GE: std::fmt::Debug,
    {
        const {
            assert!(
                A >= 2,
                "environment-action rank requires batch and item axes"
            );
        }
        if batch_size == 0 {
            return Err(PPOConfigurationError::ZeroBatchSize);
        }
        if mini_batch_size == 0 {
            return Err(PPOConfigurationError::ZeroMiniBatchSize);
        }
        if num_epochs == 0 {
            return Err(PPOConfigurationError::ZeroEpochs);
        }
        if training_horizon == Some(0) {
            return Err(PPOConfigurationError::ZeroTrainingHorizon);
        }
        if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
            return Err(PPOConfigurationError::InvalidGamma);
        }
        if !vf_coef.is_finite() || vf_coef < 0.0 {
            return Err(PPOConfigurationError::InvalidValueCoefficient);
        }
        if !ent_coef.is_finite() || ent_coef < 0.0 {
            return Err(PPOConfigurationError::InvalidEntropyCoefficient);
        }

        Ok(Self {
            clipped,
            clip_value_loss,
            gamma,
            advantage_estimator,
            clip_range,
            normalize_advantage,
            normalize_returns,
            vf_coef,
            ent_coef,
            network_config,
            rollout_device,
            advantage_device,
            action_space,
            observation_space,
            rollout_buffer: Vec::new(),
            num_epochs,
            batch_size,
            schedule_progress: ScheduleProgress::new(training_horizon).map_err(
                |ScheduleProgressError::ZeroTrainingHorizon| {
                    PPOConfigurationError::ZeroTrainingHorizon
                },
            )?,
            mini_batch_size,
            logging_info: logger.map(PPOLoggingInfo::new),
            gradient_clip,
            current_observations: None,
            episode_tracker: PPOEpisodeTracker::new(0),
            _phantom: PhantomData,
        })
    }
}

impl<'a, N, OS, AS, GE, I, const L: usize, const A: usize>
    PPOAgent<'a, PPOModelGroup<N, OS::Batch, N::Latent, Tensor<L>>, OS, AS, GE, I, A>
where
    N: PPONetwork<OS::Batch, L>,
    OS: ObservationSpace,
    AS: ActionMap<L, A>,
    AS::Error: std::fmt::Debug,
    Tensor<L>: NextRank,
    GE: std::fmt::Debug,
{
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "ppo.optimize", target = "modurl::performance", skip_all)
    )]
    /// Updates training models from prepared rollout statistics and explained variance `[1]`.
    /// Rollout tensors preserve their native observation kind, reward dtype, and device.
    fn optimize<'m, const BL: usize>(
        &mut self,
        models: &mut N::TrainModels<'m>,
        rollout_explained_variance: Tensor<1>,
    ) -> Result<(), PPOError<N::Error, GE, AS::Error>>
    where
        N: 'm,
        Tensor<L>: NextRank<Next = Tensor<BL>>,
    {
        self.network_config.ensure_train(models);
        let batch = PPOExperience::<OS::Batch, Tensor<L>>::batch(&self.rollout_buffer)?;
        let device = self
            .rollout_device
            .as_ref()
            .and_then(|_| {
                self.network_config
                    .train_model_devices(models)
                    .into_iter()
                    .next()
            })
            .unwrap_or_else(|| batch.observations.device());
        let on_learner = |tensor: Tensor<2>| {
            if tensor.device() == device {
                tensor
            } else {
                tensor.to_device(&device)
            }
        };
        let all_observations =
            if self.rollout_device.is_some() && !batch.observations.is_on_device(&device) {
                batch.observations.to_device(&device)
            } else {
                batch.observations
            };
        let all_actions = batch.actions.flatten::<L>(0, 1);
        let all_actions = if self.rollout_device.is_some() && all_actions.device() != device {
            all_actions.to_device(&device)
        } else {
            all_actions
        };
        let all_log_probs = on_learner(batch.log_probs.flatten::<2>(0, 1));
        let prepared = batch.prepared.ok_or(PPOError::MissingPreparedRollout)?;
        let all_advantages = on_learner(prepared.advantages.flatten::<2>(0, 1));
        let all_returns = on_learner(prepared.returns.flatten::<2>(0, 1));
        let all_rewards = on_learner(batch.rewards.flatten::<2>(0, 1));
        let all_old_values = prepared
            .old_values
            .map(|old_values| on_learner(old_values.flatten::<2>(0, 1)));
        let rollout_explained_variance = if rollout_explained_variance.device() == device {
            rollout_explained_variance
        } else {
            rollout_explained_variance.to_device(&device)
        };

        let total_samples = all_observations.batch_size();
        let clip_range = self.schedule_progress.parameter(&*self.clip_range);

        for epoch in 0..self.num_epochs {
            if let Some(logging_info) = &mut self.logging_info {
                logging_info.epoch = epoch;
            }

            let mut indices: Vec<i64> = (0..total_samples as i64).collect();
            shuffle_with_device_rng(&mut indices, &device)?;
            let indices_tensor = Tensor::<1, Int>::from_data(
                TensorData::new(indices, [total_samples]),
                (&device, DType::I64),
            );

            for start in (0..total_samples).step_by(self.mini_batch_size) {
                let end = (start + self.mini_batch_size).min(total_samples);
                let batch_indices = indices_tensor.clone().slice_dim(0, start..end);

                let batch_observations =
                    ObservationBatch::select(all_observations.clone(), batch_indices.clone())?;
                let batch_actions = all_actions.clone().select(0, batch_indices.clone());
                let batch_log_probs = all_log_probs.clone().select(0, batch_indices.clone());
                let batch_advantages = all_advantages.clone().select(0, batch_indices.clone());
                let batch_returns = all_returns.clone().select(0, batch_indices.clone());
                let batch_rewards = all_rewards.clone().select(0, batch_indices.clone());
                let batch_old_values = all_old_values
                    .as_ref()
                    .map(|old_values| old_values.clone().select(0, batch_indices));

                let ppo_losses = self.compute_loss(
                    models,
                    batch_observations,
                    batch_actions,
                    batch_log_probs.detach(),
                    batch_advantages,
                    batch_returns,
                    batch_rewards,
                    batch_old_values.map(|old_values| old_values.detach()),
                    rollout_explained_variance.clone(),
                    clip_range,
                )?;

                self.backpropagate_loss(models, ppo_losses.clone())?;
                device.flush().map_err(TensorReadError::from)?;
            }
        }

        self.rollout_buffer.clear();
        Ok(())
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "ppo.prepare_rollout",
            target = "modurl::performance",
            level = "trace",
            skip_all
        )
    )]
    /// Returns explained variance `[1]` and prepares detached statistics `[time, env_count, 1]`.
    /// Reuses stored collection values and evaluates only the final next-observation batch without autodiff.
    fn add_advantages_and_returns(
        &mut self,
        valid: &N::ValidModels,
    ) -> Result<Tensor<1>, PPOError<N::Error, GE, AS::Error>> {
        let experiences = &self.rollout_buffer;
        let values_tensor: Tensor<3> =
            experience::stack_tensor_field(experiences, |experience| experience.values.clone())?;
        let final_experience = experiences.last().ok_or(ExperienceBatchError::EmptyBatch)?;
        let values_tensor =
            values_tensor.reshape([experiences.len(), final_experience.rewards.dims()[0], 1]);
        let bootstrapped_observations = final_experience.next_observations.clone();
        let latent_bootstrapped_observations = self
            .network_config
            .forward_observations_valid(valid, bootstrapped_observations.without_autodiff())
            .map_err(PPOError::NetworkError)?;

        let bootstrapped_values = self
            .critic_network_forward_valid(
                valid,
                &latent_bootstrapped_observations,
                final_experience.rewards.dtype(),
            )?
            .detach(); // shape [env_count, 1]

        let training_rewards = experience::stack_tensor_field(experiences, |experience| {
            experience.training_rewards.clone()
        })?;
        let (training_rewards, values_tensor, bootstrapped_values) =
            if let Some(device) = &self.advantage_device {
                (
                    training_rewards.to_device(device),
                    values_tensor.to_device(device),
                    bootstrapped_values.to_device(device),
                )
            } else {
                (training_rewards, values_tensor, bootstrapped_values)
            };
        let next_terminated = experience::stack_bool_field(
            experiences,
            |experience| &experience.next_terminated,
            &values_tensor.device(),
        )?;
        let next_truncated = experience::stack_bool_field(
            experiences,
            |experience| &experience.next_truncated,
            &values_tensor.device(),
        )?;
        let estimate = self.advantage_estimator.estimate(
            &training_rewards,
            &values_tensor,
            &next_terminated,
            &next_truncated,
            &bootstrapped_values,
            self.gamma,
        );
        let expected_shape = values_tensor.dims();
        let expected_dtype = values_tensor.dtype();
        let expected_device = values_tensor.device();
        if estimate.advantages.dims() != expected_shape
            || estimate.advantages.dtype() != expected_dtype
            || estimate.advantages.device() != expected_device
            || estimate.value_targets.dims() != expected_shape
            || estimate.value_targets.dtype() != expected_dtype
            || estimate.value_targets.device() != expected_device
        {
            return Err(PPOError::AdvantageEstimateMismatch {
                expected: expected_shape,
                dtype: expected_dtype,
            });
        }

        let advantages = estimate.advantages.detach();
        let returns = estimate.value_targets.detach();
        let rollout_explained_variance = compute_explained_variance(&returns, &values_tensor);

        let experiences = &mut self.rollout_buffer;

        for (i, experience) in experiences.iter_mut().enumerate() {
            experience.prepared = Some(PPOPreparedExperience {
                advantages: advantages
                    .clone()
                    .slice_dim(0, i..i + 1)
                    .squeeze_dim(0)
                    .detach(),
                returns: returns
                    .clone()
                    .slice_dim(0, i..i + 1)
                    .squeeze_dim(0)
                    .detach(),
                // Value-loss clipping compares current values with fixed collection values.
                old_values: if self.clip_value_loss {
                    Some(experience.values.clone())
                } else {
                    None
                },
            });
        }

        Ok(rollout_explained_variance)
    }

    /// Maps observation batches `OS::Batch` to `N::Latent` model inputs, preserving the batch axis.
    /// Shared models compute latent features; separate models pass observations through with `N::Latent = OS::Batch`.
    fn latent_observations<'m>(
        &self,
        models: &N::TrainModels<'m>,
        observations: OS::Batch,
    ) -> Result<N::Latent, N::Error>
    where
        N: 'm,
    {
        self.network_config
            .forward_observations(models, observations)
    }

    /// Forwards `N::Latent` model inputs in validation mode and returns critic values shaped `[batch, 1]`.
    fn critic_network_forward_valid(
        &self,
        valid: &N::ValidModels,
        observations: &N::Latent,
        reward_dtype: DType,
    ) -> Result<Tensor<2>, PPOError<N::Error, GE, AS::Error>> {
        let values = self
            .network_config
            .forward_values_valid(valid, observations.clone())
            .map_err(PPOError::NetworkError)?;
        Self::check_critic_dtype(&values, reward_dtype)?;
        Ok(values)
    }

    /// Forwards `N::Latent` model inputs and returns critic values shaped `[batch, 1]`.
    /// Rejects outputs that differ from the environment reward dtype; all tensors share a device.
    fn critic_network_forward<'m>(
        &self,
        models: &N::TrainModels<'m>,
        observations: &N::Latent,
        reward_dtype: DType,
    ) -> Result<Tensor<2>, PPOError<N::Error, GE, AS::Error>>
    where
        N: 'm,
    {
        let values = self
            .network_config
            .forward_values(models, observations.clone())
            .map_err(PPOError::NetworkError)?;
        Self::check_critic_dtype(&values, reward_dtype)?;
        Ok(values)
    }

    /// Checks critic values `[batch, 1]` against the environment reward dtype without changing the tensor.
    fn check_critic_dtype(
        values: &Tensor<2>,
        reward_dtype: DType,
    ) -> Result<(), PPOError<N::Error, GE, AS::Error>> {
        if values.dtype() != reward_dtype {
            return Err(PPOError::CriticRewardDTypeMismatch {
                critic: values.dtype(),
                reward: reward_dtype,
            });
        }
        Ok(())
    }

    /// Adds discounted terminal values to rewards [environment_count, 1] for nonterminal truncated rows.
    /// Rank-O terminal observations are [environment_count, ...observation_shape]; both flag slices have environment_count entries.
    /// Preserves reward dtype and device, rejecting critic dtype mismatches. Terminal values are detached from the model.
    /// True termination suppresses bootstrapping, including transitions that also truncate.
    fn bootstrap_truncated_rewards(
        &mut self,
        valid: &N::ValidModels,
        rewards: Tensor<2>,
        transition_next_observations: &OS::Batch,
        terminated: &[bool],
        truncated: &[bool],
    ) -> Result<Tensor<2>, PPOError<N::Error, GE, AS::Error>> {
        if terminated.len() != truncated.len() {
            return Err(PPOError::MismatchedTerminationBatch {
                terminated: terminated.len(),
                truncated: truncated.len(),
            });
        }
        let truncated_indices = truncated
            .iter()
            .zip(terminated)
            .enumerate()
            .filter_map(|(index, (truncated, terminated))| {
                (*truncated && !*terminated).then_some(index as i64)
            })
            .collect::<Vec<_>>();
        if truncated_indices.is_empty() {
            return Ok(rewards);
        }

        let truncation_count = truncated_indices.len();
        let truncated_indices = Tensor::<1, Int>::from_data(
            TensorData::new(truncated_indices, [truncation_count]),
            (&transition_next_observations.device(), DType::I64),
        );
        let truncated_next_observations = ObservationBatch::select(
            transition_next_observations.clone(),
            truncated_indices.clone(),
        )?;
        let latent_observations = self
            .network_config
            .forward_observations_valid(valid, truncated_next_observations.without_autodiff())
            .map_err(PPOError::NetworkError)?;
        let terminal_values = self
            .critic_network_forward_valid(valid, &latent_observations, rewards.dtype())?
            .detach();
        Ok(rewards.select_assign(
            0,
            truncated_indices,
            terminal_values * self.gamma,
            burn::tensor::IndexingUpdateOp::Add,
        ))
    }

    /// Evaluates rank-L `actions` `[batch, ...action_shape]` for latent or raw
    /// rank-H `observations` `[batch, ...model_input_shape]`, returning log probabilities and entropy `[batch, 1]`.
    /// Inputs share the model's Float dtype and device; evaluation retains parameter gradients.
    fn actor_network_log_prob_and_entropy<'m>(
        &mut self,
        models: &N::TrainModels<'m>,
        observations: &N::Latent,
        actions: &Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), N::Error>
    where
        N: 'm,
    {
        self.network_config
            .log_prob_and_entropy(models, observations.clone(), actions.clone())
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "ppo.compute_loss",
            target = "modurl::performance",
            level = "trace",
            skip_all
        )
    )]
    #[allow(clippy::too_many_arguments)]
    /// Computes losses from `observations` `[batch, ...observation_shape]`, `actions`
    /// `[batch, ...action_shape]`, and scalar statistics (`old_log_probs`,
    /// `advantages`, `returns`, and `rewards`) shaped `[batch, 1]`. `old_values`
    /// is present only when value-loss clipping is enabled.
    /// `explained_variance` is `[1]`. Rewards, returns, and advantages share the environment reward dtype.
    /// Advantages are cast to the policy dtype for the surrogate.
    /// Policy actions and log probabilities retain their policy dtype. All tensors share a device.
    /// Detaches rollout estimates while retaining gradients through current model predictions.
    fn compute_loss<'m>(
        &mut self,
        models: &N::TrainModels<'m>,
        observations: OS::Batch,
        actions: Tensor<L>,
        old_log_probs: Tensor<2>,
        advantages: Tensor<2>,
        returns: Tensor<2>,
        rewards: Tensor<2>,
        old_values: Option<Tensor<2>>,
        explained_variance: Tensor<1>,
        clip_range: f64,
    ) -> Result<PPOLosses, PPOError<N::Error, GE, AS::Error>>
    where
        N: 'm,
    {
        let advantages = if self.normalize_advantage {
            normalize_tensor(&advantages)
        } else {
            advantages
        }
        .detach();

        let latent_observations = self
            .latent_observations(models, observations)
            .map_err(PPOError::NetworkError)?;

        let (log_probs, entropy) = self
            .actor_network_log_prob_and_entropy(models, &latent_observations, &actions)
            .map_err(PPOError::NetworkError)?;

        let log_ratio = log_probs - old_log_probs.detach();
        let ratio = log_ratio.clone().exp();
        let policy_advantages = advantages.clone().cast(ratio.dtype());
        let approx_kl = ratio.clone() - 1.0 - log_ratio;

        let actor_loss = match self.clipped {
            true => {
                let clipped_ratio = clamp_with_boundary_gradients(
                    ratio.clone(),
                    1.0 - clip_range,
                    1.0 + clip_range,
                );

                let surrogate1 = ratio.clone() * policy_advantages.clone();
                let surrogate2 = clipped_ratio * policy_advantages.clone();
                let ties = surrogate1.clone().equal(surrogate2.clone());
                let surrogate = surrogate1
                    .clone()
                    .min_pair(surrogate2.clone())
                    .mask_where(ties, (surrogate1 + surrogate2) * 0.5);

                -surrogate.mean()
            }
            false => {
                let surrogate = ratio * policy_advantages;
                -surrogate.mean()
            }
        };

        let values = self.critic_network_forward(models, &latent_observations, rewards.dtype())?;

        let entropy_loss = entropy.mean();

        let final_actor_loss = actor_loss - entropy_loss.clone() * self.ent_coef;

        let returns = returns.detach();
        let returns = if self.normalize_returns {
            normalize_tensor(&returns)
        } else {
            returns
        }
        .detach();

        let critic_loss = if self.clip_value_loss {
            // PPO2/CleanRL value-loss clipping: bound how far the value estimate
            // may move from its rollout-time value within one update.
            let old_values = old_values.ok_or(PPOError::MissingOldValues)?;
            clipped_value_loss(values, returns.clone(), old_values.detach(), clip_range)
        } else {
            (values - returns.clone()).square().mean()
        };
        // Match SB3 PPO: value_loss = vf_coef * mean_squared_error.
        let final_critic_loss = critic_loss * self.vf_coef;

        if let Some(logging_info) = &mut self.logging_info {
            let log_entry = PPOLogEntry {
                actor_loss: final_actor_loss.clone(),
                critic_loss: final_critic_loss.clone(),
                entropy: entropy_loss,
                kl_divergence: approx_kl,
                explained_variance,
                rewards,
                epoch: logging_info.epoch,
                timestep: logging_info.timestep,
                returns,
                advantages,
            };
            logging_info.logger.log(&log_entry);
        }

        Ok(PPOLosses {
            actor_loss: final_actor_loss,
            critic_loss: final_critic_loss,
        })
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "ppo.backpropagate",
            target = "modurl::performance",
            level = "trace",
            skip_all
        )
    )]
    /// Updates model parameters from actor and critic losses `[1]`.
    /// Shared training clips one norm across all models; separate training uses one combined norm or two independent norms.
    fn backpropagate_loss<'m>(
        &mut self,
        models: &mut N::TrainModels<'m>,
        losses: PPOLosses,
    ) -> Result<(), PPOError<N::Error, GE, AS::Error>>
    where
        N: 'm,
    {
        self.network_config
            .backpropagate_loss(
                models,
                losses.actor_loss,
                losses.critic_loss,
                self.gradient_clip,
            )
            .map_err(PPOError::NetworkError)
    }

    /// Samples rank-L policy actions and maps them to rank-A environment actions from native rank-O observations.
    /// All tensors preserve the leading environment axis; log probabilities and critic values are detached `[environment_count, 1]`.
    fn sample_collection_action(
        &mut self,
        valid: &N::ValidModels,
        observations: &OS::Batch,
    ) -> Result<PPOCollectionAction<AS, L>, PPOError<N::Error, GE, AS::Error>> {
        let latent_observations = self
            .network_config
            .forward_observations_valid(valid, observations.clone().without_autodiff())
            .map_err(PPOError::NetworkError)?;
        let policy_actions = self
            .network_config
            .sample_valid(valid, latent_observations.clone())
            .map_err(PPOError::NetworkError)?;
        let environment_actions = self
            .action_space
            .tensor_from_neurons(policy_actions.clone())
            .map_err(PPOError::SpaceError)?;
        self.collection_action(
            valid,
            &latent_observations,
            policy_actions,
            environment_actions,
        )
    }

    /// Evaluates policy actions and observations with leading shape `[num_envs, ...]`.
    fn collection_action(
        &self,
        valid: &N::ValidModels,
        latent_observations: &N::Latent,
        policy_actions: Tensor<L>,
        environment_actions: AS::Batch,
    ) -> Result<PPOCollectionAction<AS, L>, PPOError<N::Error, GE, AS::Error>> {
        let values = self
            .network_config
            .forward_values_valid(valid, latent_observations.clone())
            .map_err(PPOError::NetworkError)?;
        let (log_probs, _) = self
            .network_config
            .log_prob_and_entropy_valid(valid, latent_observations.clone(), policy_actions.clone())
            .map_err(PPOError::NetworkError)?;
        Ok(PPOCollectionAction {
            policy_actions,
            environment_actions,
            values: values.detach(),
            log_probs: log_probs.detach(),
        })
    }

    fn update_learning_rates(&mut self) {
        self.network_config
            .update_learning_rates(&self.schedule_progress);
    }

    /// Logs vectorized `rewards` shaped `[env_count, 1]` alongside one metadata
    /// and termination entry per environment.
    fn log_collection(
        &mut self,
        rewards: &Tensor<2>,
        infos: Vec<I>,
        terminated: &[bool],
        truncated: &[bool],
        first_collection_timestep: usize,
    ) -> Result<(), TensorReadError> {
        let Some(logging_info) = &mut self.logging_info else {
            return Ok(());
        };
        if !logging_info.logger.log_collections() {
            return Ok(());
        }

        let rewards_vec = rewards
            .clone()
            .try_into_data_as::<f32>()?
            .try_to_vec::<f32>()
            .map_err(TensorReadError::from)?;
        let mut completed_episodes = Vec::new();
        for (environment_index, reward) in rewards_vec.iter().copied().enumerate() {
            let collection_timestep =
                first_collection_timestep.saturating_add(environment_index + 1);
            if let Some(entry) = self.episode_tracker.record(
                environment_index,
                reward,
                terminated[environment_index],
                truncated[environment_index],
                collection_timestep,
            ) {
                completed_episodes.push(entry);
            }
        }

        logging_info.logger.log_collection(&PPOCollectionLogEntry {
            collection_rewards: rewards.clone(),
            infos,
            collection_timestep: first_collection_timestep.saturating_add(rewards_vec.len()),
            completed_episodes,
        });
        Ok(())
    }

    /// Replaces the learning-rate schedule with an `f64` or any `ParameterSchedule`, continuing from the current training progress.
    /// Rejects a nonpositive or non-finite rate at the current progress.
    pub fn set_learning_rate(
        &mut self,
        learning_rate: impl ParameterSchedule + Send + Sync + 'static,
    ) -> Result<(), PPOConfigurationError> {
        self.network_config
            .set_learning_rate(Arc::new(learning_rate), &self.schedule_progress)
    }

    /// Selects the policy distribution's mode without sampling.
    ///
    /// This is intended for deterministic evaluation. PPO rollouts remain
    /// stochastic and continue to use [`Agent::act`]. `observation` is shaped
    /// `[batch, ...observation_shape]`; the returned environment action is
    /// `[batch, ...action_shape]`.
    pub fn act_deterministic<'m>(
        &mut self,
        models: N::ActModels<'m>,
        observation: &OS::Batch,
    ) -> Result<AS::Batch, PPOError<N::Error, GE, AS::Error>>
    where
        N: 'm,
    {
        let latent_observations = self
            .network_config
            .forward_observations_act(&models, observation.clone().without_autodiff())
            .map_err(PPOError::NetworkError)?;
        let neurons = self
            .network_config
            .mode_act(&models, latent_observations)
            .map_err(PPOError::NetworkError)?;
        self.action_space
            .tensor_from_neurons(neurons)
            .map_err(PPOError::SpaceError)
    }

    /// Prepares an empty rollout buffer and episode tracking, returning the
    /// observations shaped `[environment_count, ...observation_shape]` from
    /// which collection should resume.
    fn prepare_rollout_collection(
        &mut self,
        env: &mut dyn MultiGym<I, A, Error = GE, ActionSpace = AS, ObservationSpace = OS>,
    ) -> Result<OS::Batch, PPOError<N::Error, GE, AS::Error>> {
        let observations = if let Some(observations) = self.current_observations.take() {
            observations
        } else {
            self.episode_tracker.clear();
            env.reset().map_err(PPOError::GymError)?
        };
        let environment_count = env.num_envs();
        self.validate_environment_count(environment_count)?;
        self.rollout_buffer.clear();
        self.prepare_episode_tracker(environment_count);
        Ok(observations)
    }

    /// Resizes logged episode tracking to `environment_count` environments; keeps partial episodes when the count matches.
    fn prepare_episode_tracker(&mut self, environment_count: usize) {
        if self
            .logging_info
            .as_ref()
            .is_some_and(|info| info.logger.log_collections())
            && self.episode_tracker.environment_count() != environment_count
        {
            self.episode_tracker = PPOEpisodeTracker::new(environment_count);
        }
    }

    fn validate_environment_count(
        &self,
        count: usize,
    ) -> Result<(), PPOError<N::Error, GE, AS::Error>> {
        if count == 0 {
            return Err(PPOConfigurationError::ZeroEnvironments.into());
        }
        if !self.batch_size.is_multiple_of(count) {
            return Err(PPOConfigurationError::BatchNotDivisibleByEnvironmentCount.into());
        }
        Ok(())
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "ppo.collect_rollout",
            target = "modurl::performance",
            skip_all
        )
    )]
    /// Fills the rollout buffer, updating `next_observations` shaped
    /// `[environment_count, ...observation_shape]` after each environment step.
    /// Uses the supplied validation view without changing the training models, including on errors.
    fn collect_rollout(
        &mut self,
        valid: &N::ValidModels,
        env: &mut dyn MultiGym<I, A, Error = GE, ActionSpace = AS, ObservationSpace = OS>,
        next_observations: &mut OS::Batch,
    ) -> Result<usize, PPOError<N::Error, GE, AS::Error>> {
        let environment_count = env.num_envs();
        while self.rollout_buffer.len() * environment_count < self.batch_size {
            let observations = next_observations.clone();
            let collection_action = self.sample_collection_action(valid, &observations)?;
            let step_info = env
                .step(collection_action.environment_actions.clone())
                .map_err(PPOError::GymError)?;
            Self::validate_timestep_batch(
                &observations,
                &collection_action.policy_actions,
                &step_info,
            )?;
            *next_observations =
                self.store_timestep(valid, &observations, collection_action, step_info)?;
        }

        Ok(self.rollout_buffer.len() * environment_count)
    }

    fn train_if_rollout_full<'m, const BL: usize>(
        &mut self,
        models: &mut N::TrainModels<'m>,
        environment_count: usize,
        validation: N::ValidModels,
    ) -> Result<(), PPOError<N::Error, GE, AS::Error>>
    where
        N: 'm,
        Tensor<L>: NextRank<Next = Tensor<BL>>,
    {
        let collected = self.rollout_buffer.len() * environment_count;
        if collected < self.batch_size {
            return Ok(());
        }
        let result = (|| {
            let explained_variance = self.add_advantages_and_returns(&validation)?;
            self.train_on_collected_rollout(models, collected, explained_variance)
        })();
        if result.is_err() {
            self.rollout_buffer.clear();
        }
        result
    }

    fn rollout_models<'m>(&self, models: &N::TrainModels<'m>) -> N::ValidModels
    where
        N: 'm,
    {
        let valid = self.network_config.valid_models(models);
        match &self.rollout_device {
            Some(device) => valid.to_device(device),
            None => valid,
        }
    }

    /// Checks leading environment batch shape across observations, actions, and step values.
    fn validate_timestep_batch(
        observations: &OS::Batch,
        training_actions: &Tensor<L>,
        step: &MultiGymStepInfo<I, OS::Batch>,
    ) -> Result<usize, PPOError<N::Error, GE, AS::Error>> {
        let count = observations.batch_size();
        for (field, actual) in [
            ("training actions", training_actions.dims()[0]),
            ("termination flags", step.terminated.len()),
            ("truncation flags", step.truncated.len()),
            ("terminal observations", step.terminal_observations.len()),
            ("environment infos", step.infos.len()),
            ("next observations", step.observations.batch_size()),
            ("rewards", step.rewards.dims()[0]),
        ] {
            if actual != count {
                return Err(PPOError::BatchLengthMismatch {
                    field,
                    expected: count,
                    actual,
                });
            }
        }
        if step.rewards.dims()[1] != 1 {
            return Err(PPOError::BatchLengthMismatch {
                field: "reward columns",
                expected: 1,
                actual: step.rewards.dims()[1],
            });
        }
        Ok(count)
    }

    /// Stores one already-validated caller or environment transition with batch shape `[num_envs, ...]`.
    fn store_timestep(
        &mut self,
        valid: &N::ValidModels,
        observations: &OS::Batch,
        collection_action: PPOCollectionAction<AS, L>,
        step: MultiGymStepInfo<I, OS::Batch>,
    ) -> Result<OS::Batch, PPOError<N::Error, GE, AS::Error>> {
        Self::check_critic_dtype(&collection_action.values, step.rewards.dtype())?;
        let environment_count = observations.batch_size();
        let first_collection_timestep = self
            .schedule_progress
            .elapsed_steps()
            .saturating_add(self.rollout_buffer.len() * environment_count);
        let training_next_observations = step.transition_next_observations()?;
        let MultiGymStepInfo {
            observations: next_observations,
            rewards,
            infos,
            terminated,
            truncated,
            terminal_observations: _,
        } = step;
        self.log_collection(
            &rewards,
            infos,
            &terminated,
            &truncated,
            first_collection_timestep,
        )?;
        let training_rewards = self.bootstrap_truncated_rewards(
            valid,
            rewards.clone().detach(),
            &training_next_observations,
            &terminated,
            &truncated,
        )?;
        self.rollout_buffer.push(
            PPOExperience::builder()
                .observations(observations.clone().without_autodiff())
                .next_observations(training_next_observations.without_autodiff())
                .actions(collection_action.policy_actions.detach())
                .rewards(rewards.detach())
                .training_rewards(training_rewards)
                .next_terminated(terminated)
                .next_truncated(truncated)
                .log_probs(collection_action.log_probs)
                .values(collection_action.values)
                .build(),
        );
        Ok(next_observations)
    }

    /// Advances collection progress and trains with explained variance `[1]` from detached rollout values.
    fn train_on_collected_rollout<'m, const BL: usize>(
        &mut self,
        models: &mut N::TrainModels<'m>,
        collected_timesteps: usize,
        rollout_explained_variance: Tensor<1>,
    ) -> Result<(), PPOError<N::Error, GE, AS::Error>>
    where
        N: 'm,
        Tensor<L>: NextRank<Next = Tensor<BL>>,
    {
        self.schedule_progress.advance_steps(collected_timesteps);
        self.update_learning_rates();
        if let Some(logging_info) = &mut self.logging_info {
            logging_info.timestep = self.schedule_progress.elapsed_steps();
        }
        self.optimize(models, rollout_explained_variance)
    }
}

impl<'a, N, OS, AS, GE, I, const L: usize, const A: usize, const BL: usize> Agent<I, A>
    for PPOAgent<'a, PPOModelGroup<N, OS::Batch, N::Latent, Tensor<L>>, OS, AS, GE, I, A>
where
    N: PPONetwork<OS::Batch, L>,
    OS: ObservationSpace,
    AS: ActionMap<L, A> + Clone,
    <AS as ActionSpace<A>>::Error: std::fmt::Debug,
    Tensor<L>: NextRank<Next = Tensor<BL>>,
    GE: std::fmt::Debug,
{
    type Error = PPOError<N::Error, GE, AS::Error>;
    type Env<'e> = dyn MultiGym<I, A, Error = GE, ActionSpace = AS, ObservationSpace = OS> + 'e;
    type ActionSpace = AS;
    type ObservationSpace = OS;
    type ActContext<'c> = ();
    type TrainingActions = PolicySamples<AS, PPOError<N::Error, GE, AS::Error>, L, A>;
    type ActModels<'m>
        = N::ActModels<'m>
    where
        Self: 'm;
    type TrainModels<'m>
        = N::TrainModels<'m>
    where
        Self: 'm;

    /// Selects policy samples `[batch, ...policy_shape]` for observations
    /// `[batch, ...observation_shape]`.
    fn act_for_training<'m>(
        &mut self,
        models: Self::ActModels<'m>,
        observation: &OS::Batch,
        _context: &mut Self::ActContext<'_>,
    ) -> Result<Self::TrainingActions, Self::Error>
    where
        Self: 'm,
    {
        let latent_observations = self
            .network_config
            .forward_observations_act(&models, observation.clone().without_autodiff())
            .map_err(PPOError::NetworkError)?;
        let neurons = self
            .network_config
            .sample_act(&models, latent_observations)
            .map_err(PPOError::NetworkError)?;
        Ok(PolicySamples::new(
            neurons,
            self.action_space.clone(),
            PPOError::SpaceError,
        ))
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "ppo.learn",
            target = "modurl::performance",
            skip_all,
            fields(num_timesteps)
        )
    )]
    /// Trains with rank-O observation batches `[num_envs, ...observation_shape]`.
    /// Terminal observations omit the batch axis and preserve the environment observation kind, dtype, and device.
    fn learn<'m>(
        &mut self,
        mut models: Self::TrainModels<'m>,
        env: &mut Self::Env<'_>,
        num_timesteps: usize,
    ) -> Result<(), PPOError<N::Error, GE, AS::Error>>
    where
        Self: 'm,
    {
        let mut elapsed_timesteps = 0;
        let mut next_observations = self.prepare_rollout_collection(env)?;
        self.schedule_progress.default_horizon(num_timesteps);
        let environment_count = env.num_envs();

        let result: Result<(), PPOError<N::Error, GE, AS::Error>> = (|| {
            while elapsed_timesteps < num_timesteps {
                let validation = self.rollout_models(&models);
                elapsed_timesteps +=
                    self.collect_rollout(&validation, env, &mut next_observations)?;
                self.train_if_rollout_full(&mut models, environment_count, validation)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.rollout_buffer.clear();
        }
        result?;
        self.current_observations = Some(next_observations);
        Ok(())
    }

    /// Stores a caller-collected batch with observation shape `[num_envs, ...observation_shape]`.
    /// Schedules need `training_horizon`; `learn` discards a partial caller-collected rollout.
    fn learn_from_timesteps<'m>(
        &mut self,
        mut models: Self::TrainModels<'m>,
        observations: &OS::Batch,
        training_actions: Self::TrainingActions,
        step: MultiGymStepInfo<I, OS::Batch>,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        let environment_count =
            Self::validate_timestep_batch(observations, &training_actions.neurons, &step)?;
        self.validate_environment_count(environment_count)?;
        if !self.rollout_buffer.is_empty() {
            let expected = self.rollout_buffer[0].observations.batch_size();
            if expected != environment_count {
                return Err(PPOError::BatchLengthMismatch {
                    field: "environment count",
                    expected,
                    actual: environment_count,
                });
            }
        }
        self.prepare_episode_tracker(environment_count);
        let valid = self.network_config.valid_models(&models);
        let latent_observations = self
            .network_config
            .forward_observations_valid(&valid, observations.clone().without_autodiff())
            .map_err(PPOError::NetworkError)?;
        let environment_actions = training_actions.to_environment_actions()?;
        let collection_action = self.collection_action(
            &valid,
            &latent_observations,
            training_actions.neurons,
            environment_actions,
        )?;
        self.store_timestep(&valid, observations, collection_action, step)?;
        self.train_if_rollout_full(&mut models, environment_count, valid)?;
        Ok(())
    }
}
