//! Generalized Soft Actor-Critic with independent critic optimizers and exact or sampled policy expectations.

mod replay;

pub use replay::SACReplayError;

use bon::bon;
use burn::tensor::kind::TensorKind;
use burn::{
    module::{Module, Param},
    optim::{GradientsParams, ModuleOptimizer},
    tensor::{Bool, Cast, DType, Device, Tensor, TensorData, TensorReadError, kind::Autodiff},
};
use std::{fmt::Debug, marker::PhantomData, num::NonZeroUsize, sync::Arc};

use self::replay::{SACOptimizationBatch, SACReplay, SACReplayInsert, SACReplayStorage};
use super::{
    Agent, ReplayDeviceState,
    action_value_critic::{
        ActionValueCriticAggregationMode, ActionValueCriticError, ActionValueCriticNetwork,
        aggregate_critic_values,
    },
    checked_learning_rate,
    online_target::{OnlineTarget, OnlineTargetError},
};
use crate::{
    buffers::experience_replay::{
        ExperienceReplayError, ReplayStorageError, validate_replay_alignment,
    },
    distributions::DifferentiableExpectation,
    gym::{MultiGym, MultiGymStepInfo},
    models::{
        DuelingMLP, Forward, MLP, MaskedLogits,
        probabilistic_model::{ExpectationPolicy, ProbabilisticPolicyModel},
    },
    objectives::{bellman_targets, clipped_value_loss},
    observation_batch::{LegalActionMaskedObservation, ObservationBatch, ObservationBatchError},
    parameter_schedule::{ParameterSchedule, ScheduleProgress, ScheduleProgressError},
    spaces::{ActionMap, ActionSpace, Discrete, ObservationSpace, Shape, SpaceError},
    tensor_operations::transfer_bool_tensor,
    tensor_rank::NextRank,
};

/// Supplies warmup action sampling and action-selection validation for a SAC policy model.
///
/// The default implementation samples uniformly from `action_space` and accepts all valid
/// observations. Built-in [`MLP`] and [`DuelingMLP`] implement this trait automatically;
/// [`MaskedLogits`] overrides it for [`Discrete`] action spaces to sample uniformly among legal
/// actions and reject rows with no legal actions during action selection.
pub trait SACPolicyModel<O: ObservationBatch, AS: ActionSpace<A>, const A: usize = 2> {
    /// Samples warmup actions `[batch_size, ...action_shape]` before optimization starts.
    fn sample_warmup_actions(
        &self,
        observations: &O,
        action_space: &AS,
        device: &Device,
    ) -> Result<Tensor<A, AS::Kind>, AS::Error> {
        action_space.sample_batch(observations.batch_size(), device)
    }

    /// Validates that `observations` permit selecting an environment action.
    fn validate_action_selection(&self, _observations: &O) -> Result<(), AS::Error> {
        Ok(())
    }

    /// Returns an optional Bool candidate validity mask `[batch_size, candidate_count, 1]` where
    /// `true` marks legal candidates and `false` marks candidates excluded from expectation arithmetic.
    fn candidate_mask(&self, _observations: &O) -> Option<Tensor<3, Bool>> {
        None
    }

    /// Returns an optional observation-dependent default target entropy for automatic SAC tuning.
    /// Returning `Ok(None)` falls back to [`ExpectationPolicy::default_target_entropy`].
    fn default_target_entropy(&self, _observations: &O) -> Result<Option<f64>, AS::Error> {
        Ok(None)
    }
}

impl<AS: ActionSpace<A>, const A: usize> SACPolicyModel<Tensor<2>, AS, A> for MLP {}
impl<AS: ActionSpace<A>, const A: usize> SACPolicyModel<Tensor<2>, AS, A> for DuelingMLP {}

/// Validates that every row in Bool legal-action mask `[batch_size, action_count]` has at least one legal action.
fn validate_non_empty_legal_action_mask(mask: &Tensor<2, Bool>) -> Result<(), SpaceError> {
    let flags = mask
        .clone()
        .any_dim(1)
        .into_data()
        .convert::<bool>()
        .try_to_vec::<bool>()
        .unwrap_or_default();
    if let Some((row, _)) = flags.iter().enumerate().find(|(_, legal)| !**legal) {
        return Err(SpaceError::EmptyLegalActionMask { row });
    }
    Ok(())
}

impl<M, O: ObservationBatch> SACPolicyModel<LegalActionMaskedObservation<O>, Discrete, 2>
    for MaskedLogits<M>
{
    fn sample_warmup_actions(
        &self,
        observations: &LegalActionMaskedObservation<O>,
        action_space: &Discrete,
        device: &Device,
    ) -> Result<Tensor<2, burn::tensor::Int>, SpaceError> {
        self.validate_action_selection(observations)?;
        let mask = transfer_bool_tensor(observations.legal_action_mask.clone(), device);
        action_space.sample_batch_masked(&mask)
    }

    fn validate_action_selection(
        &self,
        observations: &LegalActionMaskedObservation<O>,
    ) -> Result<(), SpaceError> {
        validate_non_empty_legal_action_mask(&observations.legal_action_mask)
    }

    fn candidate_mask(
        &self,
        observations: &LegalActionMaskedObservation<O>,
    ) -> Option<Tensor<3, Bool>> {
        Some(observations.legal_action_mask.clone().unsqueeze_dim::<3>(2))
    }

    fn default_target_entropy(
        &self,
        observations: &LegalActionMaskedObservation<O>,
    ) -> Result<Option<f64>, SpaceError> {
        self.validate_action_selection(observations)?;
        let counts = observations
            .legal_action_mask
            .clone()
            .int()
            .sum_dim(1)
            .into_data()
            .convert::<i64>()
            .try_to_vec::<i64>()
            .unwrap_or_default();
        if counts.is_empty() {
            return Ok(None);
        }
        let sum: f64 = counts.iter().map(|&k| 0.98 * (k as f64).ln()).sum();
        Ok(Some(sum / counts.len() as f64))
    }
}

/// Zeroes illegal candidate entries in `[batch_size, candidate_count, 1]` before casts,
/// critic aggregation, or entropy scaling can produce nonfinite intermediates.
fn mask_illegal_candidates(tensor: Tensor<3>, illegal: Option<&Tensor<3, Bool>>) -> Tensor<3> {
    match illegal {
        Some(mask) if mask.dims() == tensor.dims() => {
            let mask = transfer_bool_tensor(mask.clone(), &tensor.device());
            tensor.mask_fill(mask, 0.0)
        }
        _ => tensor,
    }
}

/// Expectation policy extended with SAC warmup action sampling and action-selection validation.
pub trait SACPolicy<AS: ActionSpace<A>, const A: usize = 2, const L: usize = 2, const C: usize = 3>:
    ExpectationPolicy<L, C>
{
    /// Samples warmup actions `[batch_size, ...action_shape]` before optimization starts.
    fn sample_warmup_actions(
        &self,
        observations: &Self::Observation,
        action_space: &AS,
        device: &Device,
    ) -> Result<Tensor<A, AS::Kind>, AS::Error> {
        action_space.sample_batch(observations.batch_size(), device)
    }

    /// Validates that `observations` permit selecting an environment action.
    fn validate_action_selection(
        &self,
        _observations: &Self::Observation,
    ) -> Result<(), AS::Error> {
        Ok(())
    }

    /// Returns an optional Bool candidate validity mask `[batch_size, candidate_count, 1]`.
    fn candidate_mask(&self, _observations: &Self::Observation) -> Option<Tensor<3, Bool>> {
        None
    }

    /// Returns an optional observation-dependent default target entropy for automatic SAC tuning.
    fn sac_default_target_entropy(
        &self,
        _observations: &Self::Observation,
    ) -> Result<Option<f64>, AS::Error> {
        Ok(None)
    }
}

impl<M, D, O, AS, const P: usize, const A: usize, const L: usize, const C: usize>
    SACPolicy<AS, A, L, C> for ProbabilisticPolicyModel<(M, D, (O, Tensor<P>, Tensor<L>))>
where
    O: ObservationBatch,
    AS: ActionSpace<A>,
    M: Module + Forward<O, Output = Tensor<P>> + SACPolicyModel<O, AS, A>,
    D: DifferentiableExpectation<P, L, C> + Debug,
{
    fn sample_warmup_actions(
        &self,
        observations: &Self::Observation,
        action_space: &AS,
        device: &Device,
    ) -> Result<Tensor<A, AS::Kind>, AS::Error> {
        self.module()
            .sample_warmup_actions(observations, action_space, device)
    }

    fn validate_action_selection(&self, observations: &Self::Observation) -> Result<(), AS::Error> {
        self.module().validate_action_selection(observations)
    }

    fn candidate_mask(&self, observations: &Self::Observation) -> Option<Tensor<3, Bool>> {
        self.module().candidate_mask(observations)
    }

    fn sac_default_target_entropy(
        &self,
        observations: &Self::Observation,
    ) -> Result<Option<f64>, AS::Error> {
        self.module().default_target_entropy(observations)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SACConfigurationError {
    #[error("space must have a leaf shape")]
    NonLeafShape,
    #[error("at least one critic is required")]
    NoCritics,
    #[error("replay capacity must be nonzero")]
    ZeroReplayCapacity,
    #[error("batch size must be nonzero")]
    ZeroBatchSize,
    /// The number of policy expectation samples must be nonzero.
    #[error("samples must be nonzero")]
    ZeroSamples,
    #[error("replay capacity must be at least the batch size")]
    ReplayCapacityBelowBatchSize,
    #[error("gamma must be finite and in 0..=1")]
    InvalidGamma,
    #[error("tau must be finite and in 0..=1")]
    InvalidTau,
    #[error("alpha must be finite and nonnegative")]
    InvalidAlpha,
    #[error("log alpha must be finite")]
    InvalidLogAlpha,
    #[error("log alpha must have shape [1]")]
    InvalidLogAlphaShape,
    #[error("learning rate must be finite and positive")]
    InvalidLearningRate,
    #[error("the target entropy schedule must return finite values")]
    InvalidTargetEntropySchedule,
    #[error("entropy change penalty must be finite and nonnegative")]
    InvalidEntropyChangePenalty,
    #[error("Q-value clip must be finite and positive")]
    InvalidQValueClip,
    #[error("training horizon must be nonzero")]
    ZeroTrainingHorizon,
    #[error("compute dtype must be floating-point, got {0:?}")]
    InvalidDType(DType),
    #[error("{field} space has {actual} item axes, expected {expected}")]
    SpaceRank {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    #[error("space event axes must be nonempty")]
    EmptySpace,
    #[error("log alpha dtype differs: expected {expected:?}, got {actual:?}")]
    LogAlphaDType { expected: DType, actual: DType },
    #[error("model parameters must share one device")]
    ModelDevice,
    #[error("reading entropy configuration failed: {0}")]
    Tensor(#[from] TensorReadError),
}

#[derive(Debug, thiserror::Error)]
pub enum SACError<PE, GE, SE, CE = std::convert::Infallible> {
    #[error("policy failed: {0}")]
    PolicyError(#[source] PE),
    #[error("gym failed: {0}")]
    GymError(#[source] GE),
    #[error("space operation failed: {0}")]
    SpaceError(#[source] SE),
    #[error("SAC tensor read failed: {0}")]
    TensorError(#[from] TensorReadError),
    #[error("replay storage failed: {0}")]
    ReplayStorageError(#[from] SACReplayError),
    #[error("critic network failed: {0}")]
    CriticError(#[source] CE),
    #[error("critic operation failed: {0}")]
    CriticOperationError(#[from] ActionValueCriticError),
    #[error("target network operation failed: {0}")]
    OnlineTargetError(#[from] OnlineTargetError),
    #[error(
        "critic count mismatch: expected {expected}, got {critics} critics and {optimizers} critic optimizers"
    )]
    CriticCountMismatch {
        expected: usize,
        critics: usize,
        optimizers: usize,
    },
    #[error("automatic entropy requires both log_alpha and alpha_optimizer in SACModels")]
    MissingAlphaModels,
    #[error("fixed entropy does not accept log_alpha or alpha_optimizer in SACModels")]
    UnexpectedAlphaModels,
    #[error("invalid SAC configuration: {0}")]
    ConfigurationError(#[from] SACConfigurationError),
    #[error("SAC {field} shape differs: expected {expected:?}, got {actual:?}")]
    Shape {
        field: &'static str,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("SAC {field} dtype differs: expected {expected:?}, got {actual:?}")]
    DType {
        field: &'static str,
        expected: DType,
        actual: DType,
    },
    #[error("SAC {field} uses an incompatible device")]
    Device { field: &'static str },
    #[error("observation batch operation failed: {0}")]
    ObservationBatchError(#[from] ObservationBatchError),
    #[error("SAC observation batches must be nonempty")]
    EmptyBatch,
}

impl<PE, GE, SE, CE> From<std::convert::Infallible> for SACError<PE, GE, SE, CE> {
    fn from(error: std::convert::Infallible) -> Self {
        match error {}
    }
}

impl<PE, GE, SE, CE> From<ExperienceReplayError<SACReplayError>> for SACError<PE, GE, SE, CE> {
    fn from(error: ExperienceReplayError<SACReplayError>) -> Self {
        match error {
            ExperienceReplayError::ExperienceError(error) => error.into(),
            ExperienceReplayError::InsertionExceedsCapacity { capacity, inserted } => {
                SACReplayError::Storage(ReplayStorageError::InsertionExceedsCapacity {
                    capacity,
                    inserted,
                })
                .into()
            }
        }
    }
}

/// Configures a fixed entropy coefficient or a separately optimized scalar log coefficient.
pub struct SACEntropyConfiguration {
    kind: SACEntropyConfigurationKind,
}

enum SACEntropyConfigurationKind {
    Automatic {
        learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        target_entropy_schedule: Option<Box<dyn ParameterSchedule>>,
    },
    Fixed {
        alpha: f64,
    },
}

impl SACEntropyConfiguration {
    /// Configures automatic temperature tuning using a fixed or scheduled learning rate.
    /// Supply `log_alpha` and `alpha_optimizer` per training call via [`SACModels`].
    pub fn automatic(
        learning_rate: impl ParameterSchedule + Send + Sync + 'static,
    ) -> Result<Self, SACConfigurationError> {
        if checked_learning_rate(learning_rate.value(0.0)).is_none() {
            return Err(SACConfigurationError::InvalidLearningRate);
        }

        Ok(Self {
            kind: SACEntropyConfigurationKind::Automatic {
                learning_rate: Arc::new(learning_rate),
                target_entropy_schedule: None,
            },
        })
    }

    /// Configures automatic temperature tuning with a target-entropy schedule over collected transitions.
    /// Supply `log_alpha` and `alpha_optimizer` per training call via [`SACModels`].
    pub fn automatic_with_target_schedule(
        learning_rate: impl ParameterSchedule + Send + Sync + 'static,
        target_entropy_schedule: impl ParameterSchedule + 'static,
    ) -> Result<Self, SACConfigurationError> {
        if !target_entropy_schedule.value(0.0).is_finite()
            || !target_entropy_schedule.value(1.0).is_finite()
        {
            return Err(SACConfigurationError::InvalidTargetEntropySchedule);
        }

        let mut configuration = Self::automatic(learning_rate)?;
        if let SACEntropyConfigurationKind::Automatic {
            target_entropy_schedule: schedule,
            ..
        } = &mut configuration.kind
        {
            *schedule = Some(Box::new(target_entropy_schedule));
        }

        Ok(configuration)
    }

    /// Uses a constant entropy coefficient. Rejects a negative or non-finite alpha.
    pub fn fixed(alpha: f64) -> Result<Self, SACConfigurationError> {
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(SACConfigurationError::InvalidAlpha);
        }

        Ok(Self {
            kind: SACEntropyConfigurationKind::Fixed { alpha },
        })
    }

    /// Returns detached Float alpha `[1]` on the reference tensor's device and in its dtype.
    /// The rank-D reference keeps its layout; this scalar broadcasts over batch, candidate, and event axes.
    fn alpha_tensor<const D: usize>(
        &self,
        log_alpha: Option<&Param<Tensor<1>>>,
        like: &Tensor<D>,
    ) -> Option<Tensor<1>> {
        match &self.kind {
            SACEntropyConfigurationKind::Automatic { .. } => log_alpha.map(|log_alpha| {
                log_alpha
                    .val()
                    .detach()
                    .exp()
                    .to_device(&like.device())
                    .cast(like.dtype())
            }),
            SACEntropyConfigurationKind::Fixed { alpha } => {
                Some(Tensor::full([1], *alpha, (&like.device(), like.dtype())))
            }
        }
    }
}

/// Returns Float loss `[1]` from log alpha `[1]` and expected log probabilities `[batch_size, 1]`.
/// Requires matching dtype and device. Detaches the entropy constraint; only log alpha receives gradients.
fn sac_alpha_loss(
    log_alpha: &Tensor<1>,
    expected_log_probability: &Tensor<2>,
    target_entropy: f64,
) -> Tensor<1> {
    -(log_alpha.clone().reshape([1, 1])
        * (expected_log_probability.clone().detach() + target_entropy))
        .mean()
}

/// Returns Float entropy-drift loss `[1]` from three matching tensors `[batch_size, 1]`.
/// Preserves current-entropy gradients. Collection entropy and weights are fixed; dtype and device must match.
fn sac_entropy_change_loss(
    current_entropy: &Tensor<2>,
    collection_entropy: &Tensor<2>,
    weights: &Tensor<2>,
    coefficient: f64,
) -> Tensor<1> {
    ((current_entropy.clone() - collection_entropy.clone().detach()).square()
        * weights.clone().detach())
    .sum()
        / weights.clone().detach().sum().clamp_min(1.0)
        * coefficient
}

struct SACActorUpdate {
    loss: Tensor<1>,
    entropy_change_loss: Option<Tensor<1>>,
    log_probabilities: Tensor<3>,
    weights: Tensor<3>,
    q_values: Tensor<3>,
}

struct SACTemperatureUpdate {
    loss: Option<Tensor<1>>,
    target_entropy: Option<f64>,
}

struct SACCollectionEntropy {
    values: Tensor<2>,
    change_weight: f64,
}

struct SACStoredTimestep<I, O: ObservationBatch> {
    next_observations: O,
    log_entry: SACCollectionLogEntry<I>,
}

/// Optimization losses and alpha have shape `[1]`; candidate statistics use `[batch_size, candidate_count, 1]`.
/// Bellman targets and replay rewards use `[batch_size, 1]`. All tensors use the compute dtype and optimization device and are detached.
pub struct SACLogEntry {
    pub critic_losses: Vec<Tensor<1>>,
    pub actor_loss: Tensor<1>,
    pub alpha_loss: Option<Tensor<1>>,
    pub entropy_change_loss: Option<Tensor<1>>,
    pub target_entropy: Option<f64>,
    pub alpha: Tensor<1>,
    pub bellman_targets: Tensor<2>,
    pub policy_log_probabilities: Tensor<3>,
    pub policy_weights: Tensor<3>,
    pub policy_q_values: Tensor<3>,
    pub replay_rewards: Tensor<2>,
    pub update_index: usize,
    pub collection_timestep: usize,
}

/// Collection rewards `[environment_count, 1]` preserve the environment reward dtype and device without gradients.
pub struct SACCollectionLogEntry<I = ()> {
    pub collection_rewards: Tensor<2>,
    pub infos: Vec<I>,
    pub collection_timestep: usize,
    pub completed_episodes: Vec<SACEpisodeLogEntry>,
    pub replay_len: usize,
}

#[derive(Debug, Clone)]
pub struct SACEpisodeLogEntry {
    pub environment_index: usize,
    pub episode_return: f32,
    pub episode_length: usize,
    pub collection_timestep: usize,
    pub terminated: bool,
    pub truncated: bool,
}

pub trait SACLogger<I = ()> {
    fn log_update(&mut self, entry: &SACLogEntry);

    fn log_collection(&mut self, entry: &SACCollectionLogEntry<I>);
}

impl<I> SACLogger<I> for Option<&mut dyn SACLogger<I>> {
    fn log_update(&mut self, entry: &SACLogEntry) {
        if let Some(logger) = self {
            logger.log_update(entry);
        }
    }

    fn log_collection(&mut self, entry: &SACCollectionLogEntry<I>) {
        if let Some(logger) = self {
            logger.log_collection(entry);
        }
    }
}

#[derive(Clone)]
struct SACEpisodeTracker {
    returns: Vec<f32>,
    lengths: Vec<usize>,
}

impl SACEpisodeTracker {
    fn new(environment_count: usize) -> Self {
        Self {
            returns: vec![0.0; environment_count],
            lengths: vec![0; environment_count],
        }
    }

    fn record(
        &mut self,
        environment_index: usize,
        reward: f32,
        terminated: bool,
        truncated: bool,
        collection_timestep: usize,
    ) -> Option<SACEpisodeLogEntry> {
        self.returns[environment_index] += reward;
        self.lengths[environment_index] += 1;
        if !terminated && !truncated {
            return None;
        }

        Some(SACEpisodeLogEntry {
            environment_index,
            episode_return: std::mem::take(&mut self.returns[environment_index]),
            episode_length: std::mem::take(&mut self.lengths[environment_index]),
            collection_timestep,
            terminated,
            truncated,
        })
    }
}

/// Groups the policy, critic model, native execution tensors, and replay type for Soft Actor-Critic.
/// O and A include environment batch axes; L is the sampled policy rank and C is the candidate rank, with C = A + 1.
/// Observations retain their native kind and dtype. Models perform input conversions; dtype configures floating-point training statistics.
/// Replay storage is allocated for the first collected transition and retained across learn calls.
/// Models and optimizers are caller-owned and borrowed per call via [`SACModels`].
pub trait SACModelTypes {
    type Policy: Module;
    type Critic: Module;
    type Observation;
    type Action;
    type PolicyAction;
    type Candidates;
    type Replay;
}

/// Selects policy, critic, and native tensor types for [`SACAgent`]; models and optimizers are borrowed per call.
pub struct SACModelGroup<P, N, O = Tensor<2>, A = Tensor<2>, L = Tensor<2>, C = Tensor<3>> {
    models: PhantomData<(P, N)>,
    tensors: PhantomData<(O, A, L, C)>,
}

impl<
    P: Module,
    N: Module,
    O: ObservationBatch,
    H: Autodiff,
    const A: usize,
    const L: usize,
    const C: usize,
> SACModelTypes for SACModelGroup<P, N, O, Tensor<A, H>, Tensor<L>, Tensor<C, H>>
where
    DType: Cast<A, H, OutputKind = H>,
{
    type Policy = P;
    type Critic = N;
    type Observation = O;
    type Action = Tensor<A, H>;
    type PolicyAction = Tensor<L>;
    type Candidates = Tensor<C, H>;
    type Replay = SACReplay<O, A, H>;
}

/// Infers a SAC model group from a concrete policy, critic, and native execution types supplied to the builder.
pub trait SACPolicyModelTypes<N: Module, O, A, L, C>: Module {
    type ModelGroup: SACModelTypes<Policy = Self, Critic = N>;
}

impl<
    P: Module,
    N: Module,
    O: ObservationBatch,
    H: Autodiff,
    const A: usize,
    const L: usize,
    const C: usize,
> SACPolicyModelTypes<N, O, Tensor<A, H>, Tensor<L>, Tensor<C, H>> for P
where
    DType: Cast<A, H, OutputKind = H>,
{
    type ModelGroup = SACModelGroup<P, N, O, Tensor<A, H>, Tensor<L>, Tensor<C, H>>;
}

/// Borrowed policy, critics, optimizers, and optional automatic entropy temperature passed into SAC `learn` / `learn_from_timesteps`.
#[derive(bon::Builder)]
pub struct SACModels<'m, P, N: Module> {
    pub(crate) policy: &'m mut P,
    pub(crate) policy_optimizer: &'m mut ModuleOptimizer,
    pub(crate) critics: &'m mut [OnlineTarget<N>],
    pub(crate) critic_optimizers: &'m mut [ModuleOptimizer],
    pub(crate) log_alpha: Option<&'m mut Param<Tensor<1>>>,
    pub(crate) alpha_optimizer: Option<&'m mut ModuleOptimizer>,
}

/// SAC agent holding replay, entropy, and schedule state; models and optimizers are borrowed per call.
/// Observation, policy-action, and candidate ranks are inferred by the implementation from the native tensor types.
pub struct SACAgent<'a, G: SACModelTypes, OS, AS, GE, I = (), const A: usize = 2> {
    policy_learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
    critic_learning_rates: Vec<Arc<dyn ParameterSchedule + Send + Sync>>,
    entropy_configuration: SACEntropyConfiguration,
    aggregation_mode: ActionValueCriticAggregationMode,
    action_space: AS,
    observation_space: OS,
    replay: Option<G::Replay>,
    replay_capacity: usize,
    batch_size: usize,
    gamma: f64,
    tau: f64,
    training_start: usize,
    samples: NonZeroUsize,
    entropy_change_penalty: Option<f64>,
    q_value_clip: Option<f64>,
    schedule_progress: ScheduleProgress,
    replay_device_state: ReplayDeviceState,
    optimization_steps: usize,
    logger: Option<&'a mut dyn SACLogger<I>>,
    dtype: DType,
    timestep_episodes: Option<SACEpisodeTracker>,
    _errors: PhantomData<GE>,
}

#[bon]
impl<'a, G: SACModelTypes, OS, AS, GE, I, const A: usize> SACAgent<'a, G, OS, AS, GE, I, A> {
    /// Returns the training horizon and number of collected timesteps.
    pub fn schedule_progress(&self) -> ScheduleProgress {
        self.schedule_progress
    }

    /// Restores schedule progress, including the timestep used for warmup.
    pub fn set_schedule_progress(&mut self, progress: ScheduleProgress) {
        self.schedule_progress = progress;
    }

    /// Builds SAC for observations `[batch_size, ...observation_shape]` and environment actions `[batch_size, ...action_shape]`.
    /// Models and optimizers are borrowed per `act` / `learn` call.
    /// Preserves observation kind and dtype; policy and critic models own input conversions. Candidate actions add one axis after batch.
    /// Models and automatic log alpha must share one optimization device. Critic outputs and environment rewards must use dtype.
    /// Rejects invalid sizes, ranks, dtypes, learning rates, and parameter ranges.
    #[builder]
    pub fn new<P, N, PE: Debug, CE: Debug, SE: Debug, const L: usize, const C: usize>(
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        policy_learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        #[builder(with = |schedules: impl IntoIterator<Item = impl ParameterSchedule + Send + Sync + 'static>| schedules.into_iter().map(|schedule| Arc::new(schedule) as Arc<dyn ParameterSchedule + Send + Sync>).collect())]
        critic_learning_rates: Vec<Arc<dyn ParameterSchedule + Send + Sync>>,
        entropy_configuration: SACEntropyConfiguration,
        action_space: AS,
        observation_space: OS,
        replay_device: Option<Device>,
        logger: Option<&'a mut dyn SACLogger<I>>,
        aggregation_mode: Option<ActionValueCriticAggregationMode>,
        entropy_change_penalty: Option<f64>,
        q_value_clip: Option<f64>,
        #[builder(default = 0.99)] gamma: f64,
        #[builder(default = 0.005)] tau: f64,
        #[builder(default = 1_000_000)] replay_capacity: usize,
        #[builder(default = 256)] batch_size: usize,
        #[builder(default = 1_000)] training_start: usize,
        #[builder(default = 1)] samples: usize,
        training_horizon: Option<usize>,
        #[builder(default = DType::F32)] dtype: DType,
    ) -> Result<Self, SACConfigurationError>
    where
        OS: ObservationSpace,
        AS: ActionMap<L, A, Error = SE>,
        AS::Kind: Autodiff,
        Tensor<A, AS::Kind>: NextRank<Next = Tensor<C, AS::Kind>>,
        DType: Cast<A, AS::Kind, OutputKind = AS::Kind>,
        P: Module
            + SACPolicy<AS, A, L, C, Observation = OS::Batch, CandidateKind = AS::Kind, Error = PE>,
        N: ActionValueCriticNetwork<OS::Batch, A, C, ActionKind = AS::Kind, Error = CE>,
        GE: Debug,
        P: SACPolicyModelTypes<
                N,
                OS::Batch,
                Tensor<A, AS::Kind>,
                Tensor<L>,
                Tensor<C, AS::Kind>,
                ModelGroup = G,
            >,
        G: SACModelTypes<Policy = P, Critic = N>,
    {
        const {
            assert!(
                A >= 2 && L >= 2 && C == A + 1,
                "SAC requires batch and event axes; candidates add one axis to actions"
            );
        }

        validate_sac_configuration()
            .critic_count(critic_learning_rates.len())
            .replay_capacity(replay_capacity)
            .batch_size(batch_size)
            .samples(samples)
            .gamma(gamma)
            .tau(tau)
            .actor_learning_rate(policy_learning_rate.value(0.0))
            .dtype(dtype)
            .maybe_entropy_change_penalty(entropy_change_penalty)
            .maybe_q_value_clip(q_value_clip)
            .maybe_training_horizon(training_horizon)
            .call()?;
        for schedule in &critic_learning_rates {
            if checked_learning_rate(schedule.value(0.0)).is_none() {
                return Err(SACConfigurationError::InvalidLearningRate);
            }
        }
        let samples = NonZeroUsize::new(samples).ok_or(SACConfigurationError::ZeroSamples)?;

        validate_observation_shape(&observation_space.shape())?;
        space_storage_shape::<A>("action", action_space.shape(), replay_capacity)?;
        space_storage_shape::<L>(
            "policy action",
            Shape::Leaf(action_space.policy_shape()),
            replay_capacity,
        )?;

        Ok(Self {
            policy_learning_rate,
            critic_learning_rates,
            entropy_configuration,
            aggregation_mode: aggregation_mode.unwrap_or(ActionValueCriticAggregationMode::Min),
            action_space,
            observation_space,
            replay: None,
            replay_capacity,
            batch_size,
            gamma,
            tau,
            training_start,
            samples,
            entropy_change_penalty,
            q_value_clip,
            schedule_progress: ScheduleProgress::new(training_horizon).map_err(
                |ScheduleProgressError::ZeroTrainingHorizon| {
                    SACConfigurationError::ZeroTrainingHorizon
                },
            )?,
            replay_device_state: ReplayDeviceState::new(replay_device),
            optimization_steps: 0,
            logger,
            dtype,
            timestep_episodes: None,
            _errors: PhantomData,
        })
    }
}

impl<
    'a,
    P,
    N,
    OS,
    AS,
    GE,
    I,
    PE: Debug,
    CE: Debug,
    SE: Debug,
    const A: usize,
    const L: usize,
    const C: usize,
>
    SACAgent<
        'a,
        SACModelGroup<P, N, OS::Batch, Tensor<A, AS::Kind>, Tensor<L>, Tensor<C, AS::Kind>>,
        OS,
        AS,
        GE,
        I,
        A,
    >
where
    OS: ObservationSpace,
    AS: ActionMap<L, A, Error = SE>,
    AS::Kind: Autodiff,
    Tensor<A, AS::Kind>: NextRank<Next = Tensor<C, AS::Kind>>,
    DType: Cast<A, AS::Kind, OutputKind = AS::Kind>,
    P: Module
        + SACPolicy<AS, A, L, C, Observation = OS::Batch, CandidateKind = AS::Kind, Error = PE>,
    N: ActionValueCriticNetwork<OS::Batch, A, C, ActionKind = AS::Kind, Error = CE>,
    GE: Debug,
{
    pub fn get_action_space(&self) -> &AS {
        &self.action_space
    }

    pub fn get_observation_space(&self) -> &OS {
        &self.observation_space
    }

    fn resolve_devices(
        &mut self,
        devices: impl IntoIterator<Item = Device>,
    ) -> Result<(Device, Device), SACError<PE, GE, SE, CE>> {
        let config = self
            .replay_device_state
            .resolve_from_models(devices)
            .ok_or(SACError::ConfigurationError(
                SACConfigurationError::ModelDevice,
            ))?;
        Ok((config.optimization_device(), config.storage_device()))
    }

    fn validate_train_models(
        &mut self,
        models: &mut SACModels<'_, P, N>,
    ) -> Result<(Device, Device), SACError<PE, GE, SE, CE>> {
        if models.critics.len() != self.critic_learning_rates.len()
            || models.critic_optimizers.len() != self.critic_learning_rates.len()
        {
            return Err(SACError::CriticCountMismatch {
                expected: self.critic_learning_rates.len(),
                critics: models.critics.len(),
                optimizers: models.critic_optimizers.len(),
            });
        }
        for critic in models.critics.iter() {
            critic.validate()?;
        }
        let log_alpha_device = match &self.entropy_configuration.kind {
            SACEntropyConfigurationKind::Automatic { .. } => {
                let (Some(log_alpha), Some(_)) =
                    (&mut models.log_alpha, &mut models.alpha_optimizer)
                else {
                    return Err(SACError::MissingAlphaModels);
                };
                if log_alpha.val().dims() != [1] {
                    return Err(SACConfigurationError::InvalidLogAlphaShape.into());
                }
                if log_alpha.val().dtype() != self.dtype {
                    return Err(SACConfigurationError::LogAlphaDType {
                        expected: self.dtype,
                        actual: log_alpha.val().dtype(),
                    }
                    .into());
                }
                if !log_alpha.val().try_into_scalar::<f64>()?.is_finite() {
                    return Err(SACConfigurationError::InvalidLogAlpha.into());
                }
                **log_alpha = log_alpha.clone().train();
                Some(log_alpha.val().device())
            }
            SACEntropyConfigurationKind::Fixed { .. } => {
                if models.log_alpha.is_some() || models.alpha_optimizer.is_some() {
                    return Err(SACError::UnexpectedAlphaModels);
                }
                None
            }
        };
        self.resolve_devices(
            models
                .policy
                .devices()
                .into_iter()
                .chain(models.critics.iter().flat_map(Module::devices))
                .chain(log_alpha_device),
        )
    }

    /// Selects modal environment actions `[batch_size, ...action_shape]` from observations.
    /// Preserves observation structure and dtypes, transfers to the optimization device, and detaches returned actions. Models perform conversions.
    pub fn act_deterministic(
        &mut self,
        policy: &P,
        observations: &OS::Batch,
    ) -> Result<Tensor<A, AS::Kind>, SACError<PE, GE, SE, CE>> {
        let (optimization_device, _) = self.resolve_devices(policy.devices())?;
        self.validate_observations(observations)?;
        policy
            .validate_action_selection(observations)
            .map_err(SACError::SpaceError)?;

        let latent = policy
            .valid()
            .mode(observations.clone().to_device(&optimization_device))
            .map_err(SACError::PolicyError)?;

        self.decode_actions(latent, observations.batch_size(), &optimization_device)
    }

    /// Validates observations against the observation space shape, preserving native dtypes and devices.
    fn validate_observations(
        &self,
        observations: &OS::Batch,
    ) -> Result<(), SACError<PE, GE, SE, CE>> {
        observations.validate().map_err(|error| match error {
            ObservationBatchError::DeviceMismatch => SACError::Device {
                field: "observations",
            },
            other => SACError::ObservationBatchError(other),
        })?;
        let batch_size = observations.batch_size();
        if batch_size == 0 {
            return Err(SACError::EmptyBatch);
        }
        let expected_shape = self.observation_space.shape();
        let actual_shape = observations.item_shape();
        if actual_shape != expected_shape {
            if let (Some(expected_leaf), Some(actual_leaf)) =
                (expected_shape.as_leaf(), actual_shape.as_leaf())
            {
                let mut expected = vec![batch_size];
                expected.extend(expected_leaf);
                let mut actual = vec![batch_size];
                actual.extend(actual_leaf);
                return Err(SACError::Shape {
                    field: "observations",
                    expected,
                    actual,
                });
            }
            return Err(
                SACReplayError::Storage(ReplayStorageError::ShapeTreeMismatch {
                    field: "observations",
                    expected: expected_shape,
                    actual: actual_shape,
                })
                .into(),
            );
        }
        Ok(())
    }

    /// Converts policy samples `[batch_size, ...policy_shape]` of rank L to detached environment actions `[batch_size, ...action_shape]` of rank A.
    /// The action map defines conversions; validates batch, event axes, and optimization device.
    fn decode_actions(
        &self,
        latent: Tensor<L>,
        batch_size: usize,
        optimization_device: &Device,
    ) -> Result<Tensor<A, AS::Kind>, SACError<PE, GE, SE, CE>> {
        let mut policy_shape = vec![batch_size];
        policy_shape.extend(self.action_space.policy_shape());
        if latent.dims().to_vec() != policy_shape {
            return Err(SACError::Shape {
                field: "policy actions",
                expected: policy_shape,
                actual: latent.dims().to_vec(),
            });
        }

        let actions = self
            .action_space
            .tensor_from_neurons(latent)
            .map_err(SACError::SpaceError)?;
        let mut expected = vec![batch_size];
        expected.extend(
            self.action_space
                .shape()
                .as_leaf()
                .ok_or(SACConfigurationError::NonLeafShape)?,
        );
        if actions.dims().to_vec() != expected {
            return Err(SACError::Shape {
                field: "actions",
                expected,
                actual: actions.dims().to_vec(),
            });
        }
        if actions.device() != *optimization_device {
            return Err(SACError::Device { field: "actions" });
        }

        Ok(actions.without_autodiff())
    }

    /// Samples detached environment actions `[batch_size, ...action_shape]` from observations.
    /// Preserves observation structure and dtypes while transferring to the optimization device; models perform input conversions.
    fn stochastic_action(
        &mut self,
        policy: &P,
        observations: &OS::Batch,
    ) -> Result<Tensor<A, AS::Kind>, SACError<PE, GE, SE, CE>> {
        let (optimization_device, _) = self.resolve_devices(policy.devices())?;
        self.validate_observations(observations)?;
        policy
            .validate_action_selection(observations)
            .map_err(SACError::SpaceError)?;

        let latent = policy
            .valid()
            .sample(observations.clone().to_device(&optimization_device))
            .map_err(SACError::PolicyError)?;

        self.decode_actions(latent, observations.batch_size(), &optimization_device)
    }

    /// Selects collection actions `[batch_size, ...action_shape]`: uniform random (or masked
    /// uniform random for policies such as `MaskedLogits`) before `training_start`, otherwise
    /// policy samples.
    fn training_actions(
        &mut self,
        policy: &P,
        observations: &OS::Batch,
    ) -> Result<Tensor<A, AS::Kind>, SACError<PE, GE, SE, CE>> {
        if self.schedule_progress.elapsed_steps() < self.training_start {
            let (optimization_device, _) = self.resolve_devices(policy.devices())?;
            self.validate_observations(observations)?;
            let actions = policy
                .sample_warmup_actions(observations, &self.action_space, &optimization_device)
                .map_err(SACError::SpaceError)?;
            Ok(
                if const { matches!(AS::Kind::KIND, burn::tensor::kind::Kind::Float) } {
                    <DType as Cast<A, AS::Kind>>::cast(actions, self.dtype).without_autodiff()
                } else {
                    actions.without_autodiff()
                },
            )
        } else {
            self.stochastic_action(policy, observations)
        }
    }

    /// Computes detached soft Bellman targets `[batch_size, 1]` from native replay observations, actions, rewards, and Bool termination flags.
    /// Reduces policy candidates after critic aggregation; truncation alone retains bootstrapping. All statistics use dtype and the optimization device.
    fn compute_bellman_targets(
        &self,
        policy: &P,
        critics: &[OnlineTarget<N>],
        log_alpha: Option<&Param<Tensor<1>>>,
        batch: &SACOptimizationBatch<OS::Batch, A, AS::Kind>,
    ) -> Result<Tensor<2>, SACError<PE, GE, SE, CE>> {
        let terms = policy
            .expectation(batch.next_observations.clone(), self.samples)
            .map_err(SACError::PolicyError)?;
        let illegal = policy
            .candidate_mask(&batch.next_observations)
            .map(Tensor::bool_not);
        let actions = terms.actions().clone().without_autodiff();
        let logs =
            mask_illegal_candidates(terms.log_probabilities().clone().detach(), illegal.as_ref())
                .cast(self.dtype);
        let weights = mask_illegal_candidates(terms.weights().clone().detach(), illegal.as_ref())
            .cast(self.dtype);

        let values = critics
            .iter()
            .map(|critic| {
                critic
                    .target()
                    .policy_values(&batch.next_observations, &actions)
                    .map(|v| mask_illegal_candidates(v.detach(), illegal.as_ref()))
                    .map_err(SACError::CriticError)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let values = aggregate_critic_values::<3, 4>(&values, self.aggregation_mode)?;
        validate_critic_dtype(&values, self.dtype)?;

        let alpha = self
            .entropy_configuration
            .alpha_tensor(log_alpha, &logs)
            .ok_or(SACError::MissingAlphaModels)?
            .reshape([1, 1, 1]);
        let next_values = ((values - logs * alpha) * weights)
            .sum_dim(1)
            .squeeze_dim::<2>(1)
            .detach();

        Ok(bellman_targets(
            batch.rewards.clone(),
            batch.terminated.clone(),
            next_values,
            self.gamma,
        )
        .detach())
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "sac.optimize_critics",
            target = "modurl::performance",
            level = "trace",
            skip_all
        )
    )]
    /// Optimizes critics against detached targets `[batch_size, 1]`, returning one detached Float loss `[1]` per critic.
    /// Preserves half mean-squared-error and optional clipping around target-network replay values; all statistics use dtype and the optimization device.
    fn optimize_critics(
        &mut self,
        critics: &mut [OnlineTarget<N>],
        critic_optimizers: &mut [ModuleOptimizer],
        batch: &SACOptimizationBatch<OS::Batch, A, AS::Kind>,
        targets: &Tensor<2>,
        progress: &ScheduleProgress,
    ) -> Result<Vec<Tensor<1>>, SACError<PE, GE, SE, CE>> {
        let mut losses = Vec::with_capacity(critics.len());

        for ((critic, optimizer), schedule) in critics
            .iter_mut()
            .zip(critic_optimizers.iter_mut())
            .zip(self.critic_learning_rates.iter())
        {
            critic.ensure_train();
            let predicted = critic
                .online()
                .replay_values(&batch.observations, &batch.actions)
                .map_err(SACError::CriticError)?;
            validate_critic_dtype(&predicted, self.dtype)?;

            let loss = match self.q_value_clip {
                Some(epsilon) => {
                    let anchor = critic
                        .target()
                        .replay_values(&batch.observations, &batch.actions)
                        .map_err(SACError::CriticError)?
                        .detach();
                    validate_critic_dtype(&anchor, self.dtype)?;
                    clipped_value_loss(predicted, targets.clone().detach(), anchor, epsilon) * 0.5
                }
                None => (predicted - targets.clone().detach()).square().mean() * 0.5,
            };

            let learning_rate = checked_learning_rate(progress.parameter(schedule.as_ref()))
                .ok_or(SACConfigurationError::InvalidLearningRate)?;
            let gradients = GradientsParams::from_grads(loss.clone().backward(), critic.online());
            critic.step_optimizer(optimizer, learning_rate, gradients);
            losses.push(loss.detach());
        }

        Ok(losses)
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "sac.optimize_actor",
            target = "modurl::performance",
            level = "trace",
            skip_all
        )
    )]
    /// Optimizes the policy from replay observations `[batch_size, ...observation_shape]` and fixed entropy metadata `[batch_size, 1]`.
    /// Reduces candidates `[batch_size, candidate_count, 1]` to loss `[1]`; preserves policy/action gradients and excludes critic-parameter gradients.
    fn optimize_actor(
        &mut self,
        policy: &mut P,
        policy_optimizer: &mut ModuleOptimizer,
        critics: &[OnlineTarget<N>],
        log_alpha: Option<&Param<Tensor<1>>>,
        batch: &SACOptimizationBatch<OS::Batch, A, AS::Kind>,
        progress: &ScheduleProgress,
    ) -> Result<SACActorUpdate, SACError<PE, GE, SE, CE>> {
        let learning_rate =
            checked_learning_rate(progress.parameter(self.policy_learning_rate.as_ref()))
                .ok_or(SACConfigurationError::InvalidLearningRate)?;
        *policy = policy.clone().train();
        let terms = policy
            .expectation(batch.observations.clone(), self.samples)
            .map_err(SACError::PolicyError)?;

        let illegal = policy
            .candidate_mask(&batch.observations)
            .map(Tensor::bool_not);
        let values = critics
            .iter()
            .map(|critic| {
                critic
                    .online()
                    .actor_values(&batch.observations, terms.actions())
                    .map(|v| mask_illegal_candidates(v, illegal.as_ref()))
                    .map_err(SACError::CriticError)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let values = aggregate_critic_values::<3, 4>(&values, self.aggregation_mode)?;
        let logs = mask_illegal_candidates(terms.log_probabilities().clone(), illegal.as_ref())
            .cast(self.dtype);
        let weights =
            mask_illegal_candidates(terms.weights().clone(), illegal.as_ref()).cast(self.dtype);
        validate_critic_dtype(&values, self.dtype)?;

        let alpha = self
            .entropy_configuration
            .alpha_tensor(log_alpha, &logs)
            .ok_or(SACError::MissingAlphaModels)?
            .reshape([1, 1, 1]);
        let base_loss = ((logs.clone() * alpha - values.clone()) * weights.clone())
            .sum_dim(1)
            .mean();

        let entropy = -(logs.clone() * weights.clone())
            .sum_dim(1)
            .squeeze_dim::<2>(1);
        let entropy_change_loss = self.entropy_change_penalty.map(|coefficient| {
            sac_entropy_change_loss(
                &entropy,
                &batch.collection_policy_entropies,
                &batch.entropy_change_weights,
                coefficient,
            )
        });
        let loss = entropy_change_loss
            .as_ref()
            .map_or(base_loss.clone(), |penalty| base_loss + penalty.clone());

        let gradients = GradientsParams::from_grads(loss.clone().backward(), policy);
        *policy = policy_optimizer.step(learning_rate, policy.clone(), gradients);

        Ok(SACActorUpdate {
            loss: loss.detach(),
            entropy_change_loss: entropy_change_loss.map(Tensor::detach),
            log_probabilities: logs.detach(),
            weights: weights.detach(),
            q_values: values.detach(),
        })
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "sac.optimize_temperature",
            target = "modurl::performance",
            level = "trace",
            skip_all
        )
    )]
    /// Optimizes log alpha `[1]` from detached candidate statistics `[batch_size, candidate_count, 1]` and native observations.
    /// Reduces candidates to the entropy constraint `[batch_size, 1]` and loss `[1]`; only log alpha receives gradients.
    #[allow(clippy::too_many_arguments)]
    fn optimize_temperature(
        &mut self,
        policy: &P,
        log_alpha: Option<&mut Param<Tensor<1>>>,
        alpha_optimizer: Option<&mut ModuleOptimizer>,
        observations: &OS::Batch,
        log_probabilities: &Tensor<3>,
        weights: &Tensor<3>,
        progress: &ScheduleProgress,
    ) -> Result<SACTemperatureUpdate, SACError<PE, GE, SE, CE>> {
        match &self.entropy_configuration.kind {
            SACEntropyConfigurationKind::Automatic {
                learning_rate,
                target_entropy_schedule,
            } => {
                let (Some(log_alpha), Some(optimizer)) = (log_alpha, alpha_optimizer) else {
                    return Err(SACError::MissingAlphaModels);
                };
                let learning_rate =
                    checked_learning_rate(progress.parameter(learning_rate.as_ref()))
                        .ok_or(SACConfigurationError::InvalidLearningRate)?;
                let expected = (log_probabilities.clone() * weights.clone())
                    .sum_dim(1)
                    .squeeze_dim::<2>(1)
                    .detach();

                let target = match target_entropy_schedule {
                    Some(schedule) => self.schedule_progress.parameter(schedule.as_ref()),
                    None => match policy
                        .sac_default_target_entropy(observations)
                        .map_err(SACError::SpaceError)?
                    {
                        Some(target) => target,
                        None => policy
                            .default_target_entropy(observations.clone())
                            .map_err(SACError::PolicyError)?,
                    },
                };
                if !target.is_finite() {
                    return Err(SACConfigurationError::InvalidTargetEntropySchedule.into());
                }

                let loss = sac_alpha_loss(&log_alpha.val(), &expected, target);
                let gradients = GradientsParams::from_grads(loss.clone().backward(), log_alpha);
                *log_alpha = optimizer.step(learning_rate, log_alpha.clone(), gradients);

                Ok(SACTemperatureUpdate {
                    loss: Some(loss.detach()),
                    target_entropy: Some(target),
                })
            }
            SACEntropyConfigurationKind::Fixed { .. } => Ok(SACTemperatureUpdate {
                loss: None,
                target_entropy: None,
            }),
        }
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "sac.optimize",
            target = "modurl::performance",
            skip_all,
            fields(collection_timestep)
        )
    )]
    fn optimize(
        &mut self,
        models: &mut SACModels<'_, P, N>,
        optimization_device: &Device,
        collection_timestep: usize,
    ) -> Result<(), SACError<PE, GE, SE, CE>> {
        let Some(replay) = self.replay.as_ref() else {
            return Ok(());
        };
        if !replay.can_sample() {
            return Ok(());
        }

        let mut batch = replay.sample()?;
        batch.observations = batch.observations.to_device(optimization_device);
        batch.next_observations = batch.next_observations.to_device(optimization_device);
        batch.actions = batch.actions.to_device(optimization_device);
        batch.terminated = transfer_bool_tensor(batch.terminated, optimization_device);
        batch.rewards = batch.rewards.to_device(optimization_device);
        batch.collection_policy_entropies = batch
            .collection_policy_entropies
            .to_device(optimization_device);
        batch.entropy_change_weights = batch.entropy_change_weights.to_device(optimization_device);

        let targets = self.compute_bellman_targets(
            models.policy,
            models.critics,
            models.log_alpha.as_deref(),
            &batch,
        )?;
        let mut progress = self.schedule_progress;
        progress.set_elapsed_steps(collection_timestep);
        let critic_losses = self.optimize_critics(
            models.critics,
            models.critic_optimizers,
            &batch,
            &targets,
            &progress,
        )?;
        let actor = self.optimize_actor(
            models.policy,
            models.policy_optimizer,
            models.critics,
            models.log_alpha.as_deref(),
            &batch,
            &progress,
        )?;
        let temperature = self.optimize_temperature(
            models.policy,
            models.log_alpha.as_deref_mut(),
            models.alpha_optimizer.as_deref_mut(),
            &batch.observations,
            &actor.log_probabilities,
            &actor.weights,
            &progress,
        )?;

        for critic in models.critics.iter_mut() {
            critic.polyak_update(self.tau)?;
        }

        let alpha = self
            .entropy_configuration
            .alpha_tensor(models.log_alpha.as_deref(), &actor.log_probabilities)
            .ok_or(SACError::MissingAlphaModels)?;

        self.logger.log_update(&SACLogEntry {
            critic_losses,
            actor_loss: actor.loss,
            alpha_loss: temperature.loss,
            entropy_change_loss: actor.entropy_change_loss,
            target_entropy: temperature.target_entropy,
            alpha,
            bellman_targets: targets,
            policy_log_probabilities: actor.log_probabilities,
            policy_weights: actor.weights,
            policy_q_values: actor.q_values,
            replay_rewards: batch.rewards,
            update_index: self.optimization_steps,
            collection_timestep,
        });

        self.optimization_steps += 1;
        Ok(())
    }

    /// Computes detached collection entropy `[environment_count, 1]` from native observation batches.
    /// Random warmup actions receive zero entropy and zero penalty weight. Statistics use compute dtype; observations retain native structure and dtypes.
    fn collection_entropy_metadata(
        &self,
        policy: &P,
        optimization_device: &Device,
        storage_device: &Device,
        observations: &OS::Batch,
        environment_count: usize,
        random_actions: bool,
    ) -> Result<SACCollectionEntropy, SACError<PE, GE, SE, CE>> {
        if self.entropy_change_penalty.is_none() || random_actions {
            return Ok(SACCollectionEntropy {
                values: Tensor::zeros([environment_count, 1], (storage_device, self.dtype)),
                change_weight: 0.0,
            });
        }

        let terms = policy
            .expectation(
                observations.clone().to_device(optimization_device),
                self.samples,
            )
            .map_err(SACError::PolicyError)?;
        let illegal = policy.candidate_mask(observations).map(Tensor::bool_not);
        let logs = mask_illegal_candidates(terms.log_probabilities().clone(), illegal.as_ref())
            .cast(self.dtype);
        let weights =
            mask_illegal_candidates(terms.weights().clone(), illegal.as_ref()).cast(self.dtype);
        let values = -(logs * weights).sum_dim(1).squeeze_dim::<2>(1).detach();

        Ok(SACCollectionEntropy {
            values,
            change_weight: 1.0,
        })
    }

    /// Resets the environment and validates observations.
    /// Preserves native observation structure, dtypes, and devices. Each learn call starts a new collection sequence.
    fn prepare_replay_collection(
        &mut self,
        env: &mut dyn MultiGym<I, A, Error = GE, ActionSpace = AS, ObservationSpace = OS>,
    ) -> Result<OS::Batch, SACError<PE, GE, SE, CE>> {
        let count = env.num_envs();
        self.validate_replay_environment_count(count)?;
        let observations = env.reset().map_err(SACError::GymError)?;
        self.validate_observations(&observations)?;
        if observations.batch_size() != count {
            return Err(SACError::Shape {
                field: "environment observations",
                expected: vec![count],
                actual: vec![observations.batch_size()],
            });
        }

        Ok(observations)
    }

    /// Checks that replay can collect the configured number of environments.
    fn validate_replay_environment_count(
        &mut self,
        count: usize,
    ) -> Result<(), SACError<PE, GE, SE, CE>> {
        if let Some(replay) = self.replay.as_mut() {
            replay.validate_environment_count(count)?;
        } else {
            validate_replay_alignment(self.replay_capacity, count).map_err(SACReplayError::from)?;
        }
        Ok(())
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "sac.collect_transitions",
            target = "modurl::performance",
            skip_all
        )
    )]
    /// Collects one environment batch into replay and replaces observations with the next collection batch.
    /// Preserves native observations and terminal targets. Returns detached collection rewards `[num_envs, 1]` and episode statistics.
    fn collect_transitions(
        &mut self,
        policy: &P,
        optimization_device: &Device,
        storage_device: &Device,
        env: &mut dyn MultiGym<I, A, Error = GE, ActionSpace = AS, ObservationSpace = OS>,
        observations: &mut OS::Batch,
        episodes: &mut SACEpisodeTracker,
    ) -> Result<SACCollectionLogEntry<I>, SACError<PE, GE, SE, CE>> {
        let actions = self.training_actions(policy, observations)?;

        let step = env.step(actions.clone()).map_err(SACError::GymError)?;
        self.validate_timestep(observations, &actions, &step)?;
        let stored = self.store_timestep(
            policy,
            optimization_device,
            storage_device,
            observations,
            actions,
            step,
            episodes,
        )?;
        *observations = stored.next_observations;
        Ok(stored.log_entry)
    }

    /// Validates observation, action, and step shapes before collection.
    fn validate_timestep(
        &self,
        observations: &OS::Batch,
        actions: &Tensor<A, AS::Kind>,
        step: &MultiGymStepInfo<I, OS::Batch>,
    ) -> Result<usize, SACError<PE, GE, SE, CE>> {
        let count = observations.batch_size();
        for (field, actual) in [
            ("observations", observations.batch_size()),
            ("training actions", actions.dims()[0]),
            ("termination flags", step.terminated.len()),
            ("truncation flags", step.truncated.len()),
            ("terminal observations", step.terminal_observations.len()),
            ("environment infos", step.infos.len()),
            ("environment observations", step.observations.batch_size()),
            ("environment rewards", step.rewards.dims()[0]),
        ] {
            if actual != count {
                return Err(
                    SACReplayError::Storage(ReplayStorageError::BatchLengthMismatch {
                        field,
                        expected: count,
                        actual,
                    })
                    .into(),
                );
            }
        }

        self.validate_observations(observations)?;
        self.validate_observations(&step.observations)?;
        if step.rewards.dims() != [count, 1] {
            return Err(SACError::Shape {
                field: "environment rewards",
                expected: vec![count, 1],
                actual: step.rewards.dims().to_vec(),
            });
        }

        Ok(count)
    }

    /// Stores one already-validated transition with action shape `[num_envs, ...action_shape]`.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn store_timestep(
        &mut self,
        policy: &P,
        optimization_device: &Device,
        storage_device: &Device,
        observations: &OS::Batch,
        actions: Tensor<A, AS::Kind>,
        step: MultiGymStepInfo<I, OS::Batch>,
        episodes: &mut SACEpisodeTracker,
    ) -> Result<SACStoredTimestep<I, OS::Batch>, SACError<PE, GE, SE, CE>> {
        let count = observations.batch_size();
        let first_timestep = self.schedule_progress.elapsed_steps();
        let transition_next_observations =
            step.transition_next_observations()
                .map_err(|error| match error {
                    ObservationBatchError::ShapeMismatch {
                        expected, actual, ..
                    } => SACError::Shape {
                        field: "terminal observations",
                        expected,
                        actual,
                    },
                    ObservationBatchError::DTypeMismatch {
                        expected, actual, ..
                    } => SACError::DType {
                        field: "terminal observations",
                        expected,
                        actual,
                    },
                    ObservationBatchError::DeviceMismatch => SACError::Device {
                        field: "terminal observations",
                    },
                    other => SACError::ObservationBatchError(other),
                })?;
        let entropy = self.collection_entropy_metadata(
            policy,
            optimization_device,
            storage_device,
            observations,
            count,
            first_timestep < self.training_start,
        )?;
        let MultiGymStepInfo {
            observations: next_observations,
            rewards,
            infos,
            terminated,
            truncated,
            ..
        } = step;

        let reward_values = if self.logger.is_some() {
            Some(
                rewards
                    .clone()
                    .try_into_data_as::<f32>()?
                    .try_to_vec::<f32>()
                    .map_err(TensorReadError::from)?,
            )
        } else {
            None
        };
        let action_dtype = actions.dtype();
        let insert = SACReplayInsert {
            observations: observations.clone(),
            next_observations: transition_next_observations,
            actions,
            rewards: rewards.clone(),
            terminated: Tensor::<2, Bool>::from_data(
                TensorData::new(terminated.clone(), [count, 1]),
                storage_device,
            ),
            collection_policy_entropies: entropy.values,
            entropy_change_weights: Tensor::full(
                [count, 1],
                entropy.change_weight,
                (storage_device, self.dtype),
            ),
            truncated: Tensor::from_data(
                TensorData::new(truncated.clone(), [count, 1]),
                storage_device,
            ),
        };
        if let Some(replay) = self.replay.as_mut() {
            replay.insert(insert)?;
        } else {
            let storage = SACReplayStorage::builder()
                .sample_observation(observations)
                .expected_observation_shape(self.observation_space.shape())
                .action_shape(space_storage_shape::<A>(
                    "action",
                    self.action_space.shape(),
                    self.replay_capacity,
                )?)
                .action_dtype(action_dtype)
                .environment_count(count)
                .dtype(self.dtype)
                .device(storage_device.clone())
                .build()?;
            let mut replay = SACReplay::new(storage, self.batch_size);
            replay.insert(insert)?;
            self.replay = Some(replay);
        }

        let mut completed_episodes = Vec::new();
        if let Some(reward_values) = reward_values {
            for (index, reward) in reward_values.into_iter().enumerate() {
                if let Some(entry) = episodes.record(
                    index,
                    reward,
                    terminated[index],
                    truncated[index],
                    first_timestep.saturating_add(index + 1),
                ) {
                    completed_episodes.push(entry);
                }
            }
        }

        self.schedule_progress.advance_steps(count);

        Ok(SACStoredTimestep {
            next_observations,
            log_entry: SACCollectionLogEntry {
                collection_rewards: rewards.detach(),
                infos,
                collection_timestep: self.schedule_progress.elapsed_steps(),
                completed_episodes,
                replay_len: self.replay.as_ref().map_or(0, SACReplay::len),
            },
        })
    }

    /// Attempts one replay update per collected transition after the training threshold.
    /// Uses cumulative collection timesteps and preserves critic, actor, temperature, and target update order.
    fn train_on_collected_transitions(
        &mut self,
        models: &mut SACModels<'_, P, N>,
        optimization_device: &Device,
        first_timestep: usize,
        collected_timesteps: usize,
    ) -> Result<(), SACError<PE, GE, SE, CE>> {
        for offset in 1..=collected_timesteps {
            let collection_timestep = first_timestep.saturating_add(offset);
            if collection_timestep >= self.training_start {
                self.optimize(models, optimization_device, collection_timestep)?;
            }
        }
        Ok(())
    }
}

impl<P, N, OS, AS, GE, I, const A: usize, const L: usize, const C: usize> Agent<I, A>
    for SACAgent<
        '_,
        SACModelGroup<P, N, OS::Batch, Tensor<A, AS::Kind>, Tensor<L>, Tensor<C, AS::Kind>>,
        OS,
        AS,
        GE,
        I,
        A,
    >
where
    OS: ObservationSpace,
    AS: ActionMap<L, A>,
    AS::Kind: Autodiff,
    Tensor<A, AS::Kind>: NextRank<Next = Tensor<C, AS::Kind>>,
    DType: Cast<A, AS::Kind, OutputKind = AS::Kind>,
    P: Module + SACPolicy<AS, A, L, C, Observation = OS::Batch, CandidateKind = AS::Kind>,
    N: ActionValueCriticNetwork<OS::Batch, A, C, ActionKind = AS::Kind>,
    P::Error: Debug,
    N::Error: Debug,
    AS::Error: Debug,
    GE: Debug,
{
    type Error = SACError<P::Error, GE, AS::Error, N::Error>;
    type Env<'e> = dyn MultiGym<I, A, Error = GE, ActionSpace = AS, ObservationSpace = OS> + 'e;
    type ActionSpace = AS;
    type ObservationSpace = OS;
    type ActContext<'c> = ();
    type TrainingActions = Tensor<A, AS::Kind>;
    type ActModels<'m>
        = &'m P
    where
        Self: 'm;
    type TrainModels<'m>
        = SACModels<'m, P, N>
    where
        Self: 'm;

    /// Selects detached rank-A collection actions `[batch_size, ...action_shape]` from native observations.
    /// Uses uniform random actions before `training_start`, then policy samples; preserves observation structure and dtypes.
    fn act_for_training<'m>(
        &mut self,
        models: &'m P,
        observations: &OS::Batch,
        _context: &mut Self::ActContext<'_>,
    ) -> Result<Tensor<A, AS::Kind>, Self::Error>
    where
        Self: 'm,
    {
        self.training_actions(models, observations)
    }

    /// Maps observations to stochastic policy actions `[batch_size, ...action_shape]`; never uses warmup random actions.
    fn act<'m>(
        &mut self,
        models: &'m P,
        observations: &OS::Batch,
        _context: &mut Self::ActContext<'_>,
    ) -> Result<Tensor<A, AS::Kind>, Self::Error>
    where
        Self: 'm,
    {
        self.stochastic_action(models, observations)
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "sac.learn",
            target = "modurl::performance",
            skip_all,
            fields(num_timesteps)
        )
    )]
    /// Trains with native observation batches, rank-A environment action batches, and rewards `[num_envs, 1]`.
    /// Preserves terminal targets and native observation structure and dtypes.
    /// Resets the environment for each call, retains replay, and attempts one update per eligible collected transition.
    fn learn<'m>(
        &mut self,
        mut models: SACModels<'m, P, N>,
        env: &mut Self::Env<'_>,
        num_timesteps: usize,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        let (optimization_device, storage_device) = self.validate_train_models(&mut models)?;
        self.timestep_episodes = None;
        let mut elapsed_timesteps = 0;
        let mut next_observations = self.prepare_replay_collection(env)?;
        self.schedule_progress.default_horizon(num_timesteps);
        let mut episodes = SACEpisodeTracker::new(env.num_envs());

        while elapsed_timesteps < num_timesteps {
            let first_timestep = self.schedule_progress.elapsed_steps();
            let collection = self.collect_transitions(
                models.policy,
                &optimization_device,
                &storage_device,
                env,
                &mut next_observations,
                &mut episodes,
            )?;
            let collected_timesteps = collection.collection_rewards.dims()[0];
            elapsed_timesteps += collected_timesteps;
            self.train_on_collected_transitions(
                &mut models,
                &optimization_device,
                first_timestep,
                collected_timesteps,
            )?;
            self.logger.log_collection(&collection);
        }
        Ok(())
    }

    /// Stores a caller-collected batch of transitions with action shape `[num_envs, ...action_shape]`.
    /// Schedules need `training_horizon`.
    fn learn_from_timesteps<'m>(
        &mut self,
        mut models: SACModels<'m, P, N>,
        observations: &OS::Batch,
        actions: Tensor<A, AS::Kind>,
        step: MultiGymStepInfo<I, OS::Batch>,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        let (optimization_device, storage_device) = self.validate_train_models(&mut models)?;
        self.validate_replay_environment_count(observations.batch_size())?;
        let count = self.validate_timestep(observations, &actions, &step)?;
        let mut episodes = match self.timestep_episodes.take() {
            Some(episodes) if episodes.returns.len() == count => episodes,
            _ => SACEpisodeTracker::new(count),
        };
        let result = (|| {
            let first_timestep = self.schedule_progress.elapsed_steps();
            let collection = self.store_timestep(
                models.policy,
                &optimization_device,
                &storage_device,
                observations,
                actions,
                step,
                &mut episodes,
            )?;
            let collected_timesteps = collection.log_entry.collection_rewards.dims()[0];
            self.train_on_collected_transitions(
                &mut models,
                &optimization_device,
                first_timestep,
                collected_timesteps,
            )?;
            if let Some(logger) = &mut self.logger {
                logger.log_collection(&collection.log_entry);
            }
            Ok(())
        })();
        self.timestep_episodes = Some(episodes);
        result
    }
}

/// Validates SAC critic count, replay sizes, training dtype, and tuning ranges before allocating agent storage.
#[bon::builder]
fn validate_sac_configuration(
    critic_count: usize,
    replay_capacity: usize,
    batch_size: usize,
    samples: usize,
    gamma: f64,
    tau: f64,
    actor_learning_rate: f64,
    dtype: DType,
    entropy_change_penalty: Option<f64>,
    q_value_clip: Option<f64>,
    training_horizon: Option<usize>,
) -> Result<(), SACConfigurationError> {
    if critic_count == 0 {
        return Err(SACConfigurationError::NoCritics);
    }

    if replay_capacity == 0 {
        return Err(SACConfigurationError::ZeroReplayCapacity);
    }

    if batch_size == 0 {
        return Err(SACConfigurationError::ZeroBatchSize);
    }

    if samples == 0 {
        return Err(SACConfigurationError::ZeroSamples);
    }

    if replay_capacity < batch_size {
        return Err(SACConfigurationError::ReplayCapacityBelowBatchSize);
    }

    if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
        return Err(SACConfigurationError::InvalidGamma);
    }

    if !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
        return Err(SACConfigurationError::InvalidTau);
    }

    if checked_learning_rate(actor_learning_rate).is_none() {
        return Err(SACConfigurationError::InvalidLearningRate);
    }

    if !dtype.is_float() {
        return Err(SACConfigurationError::InvalidDType(dtype));
    }

    if entropy_change_penalty.is_some_and(|value| !value.is_finite() || value < 0.0) {
        return Err(SACConfigurationError::InvalidEntropyChangePenalty);
    }

    if q_value_clip.is_some_and(|value| !value.is_finite() || value <= 0.0) {
        return Err(SACConfigurationError::InvalidQValueClip);
    }

    if training_horizon == Some(0) {
        return Err(SACConfigurationError::ZeroTrainingHorizon);
    }

    Ok(())
}

/// Validates that every leaf in an observation shape tree has nonempty dimensions.
fn validate_observation_shape(shape: &Shape) -> Result<(), SACConfigurationError> {
    match shape {
        Shape::Leaf(dims) => {
            if dims.contains(&0) {
                Err(SACConfigurationError::EmptySpace)
            } else {
                Ok(())
            }
        }
        Shape::Tuple(children) => {
            if children.is_empty() {
                return Err(SACConfigurationError::EmptySpace);
            }
            for child in children {
                validate_observation_shape(child)?;
            }
            Ok(())
        }
    }
}

/// Adds a capacity axis to an event shape, returning `[capacity, ...event_shape]` of rank R.
/// Validates the runtime event-axis count and nonempty event dimensions; performs no tensor conversion.
fn space_storage_shape<const R: usize>(
    field: &'static str,
    event_shape: Shape,
    capacity: usize,
) -> Result<[usize; R], SACConfigurationError> {
    const {
        assert!(R >= 2, "space storage needs capacity and event axes");
    }
    let event_shape = event_shape
        .as_leaf()
        .ok_or(SACConfigurationError::NonLeafShape)?;
    if event_shape.contains(&0) {
        return Err(SACConfigurationError::EmptySpace);
    }
    let actual = event_shape.len();
    let mut shape = vec![capacity];
    shape.extend(event_shape);
    shape
        .try_into()
        .map_err(|_| SACConfigurationError::SpaceRank {
            field,
            expected: R - 1,
            actual,
        })
}

/// Requires rank-D Float critic outputs to use the training dtype, preserving shape, device, and gradients.
fn validate_critic_dtype<PE, GE, SE, CE, const D: usize>(
    values: &Tensor<D>,
    dtype: DType,
) -> Result<(), SACError<PE, GE, SE, CE>> {
    if values.dtype() != dtype {
        return Err(SACError::DType {
            field: "critic values",
            expected: dtype,
            actual: values.dtype(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
