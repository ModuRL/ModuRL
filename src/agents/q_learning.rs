use bon::bon;
use burn::{
    module::Module,
    optim::{GradientsParams, ModuleOptimizer},
    tensor::{
        Bool, DType, Device, IndexingUpdateOp, Int, IntDType, Tensor, TensorData, TensorReadError,
    },
};
use rand::{Rng, RngExt, SeedableRng, rngs::StdRng};
use std::{marker::PhantomData, sync::Arc};

use crate::{
    agents::{ReplayDeviceState, checked_learning_rate, online_target::OnlineTarget},
    buffers::experience_replay::{
        AlignedObservationReplay, ExperienceReplay, ExperienceReplayError, ReplayStorage,
        ReplayStorageError, TensorReplayColumn, replay_index_tensor, validate_replay_alignment,
    },
    gym::{MultiGym, MultiGymStepInfo},
    models::{DuelingMLP, Forward, MLP, MaskedLogits},
    observation_batch::{LegalActionMaskedObservation, ObservationBatch, ObservationBatchError},
    parameter_schedule::{
        LinearSchedule, ParameterSchedule, ScheduleProgress, ScheduleProgressError,
    },
    spaces::{ActionSpace, Discrete, ObservationSpace, Shape, SpaceError},
    tensor_operations::transfer_bool_tensor,
};

pub mod ddqn;
pub mod dqn;

/// Borrowed Q-network pair and optimizer passed into `learn` / `learn_from_timesteps`.
#[derive(bon::Builder)]
pub struct QModels<'m, M: Module> {
    pub(crate) network: &'m mut OnlineTarget<M>,
    pub(crate) optimizer: &'m mut ModuleOptimizer,
}

/// Q-network mapping observation batches `O` to per-action Q-values `[batch_size, action_count]`
/// and supplying random exploration actions during epsilon-greedy selection.
///
/// Most models only need the empty default implementation (`impl QNetwork<MyObs> for MyNet {}`),
/// which samples uniformly over all discrete actions. Wrappers such as [`MaskedLogits`] override
/// [`QNetwork::sample_random_actions`] so random exploration stays within the legal actions.
pub trait QNetwork<O: ObservationBatch = Tensor<2>>:
    Module + Forward<O, Output = Tensor<2>>
{
    /// Samples random U32 actions `[batch_size, 1]` for `observations` on `observations.device()`.
    fn sample_random_actions(
        &self,
        observations: &O,
        action_space: &Discrete,
    ) -> Result<Tensor<2, Int>, SpaceError> {
        action_space
            .sample_batch(observations.batch_size(), &observations.device())
            .map(|actions| actions.cast(DType::U32))
    }
}

impl QNetwork<Tensor<2>> for MLP {}
impl QNetwork<Tensor<2>> for DuelingMLP {}

impl<M, O> QNetwork<LegalActionMaskedObservation<O>> for MaskedLogits<M>
where
    O: ObservationBatch,
    MaskedLogits<M>: Module,
    M: Forward<O, Output = Tensor<2>>,
{
    /// Samples random U32 actions `[batch_size, 1]` uniformly over the legal actions in `observations.legal_action_mask`.
    fn sample_random_actions(
        &self,
        observations: &LegalActionMaskedObservation<O>,
        action_space: &Discrete,
    ) -> Result<Tensor<2, Int>, SpaceError> {
        action_space.sample_batch_masked(&observations.legal_action_mask)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum QLearningConfigurationError {
    #[error("reading Q-learning configuration failed: {0}")]
    Tensor(#[from] TensorReadError),
    #[error("Q-network parameters must share one device")]
    ModelDevice,
    #[error("replay capacity must be nonzero")]
    ZeroReplayCapacity,
    #[error("batch size must be nonzero")]
    ZeroBatchSize,
    #[error("target update interval must be nonzero")]
    ZeroTargetUpdateInterval,
    #[error("update frequency must be nonzero")]
    ZeroUpdateFrequency,
    #[error("training horizon must be nonzero")]
    ZeroTrainingHorizon,
    #[error("replay capacity must be at least the batch size")]
    ReplayCapacityBelowBatchSize,
    #[error("gamma must be finite and in 0..=1")]
    InvalidGamma,
    #[error("epsilon schedule values must be finite and in 0..=1")]
    InvalidEpsilon,
    #[error("learning rate must be finite and positive")]
    InvalidLearningRate,
}

/// Q-learning replay storage failures.
#[derive(Debug, thiserror::Error)]
pub enum QLearningReplayError {
    #[error("replay storage failed: {0}")]
    Storage(#[from] ReplayStorageError),
}

#[derive(Debug, thiserror::Error)]
pub enum QAgentError<GE, ME>
where
    GE: std::fmt::Debug,
    ME: std::fmt::Debug,
{
    #[error("Q-learning tensor operation failed: {0}")]
    TensorError(#[from] TensorReadError),
    #[error("Q-learning model failed: {0}")]
    ModelError(#[source] ME),
    #[error("Q-network output dtype {q_values:?} must match environment reward dtype {reward:?}")]
    QRewardDTypeMismatch { q_values: DType, reward: DType },
    #[error("replay storage failed: {0}")]
    ReplayStorageError(#[source] QLearningReplayError),
    #[error("invalid Q-learning configuration: {0}")]
    ConfigurationError(#[source] QLearningConfigurationError),
    #[error("gym failed: {0}")]
    GymError(#[source] GE),
    #[error("space operation failed: {0}")]
    SpaceError(#[from] SpaceError),
    #[error("observation batch operation failed: {0}")]
    ObservationBatchError(#[from] ObservationBatchError),
}

impl<GE, ME> From<std::convert::Infallible> for QAgentError<GE, ME>
where
    GE: std::fmt::Debug,
    ME: std::fmt::Debug,
{
    fn from(error: std::convert::Infallible) -> Self {
        match error {}
    }
}

impl<GE, ME> From<ReplayStorageError> for QAgentError<GE, ME>
where
    GE: std::fmt::Debug,
    ME: std::fmt::Debug,
{
    fn from(error: ReplayStorageError) -> Self {
        Self::ReplayStorageError(error.into())
    }
}

impl<GE, ME> From<ExperienceReplayError<QLearningReplayError>> for QAgentError<GE, ME>
where
    GE: std::fmt::Debug,
    ME: std::fmt::Debug,
{
    fn from(error: ExperienceReplayError<QLearningReplayError>) -> Self {
        Self::ReplayStorageError(match error {
            ExperienceReplayError::ExperienceError(error) => error,
            ExperienceReplayError::InsertionExceedsCapacity { capacity, inserted } => {
                ReplayStorageError::InsertionExceedsCapacity { capacity, inserted }.into()
            }
        })
    }
}

impl<GE, ME> From<QLearningConfigurationError> for QAgentError<GE, ME>
where
    GE: std::fmt::Debug,
    ME: std::fmt::Debug,
{
    fn from(err: QLearningConfigurationError) -> Self {
        Self::ConfigurationError(err)
    }
}

pub struct QLogEntry {
    /// Float loss `[1]` in the environment reward dtype on the optimization device.
    pub loss: Tensor<1>,
    pub epsilon: f64,
    pub learning_rate: f64,
    /// Selected Float Q values `[batch_size, 1]` matching the environment reward dtype.
    pub q_values: Tensor<2>,
    /// Sampled Float rewards `[batch_size, 1]` in the environment reward dtype.
    pub replay_rewards: Tensor<2>,
    pub update_index: usize,
    pub collection_timestep: usize,
}

pub struct QCollectionLogEntry<I = ()> {
    /// Fresh Float rewards `[num_envs, 1]` with the environment's dtype and device.
    pub collection_rewards: Tensor<2>,
    pub infos: Vec<I>,
    pub epsilon: f64,
    pub collection_timestep: usize,
    pub completed_episodes: Vec<QEpisodeLogEntry>,
}

pub struct QEpisodeLogEntry {
    pub environment_index: usize,
    pub episode_return: f32,
    pub episode_length: usize,
    pub terminated: bool,
    pub truncated: bool,
    pub collection_timestep: usize,
}

struct QEpisodeTracker {
    returns: Vec<f32>,
    lengths: Vec<usize>,
}

impl QEpisodeTracker {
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
    ) -> Option<QEpisodeLogEntry> {
        self.returns[environment_index] += reward;
        self.lengths[environment_index] += 1;
        if !terminated && !truncated {
            return None;
        }

        let entry = QEpisodeLogEntry {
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

pub(crate) trait QLearningLogger<I = ()> {
    fn log_update(&mut self, entry: &QLogEntry);

    fn log_collection(&mut self, entry: &QCollectionLogEntry<I>);
}

pub(crate) trait QLearningTarget {
    fn requires_online_next_q_values() -> bool;

    /// Computes Float targets `[batch_size, 1]` from Float rewards and Bool termination flags `[batch_size, 1]`.
    /// Q tensors use `[batch_size, action_count]` on the reward device and in the reward dtype.
    /// Truncation alone must not set the termination flags. The caller detaches returned targets.
    fn target_q_values(
        rewards: &Tensor<2>,
        next_terminated: &Tensor<2, Bool>,
        online_next_q_values: Option<&Tensor<2>>,
        target_next_q_values: &Tensor<2>,
        gamma: f64,
    ) -> Tensor<2>;
}

struct QLearningBatch<B: ObservationBatch> {
    observations: B,
    next_observations: B,
    actions: Tensor<2, Int>,
    rewards: Tensor<2>,
    next_terminated: Tensor<2, Bool>,
}

struct QLearningInsert<B: ObservationBatch> {
    observations: B,
    next_observations: B,
    actions: Tensor<2, Int>,
    rewards: Tensor<2>,
    next_terminated: Tensor<2, Bool>,
    next_truncated: Tensor<2, Bool>,
}

struct QLearningReplayStorage<B: ObservationBatch> {
    observations: Option<AlignedObservationReplay<B>>,
    actions: TensorReplayColumn<2, Int>,
    rewards: Option<TensorReplayColumn<2>>,
    next_terminated: TensorReplayColumn<2, Bool>,
    capacity: usize,
    expected_observation_shape: Shape,
    device: Device,
}

fn validate_observation_item_shape(
    field: &'static str,
    expected: &Shape,
    actual: &Shape,
    batch_size: usize,
) -> Result<(), ReplayStorageError> {
    if actual == expected {
        return Ok(());
    }
    if let (Shape::Leaf(expected_dims), Shape::Leaf(actual_dims)) = (expected, actual) {
        let mut expected_full = Vec::with_capacity(expected_dims.len() + 1);
        expected_full.push(batch_size);
        expected_full.extend_from_slice(expected_dims);
        let mut actual_full = Vec::with_capacity(actual_dims.len() + 1);
        actual_full.push(batch_size);
        actual_full.extend_from_slice(actual_dims);
        return Err(ReplayStorageError::ShapeMismatch {
            field,
            expected: expected_full,
            actual: actual_full,
        });
    }
    Err(ReplayStorageError::ShapeTreeMismatch {
        field,
        expected: expected.clone(),
        actual: actual.clone(),
    })
}

impl<B: ObservationBatch> QLearningReplayStorage<B> {
    /// Configures observation storage `[capacity, ...item_shape]`, Int actions `[capacity, 1]`, and scalar statistics `[capacity, 1]`.
    /// The first batch selects the observation and reward dtypes. All stored experience has no autodiff graph.
    fn new(capacity: usize, expected_observation_shape: Shape, device: Device) -> Self {
        Self {
            observations: None,
            actions: TensorReplayColumn::new([capacity, 1], (&device, DType::U32)),
            rewards: None,
            next_terminated: TensorReplayColumn::new([capacity, 1], &device),
            capacity,
            expected_observation_shape,
            device,
        }
    }

    fn validate_environment_count(
        &self,
        environment_count: usize,
    ) -> Result<(), ReplayStorageError> {
        if let Some(observations) = &self.observations {
            observations.validate_environment_count(environment_count)
        } else {
            validate_replay_alignment(self.capacity, environment_count).map(|_| ())
        }
    }
}

impl<B: ObservationBatch> ReplayStorage for QLearningReplayStorage<B> {
    type Insert = QLearningInsert<B>;
    type Batch = QLearningBatch<B>;
    type Error = QLearningReplayError;

    fn capacity(&self) -> usize {
        self.capacity
    }

    /// Inserts observations `[num_envs, ...item_shape]`, Int actions `[num_envs, 1]`, and statistics `[num_envs, 1]`.
    /// Observations and rewards retain their native kinds and first-batch dtypes. Transfers to storage device and detaches every column.
    fn insert(&mut self, start: usize, transitions: Self::Insert) -> Result<usize, Self::Error> {
        let count = transitions.observations.batch_size();
        for (field, actual) in [
            ("actions", transitions.actions.dims()[0]),
            ("rewards", transitions.rewards.dims()[0]),
            (
                "next termination flags",
                transitions.next_terminated.dims()[0],
            ),
        ] {
            if actual != count {
                return Err(ReplayStorageError::BatchLengthMismatch {
                    field,
                    expected: count,
                    actual,
                }
                .into());
            }
        }
        crate::buffers::experience_replay::validate_replay_shape(
            "next truncation flags",
            &transitions.next_truncated,
            [count, 1],
        )?;
        validate_observation_item_shape(
            "observations",
            &self.expected_observation_shape,
            &transitions.observations.item_shape(),
            count,
        )?;
        validate_observation_item_shape(
            "next observations",
            &self.expected_observation_shape,
            &transitions.next_observations.item_shape(),
            transitions.next_observations.batch_size(),
        )?;
        let reward_dtype = transitions.rewards.dtype();
        if let Some(rewards) = &self.rewards {
            rewards.validate_dtype("rewards", &transitions.rewards)?;
        }
        let mut new_observations = if self.observations.is_none() {
            Some(AlignedObservationReplay::new_like(
                &transitions.observations,
                self.capacity,
                count,
                &self.device,
            )?)
        } else {
            None
        };
        let observations = match (&mut self.observations, &mut new_observations) {
            (Some(observations), _) => observations,
            (None, Some(observations)) => observations,
            (None, None) => return Err(ReplayStorageError::EnvironmentCountNotSet.into()),
        };
        observations.insert(
            start,
            transitions.observations,
            transitions.next_observations,
            &transitions.next_truncated,
        )?;
        if let Some(observations) = new_observations {
            self.observations = Some(observations);
        }
        self.actions.write(
            start,
            transitions.actions.to_device(&self.device).cast(DType::U32),
        )?;
        self.rewards
            .get_or_insert_with(|| {
                TensorReplayColumn::new([self.capacity, 1], (&self.device, reward_dtype))
            })
            .write(start, transitions.rewards.to_device(&self.device))?;
        self.next_terminated.write(
            start,
            transfer_bool_tensor(transitions.next_terminated, &self.device),
        )?;
        Ok(count)
    }

    /// Samples detached observations `[sample_count, ...item_shape]`, actions `[sample_count, 1]`, and statistics `[sample_count, 1]`.
    /// Observation kinds, item shapes, and observation and reward dtypes remain unchanged on the storage device.
    fn gather(&self, indices: &[usize]) -> Result<Self::Batch, Self::Error> {
        let observations = self
            .observations
            .as_ref()
            .ok_or(ReplayStorageError::EnvironmentCountNotSet)?;
        let rewards = self
            .rewards
            .as_ref()
            .ok_or(ReplayStorageError::EnvironmentCountNotSet)?;
        let (observations, next_observations) = observations.gather(indices)?;
        let rows = replay_index_tensor(indices, &self.device)?;
        Ok(QLearningBatch {
            observations,
            next_observations,
            actions: self.actions.gather(rows.clone()),
            rewards: rewards.gather(rows.clone()),
            next_terminated: self.next_terminated.gather(rows),
        })
    }

    fn sampleable_len(&self, len: usize) -> usize {
        self.observations
            .as_ref()
            .map_or(0, |storage| storage.sampleable_len(len))
    }

    fn sample_index(&self, index: usize, len: usize) -> usize {
        self.observations
            .as_ref()
            .map_or(index, |storage| storage.sample_index(index, len))
    }
}

struct QCollectedTransitions<'a, B: ObservationBatch> {
    observations: &'a B,
    next_observations: &'a B,
    actions: &'a Tensor<2, Int>,
    rewards: &'a Tensor<2>,
    terminated: &'a [bool],
    truncated: &'a [bool],
    first_timestep: usize,
}

type QLearningReplay<S> = ExperienceReplay<
    QLearningInsert<<S as ObservationSpace>::Batch>,
    QLearningReplayStorage<<S as ObservationSpace>::Batch>,
>;

pub(crate) struct QLearningAgent<M, S, GE, T>
where
    S: ObservationSpace,
{
    target_update_interval: usize,
    learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
    current_epsilon: f64,
    epsilon_schedule: Box<dyn ParameterSchedule>,
    schedule_progress: ScheduleProgress,
    action_space: Discrete,
    observation_space: S,
    experience_replay: Option<QLearningReplay<S>>,
    replay_capacity: usize,
    batch_size: usize,
    gamma: f64,
    update_frequency: usize,
    training_start: usize,
    replay_device_state: ReplayDeviceState,
    optimization_steps: usize,
    action_rng: Option<StdRng>,
    timestep_episodes: Option<QEpisodeTracker>,
    _phantom: PhantomData<(M, GE, T)>,
}

#[bon]
impl<M, S, GE, T, ME: std::fmt::Debug> QLearningAgent<M, S, GE, T>
where
    S: ObservationSpace,
    M: QNetwork<S::Batch, Error = ME>,
    GE: std::fmt::Debug,
    T: QLearningTarget,
{
    /// Creates a Q-learning agent for observation batches `[batch_size, ...observation_shape]` and Q outputs `[batch_size, action_count]`.
    /// Models and optimizers are borrowed per `act` / `learn` call.
    /// Observations retain native kind and dtype. Model Q outputs must match the environment reward dtype.
    /// Model parameters must share one optimization device. Replay preserves observation and reward dtypes.
    #[builder]
    pub(crate) fn new(
        action_space: Discrete,
        observation_space: S,
        learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        #[builder(default = 1000)] target_update_interval: usize,
        #[builder(default = Box::new(LinearSchedule::new(1.0, 0.1)), with = |schedule: impl ParameterSchedule + 'static| Box::new(schedule))]
        epsilon_schedule: Box<dyn ParameterSchedule>,
        #[builder(default = 10000)] replay_capacity: usize,
        #[builder(default = 32)] batch_size: usize,
        #[builder(default = 0.99)] gamma: f64,
        #[builder(default = 4)] update_frequency: usize,
        #[builder(default = 1000)] training_start: usize,
        training_horizon: Option<usize>,
        replay_device: Option<Device>,
    ) -> Result<Self, QLearningConfigurationError> {
        if checked_learning_rate(learning_rate.value(0.0)).is_none() {
            return Err(QLearningConfigurationError::InvalidLearningRate);
        }
        let initial_epsilon = epsilon_schedule.value(0.0);
        QLearningConfigurationValidator::validate_configuration()
            .replay_capacity(replay_capacity)
            .batch_size(batch_size)
            .gamma(gamma)
            .initial_epsilon(initial_epsilon)
            .final_epsilon(epsilon_schedule.value(1.0))
            .update_frequency(update_frequency)
            .target_update_interval(target_update_interval)
            .maybe_training_horizon(training_horizon)
            .call()?;

        Ok(Self {
            target_update_interval,
            learning_rate,
            current_epsilon: initial_epsilon,
            epsilon_schedule,
            schedule_progress: ScheduleProgress::new(training_horizon).map_err(
                |ScheduleProgressError::ZeroTrainingHorizon| {
                    QLearningConfigurationError::ZeroTrainingHorizon
                },
            )?,
            action_space,
            observation_space,
            experience_replay: None,
            replay_capacity,
            batch_size,
            gamma,
            update_frequency,
            training_start,
            replay_device_state: ReplayDeviceState::new(replay_device),
            optimization_steps: 0,
            action_rng: None,
            timestep_episodes: None,
            _phantom: PhantomData,
        })
    }
}

impl<M, S, GE, T, ME: std::fmt::Debug> QLearningAgent<M, S, GE, T>
where
    S: ObservationSpace,
    M: QNetwork<S::Batch, Error = ME>,
    GE: std::fmt::Debug,
    T: QLearningTarget,
{
    fn schedule_progress(&self) -> ScheduleProgress {
        self.schedule_progress
    }

    fn set_schedule_progress(
        &mut self,
        progress: ScheduleProgress,
    ) -> Result<(), QLearningConfigurationError> {
        self.current_epsilon =
            validate_epsilon(progress.parameter(self.epsilon_schedule.as_ref()))?;
        self.schedule_progress = progress;
        Ok(())
    }

    pub(crate) fn get_action_space(&self) -> &Discrete {
        &self.action_space
    }

    pub(crate) fn get_observation_space(&self) -> &S {
        &self.observation_space
    }

    fn resolve_devices(
        &mut self,
        devices: impl IntoIterator<Item = Device>,
    ) -> Result<(Device, Device), QAgentError<GE, ME>> {
        let config = self
            .replay_device_state
            .resolve_from_models(devices)
            .ok_or(QAgentError::ConfigurationError(
                QLearningConfigurationError::ModelDevice,
            ))?;
        Ok((config.optimization_device(), config.storage_device()))
    }

    fn ensure_action_rng(
        &mut self,
        optimization_device: &Device,
    ) -> Result<&mut StdRng, QAgentError<GE, ME>> {
        if self.action_rng.is_none() {
            let action_seed = Tensor::<1>::random(
                [1],
                burn::tensor::Distribution::Uniform(0.0, u32::MAX as f64),
                (optimization_device, DType::F64),
            )
            .cast(IntDType::U32)
            .try_into_scalar::<u32>()?;
            self.action_rng = Some(StdRng::seed_from_u64(u64::from(action_seed)));
        }
        Ok(self.action_rng.as_mut().expect("action_rng initialized"))
    }

    fn ensure_replay(&mut self, storage_device: &Device) -> &mut QLearningReplay<S> {
        let observation_shape = self.observation_space.shape();
        let replay_capacity = self.replay_capacity;
        let batch_size = self.batch_size;
        self.experience_replay.get_or_insert_with(|| {
            let replay_storage = QLearningReplayStorage::<S::Batch>::new(
                replay_capacity,
                observation_shape,
                storage_device.clone(),
            );
            ExperienceReplay::with_storage(replay_storage, batch_size)
        })
    }

    /// Selects U32 Int actions `[batch_size, 1]` from observations `[batch_size, ...item_shape]`.
    /// Selection uses the optimization device and the observations' native kinds and dtypes.
    pub(crate) fn act(
        &mut self,
        q_network: &M,
        observations: &S::Batch,
    ) -> Result<Tensor<2, Int>, QAgentError<GE, ME>> {
        let (optimization_device, _) = self.resolve_devices(q_network.devices())?;
        let observations = observations.clone().to_device(&optimization_device);
        let epsilon = self.current_epsilon;
        let action_space = self.action_space.clone();
        let rng = self.ensure_action_rng(&optimization_device)?;
        epsilon_greedy_actions(&observations, epsilon, &action_space, rng, q_network).map_err(
            |error| match error {
                EpsilonGreedyError::ModelError(error) => QAgentError::ModelError(error),
                EpsilonGreedyError::SpaceError(error) => QAgentError::SpaceError(error),
                EpsilonGreedyError::ObservationBatch(error) => {
                    QAgentError::ObservationBatchError(error)
                }
            },
        )
    }

    /// Samples detached observations `[batch_size, ...observation_shape]`, Int actions `[batch_size, 1]`, and statistics `[batch_size, 1]`.
    /// Computes a Float loss [1] in the environment reward dtype on the optimization device and updates only the online model.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "q_learning.optimize",
            target = "modurl::performance",
            skip_all,
            fields(collection_timestep)
        )
    )]
    fn optimize<I>(
        &mut self,
        models: &mut QModels<'_, M>,
        optimization_device: &Device,
        collection_timestep: usize,
        logger: &mut dyn QLearningLogger<I>,
    ) -> Result<(), QAgentError<GE, ME>> {
        let Some(experience_replay) = &mut self.experience_replay else {
            return Ok(());
        };
        if experience_replay.len() < experience_replay.get_batch_size() {
            return Ok(());
        }
        let mut progress = self.schedule_progress;
        progress.set_elapsed_steps(collection_timestep);
        let learning_rate = checked_learning_rate(progress.parameter(self.learning_rate.as_ref()))
            .ok_or(QLearningConfigurationError::InvalidLearningRate)?;
        let batch = experience_replay.sample()?;
        let observations = batch.observations.to_device(optimization_device);
        let next_observations = batch.next_observations.to_device(optimization_device);
        let actions = batch.actions.to_device(optimization_device);
        let rewards = batch.rewards.to_device(optimization_device);
        let reward_dtype = rewards.dtype();
        let next_terminated = transfer_bool_tensor(batch.next_terminated, optimization_device);
        let target_next_q_values = models
            .network
            .target()
            .forward(next_observations.clone())
            .map_err(QAgentError::ModelError)?;
        Self::check_q_dtype(&target_next_q_values, reward_dtype)?;
        models.network.ensure_train();
        let online_next_q_values = T::requires_online_next_q_values()
            .then(|| models.network.online().forward(next_observations))
            .transpose()
            .map_err(QAgentError::ModelError)?;
        if let Some(values) = &online_next_q_values {
            Self::check_q_dtype(values, reward_dtype)?;
        }
        let target_q_values = T::target_q_values(
            &rewards,
            &next_terminated,
            online_next_q_values.as_ref(),
            &target_next_q_values,
            self.gamma,
        )
        .detach();
        let q_values = models
            .network
            .online()
            .forward(observations)
            .map_err(QAgentError::ModelError)?;
        Self::check_q_dtype(&q_values, reward_dtype)?;
        let selected_q_values = selected_action_q_values(&q_values, &actions);
        let loss = (selected_q_values.clone() - target_q_values)
            .square()
            .mean();
        logger.log_update(&QLogEntry {
            loss: loss.clone(),
            epsilon: self.current_epsilon,
            learning_rate,
            q_values: selected_q_values,
            replay_rewards: rewards,
            update_index: self.optimization_steps,
            collection_timestep,
        });
        self.optimization_steps += 1;
        let gradients = GradientsParams::from_grads(loss.backward(), models.network.online());
        models
            .network
            .step_optimizer(models.optimizer, learning_rate, gradients);
        Ok(())
    }

    /// Checks Q outputs [batch_size, action_count] without changing their dtype.
    fn check_q_dtype(values: &Tensor<2>, reward: DType) -> Result<(), QAgentError<GE, ME>> {
        let q_values = values.dtype();
        if q_values != reward {
            return Err(QAgentError::QRewardDTypeMismatch { q_values, reward });
        }
        Ok(())
    }

    /// Stores native observations and next observations `[num_envs, ...observation_shape]` with actions `[num_envs, 1]`.
    /// Rewards [num_envs, 1] feed episode metrics. Only termination blocks bootstrapping; truncation retains terminal observations.
    fn store_vectorized_transitions(
        &mut self,
        storage_device: &Device,
        transitions: QCollectedTransitions<'_, S::Batch>,
        episodes: &mut QEpisodeTracker,
    ) -> Result<Vec<QEpisodeLogEntry>, QAgentError<GE, ME>> {
        let environment_count = transitions.terminated.len();
        let reward_values = transitions
            .rewards
            .clone()
            .try_into_data_as::<f32>()?
            .try_to_vec::<f32>()
            .map_err(TensorReadError::from)?;
        let next_terminated = Tensor::<2, Bool>::from_data(
            TensorData::new(transitions.terminated.to_vec(), [environment_count, 1]),
            storage_device,
        );
        self.ensure_replay(storage_device).add(QLearningInsert {
            observations: transitions.observations.clone(),
            next_observations: transitions.next_observations.clone(),
            actions: transitions.actions.clone(),
            rewards: transitions.rewards.clone(),
            next_terminated,
            next_truncated: Tensor::from_data(
                TensorData::new(transitions.truncated.to_vec(), [environment_count, 1]),
                storage_device,
            ),
        })?;
        let mut completed_episodes = Vec::new();
        for (environment_index, reward) in reward_values.into_iter().enumerate() {
            let collection_timestep = transitions
                .first_timestep
                .saturating_add(environment_index + 1);
            if let Some(entry) = episodes.record(
                environment_index,
                reward,
                transitions.terminated[environment_index],
                transitions.truncated[environment_index],
                collection_timestep,
            ) {
                completed_episodes.push(entry);
            }
        }
        Ok(completed_episodes)
    }

    /// Validates one transition's leading environment batch shape.
    fn validate_timestep<I>(
        &mut self,
        observations: &S::Batch,
        actions: &Tensor<2, Int>,
        step: &MultiGymStepInfo<I, S::Batch>,
    ) -> Result<usize, QAgentError<GE, ME>> {
        let count = step.terminated.len();
        for (field, actual) in [
            ("observations", observations.batch_size()),
            ("training actions", actions.dims()[0]),
            ("truncation flags", step.truncated.len()),
            ("terminal observations", step.terminal_observations.len()),
            ("environment infos", step.infos.len()),
            ("environment observations", step.observations.batch_size()),
            ("environment rewards", step.rewards.dims()[0]),
        ] {
            if actual != count {
                return Err(ReplayStorageError::BatchLengthMismatch {
                    field,
                    expected: count,
                    actual,
                }
                .into());
            }
        }
        Ok(count)
    }

    /// Stores one already-validated transition with batch shape `[num_envs, ...]`.
    #[allow(clippy::too_many_arguments)]
    fn collect_timestep<I>(
        &mut self,
        models: &mut QModels<'_, M>,
        optimization_device: &Device,
        storage_device: &Device,
        observations: &S::Batch,
        actions: Tensor<2, Int>,
        step: MultiGymStepInfo<I, S::Batch>,
        episodes: &mut QEpisodeTracker,
        logger: &mut dyn QLearningLogger<I>,
    ) -> Result<(), QAgentError<GE, ME>> {
        let count = step.terminated.len();
        let first_timestep = self.schedule_progress.elapsed_steps();
        let transition_next_observations = step.transition_next_observations()?;
        let collection_rewards = step.rewards.clone();
        let completed_episodes = self.store_vectorized_transitions(
            storage_device,
            QCollectedTransitions {
                observations,
                next_observations: &transition_next_observations,
                actions: &actions,
                rewards: &step.rewards,
                terminated: &step.terminated,
                truncated: &step.truncated,
                first_timestep,
            },
            episodes,
        )?;
        let entry = QCollectionLogEntry {
            collection_rewards,
            infos: step.infos,
            epsilon: self.current_epsilon,
            collection_timestep: first_timestep.saturating_add(count),
            completed_episodes,
        };
        let update_result =
            self.run_scheduled_updates(models, optimization_device, first_timestep, count, logger);
        if update_result.is_ok() {
            logger.log_collection(&entry);
        }
        self.schedule_progress.advance_steps(count);
        self.current_epsilon = validate_epsilon(
            self.schedule_progress
                .parameter(self.epsilon_schedule.as_ref()),
        )?;
        update_result
    }

    /// Skips remaining updates after a failure but still runs scheduled target syncs.
    fn run_scheduled_updates<I>(
        &mut self,
        models: &mut QModels<'_, M>,
        optimization_device: &Device,
        first_timestep: usize,
        environment_count: usize,
        logger: &mut dyn QLearningLogger<I>,
    ) -> Result<(), QAgentError<GE, ME>> {
        let mut result = Ok(());
        for offset in 1..=environment_count {
            let timestep = first_timestep.saturating_add(offset);
            if result.is_ok()
                && timestep.is_multiple_of(self.update_frequency)
                && timestep >= self.training_start
            {
                result = self.optimize(models, optimization_device, timestep, logger);
            }
            if timestep.is_multiple_of(self.target_update_interval) {
                models.network.hard_update();
            }
        }
        result
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "q_learning.learn",
            target = "modurl::performance",
            skip_all,
            fields(num_timesteps)
        )
    )]
    /// Collects native observations `[num_envs, ...item_shape]` and Int actions `[num_envs, 1]`.
    /// Terminal observations omit the batch axis and preserve observation kinds, dtypes, and device.
    /// Each call resets environments; schedule and replay progress persist.
    pub(crate) fn learn<I>(
        &mut self,
        mut models: QModels<'_, M>,
        env: &mut dyn MultiGym<I, 2, Error = GE, ActionSpace = Discrete, ObservationSpace = S>,
        num_timesteps: usize,
        logger: &mut dyn QLearningLogger<I>,
    ) -> Result<(), QAgentError<GE, ME>> {
        let (optimization_device, storage_device) =
            self.resolve_devices(models.network.devices())?;
        let mut elapsed_timesteps = 0;
        let environment_count = env.num_envs();
        self.timestep_episodes = None;
        self.ensure_replay(&storage_device)
            .storage_mut()
            .validate_environment_count(environment_count)?;
        let mut observations = env.reset().map_err(QAgentError::GymError)?;
        self.schedule_progress.default_horizon(num_timesteps);
        let mut episodes = QEpisodeTracker::new(environment_count);
        while elapsed_timesteps < num_timesteps {
            self.current_epsilon = validate_epsilon(
                self.schedule_progress
                    .parameter(self.epsilon_schedule.as_ref()),
            )?;
            let actions = self.act(models.network.online(), &observations)?;
            let step_info = env.step(actions.clone()).map_err(QAgentError::GymError)?;
            let observations_before = observations.clone();
            let collected_count =
                self.validate_timestep(&observations_before, &actions, &step_info)?;
            observations = step_info.observations.clone();
            elapsed_timesteps += collected_count;
            self.collect_timestep(
                &mut models,
                &optimization_device,
                &storage_device,
                &observations_before,
                actions,
                step_info,
                &mut episodes,
                logger,
            )?;
        }
        Ok(())
    }

    /// Processes a caller-collected transition with matching environment batch shapes.
    pub(crate) fn learn_from_timesteps<I>(
        &mut self,
        mut models: QModels<'_, M>,
        observations: &S::Batch,
        actions: Tensor<2, Int>,
        step: MultiGymStepInfo<I, S::Batch>,
        logger: &mut dyn QLearningLogger<I>,
    ) -> Result<(), QAgentError<GE, ME>> {
        let (optimization_device, storage_device) =
            self.resolve_devices(models.network.devices())?;
        let count = self.validate_timestep(observations, &actions, &step)?;
        self.ensure_replay(&storage_device)
            .storage_mut()
            .validate_environment_count(count)?;
        let mut episodes = match self.timestep_episodes.take() {
            Some(episodes) if episodes.returns.len() == count => episodes,
            _ => QEpisodeTracker::new(count),
        };
        let result = self.collect_timestep(
            &mut models,
            &optimization_device,
            &storage_device,
            observations,
            actions,
            step,
            &mut episodes,
            logger,
        );
        self.timestep_episodes = Some(episodes);
        result
    }
}
struct QLearningConfigurationValidator;

#[bon]
impl QLearningConfigurationValidator {
    #[builder]
    pub(crate) fn validate_configuration(
        replay_capacity: usize,
        batch_size: usize,
        gamma: f64,
        initial_epsilon: f64,
        final_epsilon: f64,
        update_frequency: usize,
        target_update_interval: usize,
        training_horizon: Option<usize>,
    ) -> Result<(), QLearningConfigurationError> {
        if replay_capacity == 0 {
            return Err(QLearningConfigurationError::ZeroReplayCapacity);
        }
        if batch_size == 0 {
            return Err(QLearningConfigurationError::ZeroBatchSize);
        }
        if target_update_interval == 0 {
            return Err(QLearningConfigurationError::ZeroTargetUpdateInterval);
        }
        if update_frequency == 0 {
            return Err(QLearningConfigurationError::ZeroUpdateFrequency);
        }
        if training_horizon == Some(0) {
            return Err(QLearningConfigurationError::ZeroTrainingHorizon);
        }
        if replay_capacity < batch_size {
            return Err(QLearningConfigurationError::ReplayCapacityBelowBatchSize);
        }
        if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
            return Err(QLearningConfigurationError::InvalidGamma);
        }
        validate_epsilon(initial_epsilon)?;
        validate_epsilon(final_epsilon)?;
        Ok(())
    }
}

pub(crate) fn validate_epsilon(epsilon: f64) -> Result<f64, QLearningConfigurationError> {
    if !epsilon.is_finite() || !(0.0..=1.0).contains(&epsilon) {
        return Err(QLearningConfigurationError::InvalidEpsilon);
    }
    Ok(epsilon)
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum EpsilonGreedyError<E> {
    #[error("Q-network failed: {0}")]
    ModelError(#[source] E),
    #[error("action-space sampling failed: {0}")]
    SpaceError(#[from] SpaceError),
    #[error("observation batch operation failed: {0}")]
    ObservationBatch(#[from] ObservationBatchError),
}

/// Selects U32 Int actions `[batch_size, 1]` from observations `[batch_size, ...item_shape]`.
/// The `rng` argument only decides which rows explore; random actions are sampled via `q_network.sample_random_actions`.
/// The Q-network's forward pass receives only greedy rows and returns Float Q values `[selected_batch, action_count]` on the input device.
/// The caller validates epsilon and category count.
pub(crate) fn epsilon_greedy_actions<B, M>(
    observations: &B,
    epsilon: f64,
    action_space: &Discrete,
    rng: &mut impl Rng,
    q_network: &M,
) -> Result<Tensor<2, Int>, EpsilonGreedyError<M::Error>>
where
    B: ObservationBatch,
    M: QNetwork<B>,
{
    let batch_size = observations.batch_size();
    let device = observations.device();
    if epsilon == 0.0 {
        return Ok(q_network
            .forward(observations.clone())
            .map_err(EpsilonGreedyError::ModelError)?
            .argmax(1)
            .cast(DType::U32));
    }
    let mut random_rows = Vec::new();
    let mut greedy_rows = Vec::with_capacity(batch_size);
    for index in 0..batch_size {
        if rng.random_bool(epsilon) {
            random_rows.push(index as i64);
        } else {
            greedy_rows.push(index as i64);
        }
    }
    if greedy_rows.len() == batch_size {
        return Ok(q_network
            .forward(observations.clone())
            .map_err(EpsilonGreedyError::ModelError)?
            .argmax(1)
            .cast(DType::U32));
    }
    if greedy_rows.is_empty() {
        return q_network
            .sample_random_actions(observations, action_space)
            .map_err(EpsilonGreedyError::SpaceError);
    }
    let mut actions = Tensor::<2, Int>::zeros([batch_size, 1], (&device, DType::U32));
    let random_count = random_rows.len();
    let rows = Tensor::<1, Int>::from_data(
        TensorData::new(random_rows, [random_count]),
        (&device, DType::I64),
    );
    let selected_random = observations
        .clone()
        .select(rows.clone())
        .map_err(EpsilonGreedyError::ObservationBatch)?;
    let random_actions = q_network
        .sample_random_actions(&selected_random, action_space)
        .map_err(EpsilonGreedyError::SpaceError)?;
    actions = actions.select_assign(0, rows, random_actions, IndexingUpdateOp::Assign);

    let greedy_count = greedy_rows.len();
    let rows = Tensor::<1, Int>::from_data(
        TensorData::new(greedy_rows, [greedy_count]),
        (&device, DType::I64),
    );
    let selected_greedy = observations
        .clone()
        .select(rows.clone())
        .map_err(EpsilonGreedyError::ObservationBatch)?;
    let greedy_actions = q_network
        .forward(selected_greedy)
        .map_err(EpsilonGreedyError::ModelError)?
        .argmax(1)
        .cast(DType::U32);
    Ok(actions.select_assign(0, rows, greedy_actions, IndexingUpdateOp::Assign))
}

/// Gathers Float Q values [batch_size, action_count] using Int actions [batch_size, 1].
/// Returns [batch_size, 1], preserving Q dtype, device, and gradients. Each action must be a valid column index.
pub(crate) fn selected_action_q_values(
    q_values: &Tensor<2>,
    actions: &Tensor<2, Int>,
) -> Tensor<2> {
    q_values.clone().gather(1, actions.clone())
}

#[cfg(test)]
mod tests;
