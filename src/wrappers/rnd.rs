//! Algorithm-agnostic Random Network Distillation (RND) wrapper for [`MultiGym`].
//!
//! Wraps any batched environment whose observation space produces an [`ObservationBatch`] and
//! augments its rewards with an intrinsic novelty bonus computed as the prediction error between
//! a frozen random target network and a trained predictor network. Because it implements
//! [`MultiGym`], it works transparently with any ModuRL agent (such as PPO, A2C, SAC, DQN, TD3,
//! or DDPG) without modifying the agent's architecture.

use bon::bon;
use burn::{
    module::{Module, ModuleVisitor, Param, ParamId},
    optim::{GradientsParams, ModuleOptimizer},
    tensor::{DType, Device, Distribution, Tensor, TensorData, kind::Basic},
};

use crate::{
    ClipGradientsError,
    gym::{MultiGym, MultiGymStepInfo},
    models::Forward,
    observation_batch::{ObservationBatch, ObservationBatchError},
    spaces::{ActionSpace, ObservationSpace},
    tensor_operations::clip_gradients,
    wrappers::normalize::{RunningMeanStd, RunningMeanStdError},
};

const RUNNING_STATS_EPSILON: f64 = 1e-4;
const NORMALIZATION_EPSILON: f64 = 1e-8;

/// Configuration errors reported when constructing or reconfiguring [`RndMultiGymWrapper`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RndMultiGymConfigurationError {
    #[error("learning rate must be finite and positive")]
    InvalidLearningRate,
    #[error("extrinsic reward coefficient must be finite")]
    InvalidExtrinsicCoefficient,
    #[error("intrinsic reward coefficient must be finite and nonnegative")]
    InvalidIntrinsicCoefficient,
    #[error("intrinsic discount factor gamma must be finite and in 0..=1")]
    InvalidGamma,
    #[error("update interval must be nonzero")]
    InvalidUpdateInterval,
    #[error("update proportion must be finite and in (0, 1]")]
    InvalidUpdateProportion,
}

/// Runtime errors returned by [`RndMultiGymWrapper`] operations.
#[derive(Debug, thiserror::Error)]
pub enum RndMultiGymError<GE, TE, PE> {
    #[error("wrapped gym error: {0}")]
    Gym(#[source] GE),
    #[error("RND target network failed: {0}")]
    TargetNetwork(#[source] TE),
    #[error("RND predictor network failed: {0}")]
    PredictorNetwork(#[source] PE),
    #[error("RND predictor gradient clipping failed: {0}")]
    ClipGradients(#[from] ClipGradientsError),
    #[error(
        "RND target output shape {target:?} does not match predictor output shape {predictor:?}"
    )]
    OutputShapeMismatch {
        target: [usize; 2],
        predictor: [usize; 2],
    },
    #[error("RND network output batch size {actual} does not match environment count {expected}")]
    BatchSizeMismatch { expected: usize, actual: usize },
    #[error("failed to assemble transition observations: {0}")]
    ObservationBatch(#[from] ObservationBatchError),
}

/// F64 where the device supports it; F32 otherwise, matching `RunningMeanStd`.
fn accumulator_dtype(device: &Device) -> DType {
    if device.supports_dtype(DType::F64) {
        DType::F64
    } else {
        DType::F32
    }
}

/// On-device batched running mean and variance tracker using Chan's parallel update formula.
/// All tensors stay detached (without autodiff) to avoid host readbacks and graph overhead.
#[derive(Clone, Debug)]
struct BatchedRunningStats {
    mean: Tensor<1>,
    variance: Tensor<1>,
    count: f64,
    dtype: DType,
}

impl BatchedRunningStats {
    fn new(size: usize, device: &Device) -> Self {
        let dtype = accumulator_dtype(device);
        let options = (device, dtype);
        Self {
            mean: Tensor::zeros([size], options),
            variance: Tensor::ones([size], options),
            count: RUNNING_STATS_EPSILON,
            dtype,
        }
    }

    /// Updates running statistics from a `[batch_size, size]` tensor without host synchronization.
    fn update(&mut self, batch: Tensor<2>) {
        let [batch_size, size] = batch.dims();
        if batch_size == 0 {
            return;
        }
        let batch = batch.without_autodiff().cast(self.dtype);
        let batch_count = batch_size as f64;
        let batch_mean = batch.clone().mean_dim(0).reshape([size]);
        let centered = batch - batch_mean.clone().unsqueeze_dim::<2>(0);
        let batch_var = centered.square().mean_dim(0).reshape([size]);

        let delta = batch_mean - self.mean.clone();
        let total_count = self.count + batch_count;

        let new_mean = self.mean.clone() + delta.clone() * (batch_count / total_count);
        let m_a = self.variance.clone() * self.count;
        let m_b = batch_var * batch_count;
        let m2 = m_a + m_b + delta.square() * (self.count * batch_count / total_count);
        let new_var = m2 / total_count;

        self.mean = new_mean;
        self.variance = new_var;
        self.count = total_count;
    }

    /// Scales `[batch_size, 1]` values by the running standard deviation without subtracting the mean.
    fn scale_by_std(&self, values: Tensor<2>) -> Tensor<2> {
        let original_dtype = values.dtype();
        let values = values.without_autodiff().cast(self.dtype);
        let std = self
            .variance
            .clone()
            .add_scalar(NORMALIZATION_EPSILON)
            .sqrt()
            .unsqueeze_dim::<2>(0);
        (values / std).cast(original_dtype)
    }

    /// Moves running statistics onto `device` if needed, matching that device's accumulator dtype.
    fn ensure_device(&mut self, device: &Device) {
        if self.mean.device() != *device {
            let dtype = accumulator_dtype(device);
            let move_tensor = |tensor: Tensor<1>| {
                if dtype == DType::F32 {
                    tensor.cast(dtype).to_device(device).without_autodiff()
                } else {
                    tensor.to_device(device).cast(dtype).without_autodiff()
                }
            };
            self.mean = move_tensor(self.mean.clone());
            self.variance = move_tensor(self.variance.clone());
            self.dtype = dtype;
        }
    }

    fn to_running_mean_std(&self) -> RunningMeanStd {
        RunningMeanStd::from_raw_tensors(self.mean.clone(), self.variance.clone(), self.count)
    }

    fn from_running_mean_std(stats: RunningMeanStd) -> Result<Self, RunningMeanStdError> {
        stats.validate()?;
        let (mean, variance, count_tensor) = stats.promoted().into_parts();
        if mean.dims() != [1] {
            return Err(RunningMeanStdError::LengthMismatch {
                mean: mean.dims()[0],
                variance: 1,
            });
        }
        let count = count_tensor
            .try_to_vec_as::<f64>()
            .map_err(RunningMeanStdError::TensorRead)?[0];
        let dtype = mean.dtype();
        Ok(Self {
            mean: mean.without_autodiff(),
            variance: variance.without_autodiff(),
            count,
            dtype,
        })
    }
}

/// Borrowed target network, predictor network, and predictor optimizer passed into [`RndMultiGymWrapper`].
///
/// The target network is evaluated in frozen inference mode (`.valid().no_grad()`);
/// the predictor network is placed in training mode during optimization steps and should
/// live on an autodiff-enabled device (e.g. `Device::flex().autodiff()`).
#[derive(bon::Builder)]
pub struct RndModels<'m, T, P> {
    pub(crate) target_network: &'m T,
    pub(crate) predictor_network: &'m mut P,
    pub(crate) optimizer: &'m mut ModuleOptimizer,
}

/// Short-lived [`MultiGym`] adapter binding [`RndMultiGymWrapper`] to caller-owned [`RndModels`].
pub struct BoundRndMultiGym<'w, 'm, G, T, P, B = Tensor<2>> {
    wrapper: &'w mut RndMultiGymWrapper<G, B>,
    models: RndModels<'m, T, P>,
}

type TargetParamSignature = Vec<(ParamId, Vec<usize>, DType, Device)>;

struct TargetSignatureCollector {
    params: TargetParamSignature,
}

impl ModuleVisitor for TargetSignatureCollector {
    /// Records the ID, shape, dtype, and device of a rank-D Float parameter.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let tensor = param.val();
        self.params.push((
            param.id,
            tensor.dims().to_vec(),
            tensor.dtype(),
            tensor.device(),
        ));
    }
}

fn target_signature<T: Module>(target: &T) -> Option<TargetParamSignature> {
    let mut collector = TargetSignatureCollector { params: Vec::new() };
    target.visit(&mut collector);
    if collector.params.is_empty() {
        None
    } else {
        Some(collector.params)
    }
}

/// Wraps a [`MultiGym`] to add Random Network Distillation (RND) intrinsic exploration rewards.
///
/// Models and optimizer are caller-owned and borrowed per training phase via [`Self::bind`]
/// (or per step via [`Self::step_with_models`] / [`Self::flush_predictor_updates`]).
///
/// Note: this wrapper does not normalize observations internally. Supply normalized observations
/// (for example by wrapping inner environments with [`crate::wrappers::NormalizeObservationGym`]
/// or normalizing inside `target_network` and `predictor_network`) so prediction error reflects
/// state novelty rather than observation scale.
///
/// On each `step`, the wrapper:
/// 1. Runs a pending predictor optimizer update before stepping the inner gym if `training` is
///    enabled and `update_interval` steps have been buffered.
/// 2. Steps the inner gym and extracts true next observations via
///    [`MultiGymStepInfo::transition_next_observations`].
/// 3. Computes per-environment novelty bonuses as the MSE between a frozen random `target_network`
///    and a trained `predictor_network` over the native [`ObservationBatch`].
/// 4. Optionally normalizes intrinsic rewards by the running standard deviation of discounted
///    intrinsic returns and combines them with extrinsic rewards:
///    `rewards = extrinsic_coef * extrinsic + intrinsic_coef * intrinsic`.
/// 5. Buffers the detached observations and cached target features for the next predictor update.
pub struct RndMultiGymWrapper<G, B = Tensor<2>> {
    gym: G,
    learning_rate: f64,
    extrinsic_coef: f64,
    intrinsic_coef: f64,
    gamma_intrinsic: f64,
    normalize_intrinsic_rewards: bool,
    non_episodic_intrinsic_returns: bool,
    update_interval: usize,
    update_proportion: f64,
    gradient_clip: Option<f64>,
    training: bool,
    return_stats: Option<BatchedRunningStats>,
    discounted_intrinsic_returns: Option<Tensor<2>>,
    buffered_observations: Vec<B>,
    buffered_target_features: Vec<Tensor<2>>,
    buffered_target_signature: Option<TargetParamSignature>,
    last_intrinsic_rewards: Option<Tensor<2>>,
    last_predictor_loss: Option<Tensor<1>>,
}

#[bon]
impl<G, B> RndMultiGymWrapper<G, B> {
    /// Builds an RND wrapper around `gym`.
    ///
    /// Supply `target_network`, `predictor_network`, and `optimizer` via [`RndModels`] and
    /// [`Self::bind`] (or [`Self::step_with_models`] / [`Self::flush_predictor_updates`]).
    #[builder]
    pub fn new(
        gym: G,
        #[builder(default = 1e-4)] learning_rate: f64,
        #[builder(default = 1.0)] extrinsic_coef: f64,
        #[builder(default = 1.0)] intrinsic_coef: f64,
        #[builder(default = 0.99)] gamma_intrinsic: f64,
        #[builder(default = true)] normalize_intrinsic_rewards: bool,
        #[builder(default = true)] non_episodic_intrinsic_returns: bool,
        #[builder(default = 1)] update_interval: usize,
        #[builder(default = 1.0)] update_proportion: f64,
        gradient_clip: Option<f64>,
        #[builder(default = true)] training: bool,
    ) -> Result<Self, RndMultiGymConfigurationError> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(RndMultiGymConfigurationError::InvalidLearningRate);
        }
        if !extrinsic_coef.is_finite() {
            return Err(RndMultiGymConfigurationError::InvalidExtrinsicCoefficient);
        }
        if !intrinsic_coef.is_finite() || intrinsic_coef < 0.0 {
            return Err(RndMultiGymConfigurationError::InvalidIntrinsicCoefficient);
        }
        if !gamma_intrinsic.is_finite() || !(0.0..=1.0).contains(&gamma_intrinsic) {
            return Err(RndMultiGymConfigurationError::InvalidGamma);
        }
        if update_interval == 0 {
            return Err(RndMultiGymConfigurationError::InvalidUpdateInterval);
        }
        if !update_proportion.is_finite() || update_proportion <= 0.0 || update_proportion > 1.0 {
            return Err(RndMultiGymConfigurationError::InvalidUpdateProportion);
        }

        Ok(Self {
            gym,
            learning_rate,
            extrinsic_coef,
            intrinsic_coef,
            gamma_intrinsic,
            normalize_intrinsic_rewards,
            non_episodic_intrinsic_returns,
            update_interval,
            update_proportion,
            gradient_clip,
            training,
            return_stats: None,
            discounted_intrinsic_returns: None,
            buffered_observations: Vec::with_capacity(update_interval),
            buffered_target_features: Vec::with_capacity(update_interval),
            buffered_target_signature: None,
            last_intrinsic_rewards: None,
            last_predictor_loss: None,
        })
    }

    /// Binds caller-owned RND networks and optimizer to produce a temporary [`MultiGym`].
    pub fn bind<'w, 'm, T, P>(
        &'w mut self,
        models: RndModels<'m, T, P>,
    ) -> BoundRndMultiGym<'w, 'm, G, T, P, B> {
        BoundRndMultiGym {
            wrapper: self,
            models,
        }
    }

    pub fn inner(&self) -> &G {
        &self.gym
    }

    pub fn inner_mut(&mut self) -> &mut G {
        &mut self.gym
    }

    pub fn into_inner(self) -> G {
        self.gym
    }

    /// Returns whether predictor weights and running normalization statistics update on `step`.
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Enables or disables predictor weight updates and running statistics updates.
    /// Disabling training clears any unconsumed buffered observations.
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
        if !training {
            self.buffered_observations.clear();
            self.buffered_target_features.clear();
            self.buffered_target_signature = None;
        }
    }

    pub fn set_extrinsic_coef(&mut self, coef: f64) -> Result<(), RndMultiGymConfigurationError> {
        if !coef.is_finite() {
            return Err(RndMultiGymConfigurationError::InvalidExtrinsicCoefficient);
        }
        self.extrinsic_coef = coef;
        Ok(())
    }

    pub fn set_intrinsic_coef(&mut self, coef: f64) -> Result<(), RndMultiGymConfigurationError> {
        if !coef.is_finite() || coef < 0.0 {
            return Err(RndMultiGymConfigurationError::InvalidIntrinsicCoefficient);
        }
        self.intrinsic_coef = coef;
        Ok(())
    }

    pub fn set_learning_rate(
        &mut self,
        learning_rate: f64,
    ) -> Result<(), RndMultiGymConfigurationError> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(RndMultiGymConfigurationError::InvalidLearningRate);
        }
        self.learning_rate = learning_rate;
        Ok(())
    }

    /// Most recently computed per-environment intrinsic rewards `[num_envs, 1]` (before scaling by `intrinsic_coef`).
    pub fn last_intrinsic_rewards(&self) -> Option<&Tensor<2>> {
        self.last_intrinsic_rewards.as_ref()
    }

    /// Most recent scalar predictor MSE loss `[1]` from a predictor optimizer step.
    pub fn last_predictor_loss(&self) -> Option<&Tensor<1>> {
        self.last_predictor_loss.as_ref()
    }

    /// Returns a Burn-serializable snapshot of the running intrinsic-return statistics,
    /// or `None` before the first normalized step. Call [`RunningMeanStd::validate`] before
    /// saving if non-finite observations or rewards may have been encountered.
    pub fn return_stats(&self) -> Option<RunningMeanStd> {
        self.return_stats
            .as_ref()
            .map(BatchedRunningStats::to_running_mean_std)
    }

    /// Restores single-component running intrinsic-return statistics (for example loaded with
    /// [`RunningMeanStd::try_load_file`]).
    pub fn set_return_stats(&mut self, stats: RunningMeanStd) -> Result<(), RunningMeanStdError> {
        self.return_stats = Some(BatchedRunningStats::from_running_mean_std(stats)?);
        Ok(())
    }

    /// Normalizes raw intrinsic rewards `[num_envs, 1]` using the running standard deviation of
    /// discounted intrinsic returns.
    fn normalize_intrinsic_reward(
        &mut self,
        raw_intrinsic: Tensor<2>,
        terminated: &[bool],
        truncated: &[bool],
    ) -> Tensor<2> {
        let raw_intrinsic = raw_intrinsic.without_autodiff();
        if !self.normalize_intrinsic_rewards {
            return raw_intrinsic;
        }
        let [num_envs, _] = raw_intrinsic.dims();
        let device = raw_intrinsic.device();
        let dtype = raw_intrinsic.dtype();

        let prev_returns = self
            .discounted_intrinsic_returns
            .get_or_insert_with(|| Tensor::zeros([num_envs, 1], (&device, dtype)))
            .clone();

        let updated_returns = prev_returns * self.gamma_intrinsic + raw_intrinsic.clone();

        let return_stats = self
            .return_stats
            .get_or_insert_with(|| BatchedRunningStats::new(1, &device));
        return_stats.ensure_device(&device);
        if self.training {
            return_stats.update(updated_returns.clone());
        }

        let next_returns = if self.non_episodic_intrinsic_returns {
            updated_returns
        } else {
            let not_done: Vec<f32> = terminated
                .iter()
                .zip(truncated.iter())
                .map(|(&term, &trunc)| if term || trunc { 0.0 } else { 1.0 })
                .collect();
            let mask =
                Tensor::<2>::from_data(TensorData::new(not_done, [num_envs, 1]), (&device, dtype));
            updated_returns * mask
        };
        self.discounted_intrinsic_returns = Some(next_returns);

        return_stats.scale_by_std(raw_intrinsic)
    }
}

impl<G, B> RndMultiGymWrapper<G, B>
where
    B: ObservationBatch,
{
    /// Runs a predictor optimization step on all currently buffered observations and clears the
    /// buffer on success. If the update fails, buffered observations and cached targets are
    /// preserved.
    pub fn flush_predictor_updates<T, P>(
        &mut self,
        models: &mut RndModels<'_, T, P>,
    ) -> Result<(), RndMultiGymError<std::convert::Infallible, T::Error, P::Error>>
    where
        T: Module + Forward<B, Output = Tensor<2>>,
        P: Module + Forward<B, Output = Tensor<2>>,
    {
        if self.buffered_observations.is_empty() {
            return Ok(());
        }
        self.update_predictor(models)
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "rnd.update_predictor",
            target = "modurl::performance",
            level = "trace",
            skip_all
        )
    )]
    fn update_predictor<GE, T, P>(
        &mut self,
        models: &mut RndModels<'_, T, P>,
    ) -> Result<(), RndMultiGymError<GE, T::Error, P::Error>>
    where
        T: Module + Forward<B, Output = Tensor<2>>,
        P: Module + Forward<B, Output = Tensor<2>>,
    {
        let batch = if self.buffered_observations.len() == 1 {
            self.buffered_observations[0].clone()
        } else {
            B::cat(self.buffered_observations.clone())?
        };

        *models.predictor_network = models.predictor_network.clone().train();
        let predictor_features = models
            .predictor_network
            .forward(batch.clone())
            .map_err(RndMultiGymError::PredictorNetwork)?;

        let current_signature = target_signature(models.target_network);
        let target_features = if current_signature.is_some()
            && self.buffered_target_signature == current_signature
            && self.buffered_target_features.len() == self.buffered_observations.len()
        {
            if self.buffered_target_features.len() == 1 {
                self.buffered_target_features[0].clone()
            } else {
                Tensor::cat(self.buffered_target_features.clone(), 0)
            }
        } else {
            models
                .target_network
                .valid()
                .no_grad()
                .forward(batch)
                .map_err(RndMultiGymError::TargetNetwork)?
                .without_autodiff()
        };

        let target_dims = target_features.dims();
        let predictor_dims = predictor_features.dims();
        if target_dims != predictor_dims {
            return Err(RndMultiGymError::OutputShapeMismatch {
                target: target_dims,
                predictor: predictor_dims,
            });
        }

        let target_on_predictor = target_features
            .to_device(&predictor_features.device())
            .cast(predictor_features.dtype())
            .detach();

        let mse_per_sample = (predictor_features - target_on_predictor)
            .square()
            .mean_dim(1);

        let loss = if self.update_proportion < 1.0 {
            let [batch_size, _] = mse_per_sample.dims();
            let device = mse_per_sample.device();
            let dtype = mse_per_sample.dtype();
            let mask = Tensor::<2>::random(
                [batch_size, 1],
                Distribution::Uniform(0.0, 1.0),
                (&device.clone().without_autodiff(), dtype),
            )
            .lower_elem(self.update_proportion)
            .float()
            .cast(dtype)
            .to_device(&device)
            .detach();
            let denom = mask.clone().sum().clamp_min(1.0);
            (mse_per_sample * mask).sum() / denom
        } else {
            mse_per_sample.mean()
        };

        self.last_predictor_loss = Some(loss.clone().without_autodiff());

        let mut grads = GradientsParams::from_grads(loss.backward(), models.predictor_network);
        if let Some(max_norm) = self.gradient_clip {
            clip_gradients(models.predictor_network, &mut grads, max_norm)?;
        }
        *models.predictor_network =
            models
                .optimizer
                .step(self.learning_rate, models.predictor_network.clone(), grads);

        self.buffered_observations.clear();
        self.buffered_target_features.clear();
        self.buffered_target_signature = None;
        Ok(())
    }

    /// Steps the wrapped gym using borrowed [`RndModels`], adding intrinsic novelty rewards and
    /// running any scheduled predictor optimization step.
    #[allow(clippy::type_complexity)]
    pub fn step_with_models<T, P, I, const A: usize, AK: Basic>(
        &mut self,
        models: &mut RndModels<'_, T, P>,
        action: <G::ActionSpace as crate::tensor_rank::TensorBatchTypes>::Batch,
    ) -> Result<MultiGymStepInfo<I, B>, RndMultiGymError<G::Error, T::Error, P::Error>>
    where
        G: MultiGym<I, A>,
        G::ObservationSpace: ObservationSpace<Batch = B>,
        G::ActionSpace: ActionSpace<A, Kind = AK>,
        T: Module + Forward<B, Output = Tensor<2>>,
        P: Module + Forward<B, Output = Tensor<2>>,
    {
        if self.training && self.buffered_observations.len() >= self.update_interval {
            self.update_predictor(models)?;
        }

        let mut step = self.gym.step(action).map_err(RndMultiGymError::Gym)?;
        let num_envs = step.rewards.dims()[0];

        let next_observations = step.transition_next_observations()?.without_autodiff();

        #[cfg(feature = "tracing")]
        let _span =
            tracing::trace_span!(target: "modurl::performance", "rnd.intrinsic_reward").entered();
        let target_valid = models.target_network.valid().no_grad();
        let target_features = target_valid
            .forward(next_observations.clone())
            .map_err(RndMultiGymError::TargetNetwork)?
            .without_autodiff();
        let predictor_valid = models.predictor_network.valid();
        let predictor_features = predictor_valid
            .forward(next_observations.clone())
            .map_err(RndMultiGymError::PredictorNetwork)?
            .without_autodiff();

        let target_dims = target_features.dims();
        let predictor_dims = predictor_features.dims();
        if target_dims != predictor_dims {
            return Err(RndMultiGymError::OutputShapeMismatch {
                target: target_dims,
                predictor: predictor_dims,
            });
        }
        if target_dims[0] != num_envs {
            return Err(RndMultiGymError::BatchSizeMismatch {
                expected: num_envs,
                actual: target_dims[0],
            });
        }

        let raw_intrinsic = (predictor_features - target_features.clone())
            .square()
            .mean_dim(1);

        let intrinsic =
            self.normalize_intrinsic_reward(raw_intrinsic, &step.terminated, &step.truncated);
        self.last_intrinsic_rewards = Some(intrinsic.clone());

        let reward_device = step.rewards.device();
        let reward_dtype = step.rewards.dtype();
        let intrinsic_for_step = intrinsic
            .to_device(&reward_device)
            .cast(reward_dtype)
            .without_autodiff();

        step.rewards =
            step.rewards * self.extrinsic_coef + intrinsic_for_step * self.intrinsic_coef;

        if self.training {
            let current_signature = target_signature(models.target_network);
            if self.buffered_observations.is_empty() {
                self.buffered_target_signature = current_signature;
            } else if current_signature.is_none()
                || self.buffered_target_signature != current_signature
            {
                self.buffered_target_features.clear();
                self.buffered_target_signature = None;
            }
            self.buffered_observations.push(next_observations);
            if self.buffered_target_signature.is_some()
                && self.buffered_target_features.len() + 1 == self.buffered_observations.len()
            {
                self.buffered_target_features.push(target_features);
            }
        }

        Ok(step)
    }

    /// Resets the wrapped gym and clears per-episode discounted intrinsic returns.
    pub fn reset<I, const A: usize>(&mut self) -> Result<B, G::Error>
    where
        G: MultiGym<I, A>,
        G::ObservationSpace: ObservationSpace<Batch = B>,
    {
        self.discounted_intrinsic_returns = None;
        self.gym.reset()
    }
}

impl<'w, 'm, G, T, P, B> BoundRndMultiGym<'w, 'm, G, T, P, B> {
    pub fn wrapper(&self) -> &RndMultiGymWrapper<G, B> {
        self.wrapper
    }

    pub fn wrapper_mut(&mut self) -> &mut RndMultiGymWrapper<G, B> {
        self.wrapper
    }
}

impl<'w, 'm, G, T, P, B> BoundRndMultiGym<'w, 'm, G, T, P, B>
where
    B: ObservationBatch,
    T: Module + Forward<B, Output = Tensor<2>>,
    P: Module + Forward<B, Output = Tensor<2>>,
{
    /// Runs a predictor optimization step on all currently buffered observations and clears the
    /// buffer on success.
    pub fn flush_predictor_updates(
        &mut self,
    ) -> Result<(), RndMultiGymError<std::convert::Infallible, T::Error, P::Error>> {
        self.wrapper.flush_predictor_updates(&mut self.models)
    }
}

impl<'w, 'm, G, T, P, B, I, const A: usize, AK: Basic> MultiGym<I, A>
    for BoundRndMultiGym<'w, 'm, G, T, P, B>
where
    G: MultiGym<I, A>,
    B: ObservationBatch,
    G::ObservationSpace: ObservationSpace<Batch = B>,
    G::ActionSpace: ActionSpace<A, Kind = AK>,
    T: Module + Forward<B, Output = Tensor<2>>,
    P: Module + Forward<B, Output = Tensor<2>>,
{
    type Error = RndMultiGymError<G::Error, T::Error, P::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    fn step(
        &mut self,
        action: <Self::ActionSpace as crate::tensor_rank::TensorBatchTypes>::Batch,
    ) -> Result<MultiGymStepInfo<I, B>, Self::Error> {
        self.wrapper.step_with_models(&mut self.models, action)
    }

    fn reset(&mut self) -> Result<B, Self::Error> {
        self.wrapper.reset().map_err(RndMultiGymError::Gym)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.wrapper.gym.action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.wrapper.gym.observation_space()
    }

    fn num_envs(&self) -> usize {
        self.wrapper.gym.num_envs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        models::{MLP, ModelError},
        spaces::{BoxSpace, Discrete, Shape},
    };
    use burn::{
        module::Module,
        nn::Initializer,
        optim::AdamConfig,
        tensor::{Int, TensorData},
    };
    use std::{
        convert::Infallible,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    struct ConstantObsMultiGym {
        obs: Vec<f32>,
        reward: f32,
        num_envs: usize,
        feat_dim: usize,
        device: Device,
        step_count: usize,
        terminal_obs: Option<Vec<f32>>,
    }

    impl ConstantObsMultiGym {
        fn new(obs: Vec<f32>, num_envs: usize, reward: f32, device: Device) -> Self {
            let feat_dim = obs.len() / num_envs;
            Self {
                obs,
                reward,
                num_envs,
                feat_dim,
                device,
                step_count: 0,
                terminal_obs: None,
            }
        }
    }

    impl MultiGym<(), 2> for ConstantObsMultiGym {
        type Error = Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = BoxSpace<2>;

        /// Accepts Int actions `[num_envs, 1]` and returns Float observations `[num_envs, feat_dim]`.
        fn step(&mut self, _action: Tensor<2, Int>) -> Result<MultiGymStepInfo, Self::Error> {
            self.step_count += 1;
            let observations = Tensor::from_data(
                TensorData::new(self.obs.clone(), [self.num_envs, self.feat_dim]),
                &self.device,
            );
            let rewards = Tensor::full([self.num_envs, 1], self.reward, &self.device);
            let mut terminated = vec![false; self.num_envs];
            let mut terminal_observations = vec![None; self.num_envs];
            if let Some(term) = &self.terminal_obs {
                terminated[0] = true;
                terminal_observations[0] = Some(Tensor::from_data(
                    TensorData::new(term.clone(), [self.feat_dim]),
                    &self.device,
                ));
            }
            Ok(MultiGymStepInfo {
                observations,
                rewards,
                infos: vec![(); self.num_envs],
                terminated,
                truncated: vec![false; self.num_envs],
                terminal_observations,
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(2).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            BoxSpace::new_unbounded([1, self.feat_dim], &self.device)
        }

        fn num_envs(&self) -> usize {
            self.num_envs
        }

        fn reset(&mut self) -> Result<Tensor<2>, Self::Error> {
            Ok(Tensor::from_data(
                TensorData::new(self.obs.clone(), [self.num_envs, self.feat_dim]),
                &self.device,
            ))
        }
    }

    fn make_mlp(input_size: usize, output_size: usize, device: &Device, gain: f64) -> MLP {
        MLP::builder()
            .input_size(input_size)
            .output_size(output_size)
            .options((device, DType::F32))
            .hidden_layer_sizes(vec![16])
            .hidden_initializer(Initializer::Constant { value: gain })
            .output_initializer(Initializer::Constant { value: gain })
            .bias_initializer(Initializer::Constant { value: 0.25 })
            .build()
            .unwrap()
    }

    #[derive(Module, Debug)]
    struct CountingForward {
        inner: MLP,
        #[module(skip)]
        calls: Arc<AtomicUsize>,
    }

    impl Forward<Tensor<2>> for CountingForward {
        type Output = Tensor<2>;
        type Error = ModelError;

        /// Forwards `[batch_size, input_size]` through the inner MLP while counting invocations.
        fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>, Self::Error> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.forward(input)
        }
    }

    #[test]
    fn rejects_invalid_configuration() {
        let device = Device::flex().autodiff();
        let gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 0.0, device.clone());

        let result: Result<RndMultiGymWrapper<_>, _> = RndMultiGymWrapper::builder()
            .gym(gym)
            .learning_rate(0.0)
            .build();
        assert!(matches!(
            result,
            Err(RndMultiGymConfigurationError::InvalidLearningRate)
        ));

        let gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 0.0, device.clone());
        let result: Result<RndMultiGymWrapper<_>, _> = RndMultiGymWrapper::builder()
            .gym(gym)
            .update_interval(0)
            .build();
        assert!(matches!(
            result,
            Err(RndMultiGymConfigurationError::InvalidUpdateInterval)
        ));

        let gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 0.0, device.clone());
        let result: Result<RndMultiGymWrapper<_>, _> = RndMultiGymWrapper::builder()
            .gym(gym)
            .update_proportion(0.0)
            .build();
        assert!(matches!(
            result,
            Err(RndMultiGymConfigurationError::InvalidUpdateProportion)
        ));
    }

    #[test]
    fn invalid_gradient_clip_fails_when_updating_the_predictor() {
        let device = Device::flex().autodiff();
        let target = make_mlp(4, 8, &device, 0.5);
        let mut predictor = make_mlp(4, 8, &device, 0.1);
        let mut optimizer = AdamConfig::new().init();
        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(ConstantObsMultiGym::new(
                vec![1.0; 8],
                2,
                0.0,
                device.clone(),
            ))
            .gradient_clip(f64::INFINITY)
            .build()
            .unwrap();
        let mut bound = wrapper.bind(
            RndModels::builder()
                .target_network(&target)
                .predictor_network(&mut predictor)
                .optimizer(&mut optimizer)
                .build(),
        );
        let actions = Tensor::<2, Int>::zeros([2, 1], &device);
        bound.step(actions.clone()).unwrap();
        assert!(matches!(
            bound.step(actions),
            Err(RndMultiGymError::ClipGradients(
                ClipGradientsError::InvalidMaxNorm
            ))
        ));
    }

    #[test]
    fn eval_mode_freezes_predictor_updates() {
        let device = Device::flex().autodiff();
        let gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 2.0, device.clone());
        let target = make_mlp(4, 8, &device, 0.5);
        let mut predictor = make_mlp(4, 8, &device, 0.1);
        let mut optimizer = AdamConfig::new().init();

        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(gym)
            .learning_rate(1e-2)
            .extrinsic_coef(1.0)
            .intrinsic_coef(0.5)
            .normalize_intrinsic_rewards(false)
            .training(false)
            .build()
            .unwrap();

        let mut bound = wrapper.bind(
            RndModels::builder()
                .target_network(&target)
                .predictor_network(&mut predictor)
                .optimizer(&mut optimizer)
                .build(),
        );
        let actions = Tensor::<2, Int>::zeros([2, 1], &device);
        let r1 = bound
            .step(actions.clone())
            .unwrap()
            .rewards
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let r2 = bound
            .step(actions)
            .unwrap()
            .rewards
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        assert_eq!(r1, r2);
        assert!(wrapper.last_predictor_loss().is_none());
    }

    #[test]
    fn uses_terminal_observation_for_intrinsic_reward() {
        let device = Device::flex().autodiff();
        let mut gym = ConstantObsMultiGym::new(vec![0.0; 8], 2, 0.0, device.clone());
        // Slot 0 terminates with a non-zero terminal observation while reset observation is all zeros.
        gym.terminal_obs = Some(vec![3.0, 3.0, 3.0, 3.0]);

        let target = make_mlp(4, 8, &device, 0.5);
        let mut predictor = make_mlp(4, 8, &device, 0.1);
        let mut optimizer = AdamConfig::new().init();

        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(gym)
            .normalize_intrinsic_rewards(false)
            .training(false)
            .build()
            .unwrap();

        let mut bound = wrapper.bind(
            RndModels::builder()
                .target_network(&target)
                .predictor_network(&mut predictor)
                .optimizer(&mut optimizer)
                .build(),
        );
        let step = bound
            .step(Tensor::<2, Int>::zeros([2, 1], &device))
            .unwrap();
        let rewards = step.rewards.into_data().try_to_vec::<f32>().unwrap();
        assert!(
            rewards[0] > rewards[1],
            "terminal slot should score its terminal obs rather than reset obs: {rewards:?}"
        );
    }

    #[test]
    fn predictor_learns_seen_observations_while_target_stays_frozen_and_runs_once_per_step() {
        let device = Device::flex().autodiff();
        let seen_obs = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let gym = ConstantObsMultiGym::new(seen_obs.clone(), 2, 0.0, device.clone());
        let target_calls = Arc::new(AtomicUsize::new(0));
        let target = CountingForward {
            inner: make_mlp(4, 8, &device, 0.5),
            calls: target_calls.clone(),
        };
        let mut predictor = make_mlp(4, 8, &device, 0.1);
        let mut optimizer = AdamConfig::new().init();

        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(gym)
            .learning_rate(1e-2)
            .normalize_intrinsic_rewards(false)
            .build()
            .unwrap();

        let obs_sample = Tensor::<2>::from_data(
            [[1.0f32, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
            &device.clone().without_autodiff(),
        );
        let initial_target_out = target
            .inner
            .valid()
            .forward(obs_sample.clone())
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let actions = Tensor::<2, Int>::zeros([2, 1], &device);
        let initial_reward = wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target)
                    .predictor_network(&mut predictor)
                    .optimizer(&mut optimizer)
                    .build(),
            )
            .step(actions.clone())
            .unwrap()
            .rewards
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(initial_reward > 0.0);

        let mut bound = wrapper.bind(
            RndModels::builder()
                .target_network(&target)
                .predictor_network(&mut predictor)
                .optimizer(&mut optimizer)
                .build(),
        );
        for _ in 0..40 {
            bound.step(actions.clone()).unwrap();
        }
        bound.flush_predictor_updates().unwrap();
        // Each step should evaluate the target network exactly once (cached for predictor updates).
        assert_eq!(target_calls.load(Ordering::Relaxed), 41);

        wrapper.set_training(false);
        let seen_reward = wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target)
                    .predictor_network(&mut predictor)
                    .optimizer(&mut optimizer)
                    .build(),
            )
            .step(actions.clone())
            .unwrap()
            .rewards
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            seen_reward < initial_reward * 0.2,
            "expected predictor error to drop significantly: initial={initial_reward}, seen={seen_reward}"
        );

        let final_target_out = target
            .inner
            .valid()
            .forward(obs_sample)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(initial_target_out, final_target_out);

        // Switch inner gym to a novel unseen observation.
        wrapper.inner_mut().obs = vec![-2.5, 3.0, -1.5, 2.5, -2.5, 3.0, -1.5, 2.5];
        let unseen_reward = wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target)
                    .predictor_network(&mut predictor)
                    .optimizer(&mut optimizer)
                    .build(),
            )
            .step(actions)
            .unwrap()
            .rewards
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];

        assert!(
            unseen_reward > seen_reward * 2.0,
            "expected unseen observation to have higher novelty bonus: seen={seen_reward}, unseen={unseen_reward}"
        );
    }

    #[derive(Clone, Debug)]
    struct U8FrameSpace;

    impl ObservationSpace for U8FrameSpace {
        type Batch = Tensor<4, Int>;

        /// Checks U8 Int observations shaped `[batch_size, 4, 8, 8]`.
        fn contains(&self, observations: &Tensor<4, Int>) -> bool {
            observations.dims()[1..] == [4, 8, 8] && observations.dtype() == DType::U8
        }

        fn shape(&self) -> Shape {
            Shape::Leaf(vec![4, 8, 8])
        }
    }

    struct U8FrameMultiGym {
        device: Device,
    }

    impl MultiGym<(), 2> for U8FrameMultiGym {
        type Error = Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = U8FrameSpace;

        /// Accepts Int actions `[2, 1]` and returns U8 Int frame observations `[2, 4, 8, 8]`.
        fn step(
            &mut self,
            _action: Tensor<2, Int>,
        ) -> Result<MultiGymStepInfo<(), Tensor<4, Int>>, Self::Error> {
            let observations = Tensor::<4, Int>::full([2, 4, 8, 8], 128, (&self.device, DType::U8));
            let rewards = Tensor::zeros([2, 1], &self.device);
            Ok(MultiGymStepInfo {
                observations,
                rewards,
                infos: vec![(), ()],
                terminated: vec![false, false],
                truncated: vec![false, false],
                terminal_observations: vec![None, None],
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(2).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            U8FrameSpace
        }

        fn num_envs(&self) -> usize {
            2
        }

        fn reset(&mut self) -> Result<Tensor<4, Int>, Self::Error> {
            Ok(Tensor::<4, Int>::full(
                [2, 4, 8, 8],
                128,
                (&self.device, DType::U8),
            ))
        }
    }

    #[derive(Module, Debug)]
    struct FlattenU8FramesMlp {
        mlp: MLP,
    }

    impl Forward<Tensor<4, Int>> for FlattenU8FramesMlp {
        type Output = Tensor<2>;
        type Error = ModelError;

        /// Casts U8 Int frames `[batch_size, 4, 8, 8]` to scaled F32 and maps them to `[batch_size, output_size]`.
        fn forward(&self, input: Tensor<4, Int>) -> Result<Tensor<2>, Self::Error> {
            let [batch, c, h, w] = input.dims();
            let input = input.float().cast(DType::F32) / 255.0;
            self.mlp.forward(input.reshape([batch, c * h * w]))
        }
    }

    #[test]
    fn handles_4d_u8_int_observations_without_altering_agent_obs() {
        let device = Device::flex().autodiff();
        let gym = U8FrameMultiGym {
            device: device.clone(),
        };
        let target = FlattenU8FramesMlp {
            mlp: make_mlp(4 * 8 * 8, 8, &device, 0.2),
        };
        let mut predictor = FlattenU8FramesMlp {
            mlp: make_mlp(4 * 8 * 8, 8, &device, 0.05),
        };
        let mut optimizer = AdamConfig::new().init();

        let mut wrapper = RndMultiGymWrapper::builder().gym(gym).build().unwrap();
        let mut bound = wrapper.bind(
            RndModels::builder()
                .target_network(&target)
                .predictor_network(&mut predictor)
                .optimizer(&mut optimizer)
                .build(),
        );

        let reset_obs = bound.reset().unwrap();
        assert_eq!(reset_obs.dims(), [2, 4, 8, 8]);
        assert_eq!(reset_obs.dtype(), DType::U8);

        let step = bound
            .step(Tensor::<2, Int>::zeros([2, 1], &device))
            .unwrap();
        assert_eq!(step.observations.dims(), [2, 4, 8, 8]);
        assert_eq!(step.observations.dtype(), DType::U8);
        let rewards = step.rewards.into_data().try_to_vec::<f32>().unwrap();
        assert!(rewards.iter().all(|&r| r.is_finite() && r > 0.0));

        bound.flush_predictor_updates().unwrap();
        assert!(wrapper.last_predictor_loss().is_some());
    }

    #[test]
    fn episodic_vs_non_episodic_intrinsic_returns() {
        let device = Device::flex().autodiff();
        let target = make_mlp(4, 8, &device, 0.5);
        let mut predictor_non_ep = make_mlp(4, 8, &device, 0.1);
        let mut predictor_ep = predictor_non_ep.clone();
        let mut opt_non_ep = AdamConfig::new().init();
        let mut opt_ep = AdamConfig::new().init();
        let build_wrapper = |non_episodic: bool| {
            let mut gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 0.0, device.clone());
            gym.terminal_obs = Some(vec![1.0; 4]);
            RndMultiGymWrapper::builder()
                .gym(gym)
                .normalize_intrinsic_rewards(true)
                .non_episodic_intrinsic_returns(non_episodic)
                .gamma_intrinsic(0.99)
                .training(false)
                .build()
                .unwrap()
        };

        let mut non_episodic = build_wrapper(true);
        let mut episodic = build_wrapper(false);
        let actions = Tensor::<2, Int>::zeros([2, 1], &device);

        // Step 1 initializes returns; step 2 sees terminated[0] == true.
        let mut bound_non_ep = non_episodic.bind(
            RndModels::builder()
                .target_network(&target)
                .predictor_network(&mut predictor_non_ep)
                .optimizer(&mut opt_non_ep)
                .build(),
        );
        let mut bound_ep = episodic.bind(
            RndModels::builder()
                .target_network(&target)
                .predictor_network(&mut predictor_ep)
                .optimizer(&mut opt_ep)
                .build(),
        );
        bound_non_ep.step(actions.clone()).unwrap();
        bound_ep.step(actions.clone()).unwrap();
        bound_non_ep.step(actions.clone()).unwrap();
        bound_ep.step(actions).unwrap();

        let non_ep_ret = non_episodic
            .discounted_intrinsic_returns
            .as_ref()
            .unwrap()
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let ep_ret = episodic
            .discounted_intrinsic_returns
            .as_ref()
            .unwrap()
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        assert_eq!(
            ep_ret[0], 0.0,
            "episodic mode should zero terminal slot return after updating stats so it does not leak into the next episode: ep={ep_ret:?}"
        );
        assert!(
            non_ep_ret[0] > 0.0,
            "non-episodic mode should preserve terminal slot return: non_ep={non_ep_ret:?}"
        );
        assert!(
            (ep_ret[1] - non_ep_ret[1]).abs() < 1e-5,
            "non-terminal slot should match: ep={ep_ret:?}, non_ep={non_ep_ret:?}"
        );
    }

    #[test]
    fn rebinding_different_target_recomputes_pending_targets_and_handles_width_changes() {
        let device = Device::flex().autodiff();
        let obs = vec![1.0, -0.5, 0.25, 0.75];
        let gym = ConstantObsMultiGym::new(obs, 1, 0.0, device.clone());
        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(gym)
            .learning_rate(1e-2)
            .update_interval(2)
            .normalize_intrinsic_rewards(false)
            .build()
            .unwrap();

        let actions = Tensor::<2, Int>::zeros([1, 1], &device);

        // Buffer one step with target_a (width 4).
        let target_a = make_mlp(4, 4, &device, 0.5);
        let mut predictor_a = make_mlp(4, 4, &device, 0.1);
        let mut opt_a = AdamConfig::new().init();
        wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target_a)
                    .predictor_network(&mut predictor_a)
                    .optimizer(&mut opt_a)
                    .build(),
            )
            .step(actions.clone())
            .unwrap();

        // Rebind with a different target_b (same width 4) and a predictor identical to target_b.
        // If stale target_a features were used, MSE loss would be > 0 instead of ~0.
        let target_b = make_mlp(4, 4, &device, 2.0);
        let mut predictor_b = target_b.clone();
        let mut opt_b = AdamConfig::new().init();
        wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target_b)
                    .predictor_network(&mut predictor_b)
                    .optimizer(&mut opt_b)
                    .build(),
            )
            .flush_predictor_updates()
            .unwrap();
        let loss = wrapper
            .last_predictor_loss()
            .unwrap()
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            loss < 1e-6,
            "expected predictor identical to rebound target_b to have ~0 loss, got {loss}"
        );

        // Buffer one step with width-4 target_a, then rebind with width-8 target_c + predictor_c.
        // Must recompute targets for width 8 without panicking.
        wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target_a)
                    .predictor_network(&mut predictor_a)
                    .optimizer(&mut opt_a)
                    .build(),
            )
            .step(actions.clone())
            .unwrap();

        let target_c = make_mlp(4, 8, &device, 1.0);
        let mut predictor_c = target_c.clone();
        let mut opt_c = AdamConfig::new().init();
        wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target_c)
                    .predictor_network(&mut predictor_c)
                    .optimizer(&mut opt_c)
                    .build(),
            )
            .step(actions)
            .unwrap();

        // Mismatched predictor/target widths during flush must return OutputShapeMismatch, not panic.
        let err = wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target_c)
                    .predictor_network(&mut predictor_a)
                    .optimizer(&mut opt_a)
                    .build(),
            )
            .flush_predictor_updates()
            .unwrap_err();
        assert!(matches!(
            err,
            RndMultiGymError::OutputShapeMismatch {
                target: [2, 8],
                predictor: [2, 4],
            }
        ));

        // Buffers are preserved after the error, and flushing with matching width-8 models succeeds.
        wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target_c)
                    .predictor_network(&mut predictor_c)
                    .optimizer(&mut opt_c)
                    .build(),
            )
            .flush_predictor_updates()
            .unwrap();
        let width_8_loss = wrapper
            .last_predictor_loss()
            .unwrap()
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            width_8_loss < 1e-4,
            "expected predictor identical to rebound width-8 target_c to have ~0 loss, got {width_8_loss}"
        );
    }

    #[test]
    fn return_stats_round_trip_through_burn_checkpoint_and_restore_scaling() {
        let device = Device::flex().autodiff();
        let obs = vec![1.0, -0.5, 0.25, 0.75];
        let target = make_mlp(4, 4, &device, 2.0);
        let mut predictor = make_mlp(4, 4, &device, 0.5);
        let mut opt = AdamConfig::new().init();

        let gym = ConstantObsMultiGym::new(obs.clone(), 1, 0.0, device.clone());
        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(gym)
            .learning_rate(1e-3)
            .update_interval(10)
            .normalize_intrinsic_rewards(true)
            .build()
            .unwrap();
        assert!(wrapper.return_stats().is_none());

        let actions = Tensor::zeros([1, 1], (&device, DType::I64));
        for _ in 0..3 {
            let rnd_models = RndModels::builder()
                .target_network(&target)
                .predictor_network(&mut predictor)
                .optimizer(&mut opt)
                .build();
            wrapper.bind(rnd_models).step(actions.clone()).unwrap();
        }
        let saved_stats = wrapper.return_stats().expect("stats initialized");
        let path = std::env::temp_dir().join(format!(
            "modurl_rnd_return_stats_{}.bpk",
            std::process::id()
        ));
        saved_stats.save_file(&path).unwrap();

        let loaded_stats = RunningMeanStd::new(1, &device)
            .try_load_file(&path)
            .unwrap();
        let _ = std::fs::remove_file(&path);

        // Fresh wrapper in eval mode with restored stats should match the trained wrapper's scaling.
        let mut restored = RndMultiGymWrapper::builder()
            .gym(ConstantObsMultiGym::new(obs, 1, 0.0, device.clone()))
            .normalize_intrinsic_rewards(true)
            .training(false)
            .build()
            .unwrap();
        assert!(matches!(
            restored.set_return_stats(RunningMeanStd::new(2, &device)),
            Err(RunningMeanStdError::LengthMismatch {
                mean: 2,
                variance: 1
            })
        ));
        restored.set_return_stats(loaded_stats).unwrap();

        wrapper.set_training(false);
        let original_reward = wrapper
            .bind(
                RndModels::builder()
                    .target_network(&target)
                    .predictor_network(&mut predictor)
                    .optimizer(&mut opt)
                    .build(),
            )
            .step(actions.clone())
            .unwrap()
            .rewards
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let restored_reward = restored
            .bind(
                RndModels::builder()
                    .target_network(&target)
                    .predictor_network(&mut predictor)
                    .optimizer(&mut opt)
                    .build(),
            )
            .step(actions)
            .unwrap()
            .rewards
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(original_reward, restored_reward);
    }

    #[test]
    fn set_return_stats_moves_cross_device_statistics_before_stepping() {
        let stats_device = Device::cpu();
        let run_device = Device::flex().autodiff();
        let stats = RunningMeanStd::from_tensors(
            Tensor::from_data([1.5f64], &stats_device),
            Tensor::from_data([4.0f64], &stats_device),
            10.0,
        )
        .unwrap();

        let obs = vec![1.0, -0.5, 0.25, 0.75];
        let target = make_mlp(4, 4, &run_device, 2.0);
        let mut predictor = make_mlp(4, 4, &run_device, 0.5);
        let mut opt = AdamConfig::new().init();
        let actions = Tensor::zeros([1, 1], (&run_device, DType::I64));

        for training in [false, true] {
            let mut wrapper = RndMultiGymWrapper::builder()
                .gym(ConstantObsMultiGym::new(
                    obs.clone(),
                    1,
                    0.0,
                    run_device.clone(),
                ))
                .learning_rate(1e-3)
                .update_interval(10)
                .normalize_intrinsic_rewards(true)
                .training(training)
                .build()
                .unwrap();
            wrapper.set_return_stats(stats.clone()).unwrap();

            let rnd_models = RndModels::builder()
                .target_network(&target)
                .predictor_network(&mut predictor)
                .optimizer(&mut opt)
                .build();
            let step = wrapper.bind(rnd_models).step(actions.clone()).unwrap();
            let rewards = step.rewards.into_data().try_to_vec::<f32>().unwrap();
            assert!(
                rewards[0].is_finite(),
                "reward should be finite: {rewards:?}"
            );
        }
    }

    #[test]
    fn return_stats_does_not_panic_when_statistics_overflow() {
        let device = Device::flex().autodiff();
        let target = make_mlp(4, 4, &device, 2.0);
        let mut predictor = make_mlp(4, 4, &device, 0.5);
        let mut opt = AdamConfig::new().init();
        let actions = Tensor::zeros([1, 1], (&device, DType::I64));

        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(ConstantObsMultiGym::new(
                vec![f32::INFINITY, 0.0, 0.0, 0.0],
                1,
                0.0,
                device.clone(),
            ))
            .learning_rate(1e-3)
            .update_interval(10)
            .normalize_intrinsic_rewards(true)
            .build()
            .unwrap();

        let rnd_models = RndModels::builder()
            .target_network(&target)
            .predictor_network(&mut predictor)
            .optimizer(&mut opt)
            .build();
        wrapper.bind(rnd_models).step(actions).unwrap();

        let exported = wrapper
            .return_stats()
            .expect("return stats should be initialized after stepping");
        assert!(exported.validate().is_err());
    }
}
