//! Algorithm-agnostic Random Network Distillation (RND) wrapper for [`MultiGym`].
//!
//! Wraps any batched environment and augments its rewards with an intrinsic novelty bonus computed
//! as the prediction error between a frozen random target network and a trained predictor network.
//! Because it implements [`MultiGym`], it works transparently with any ModuRL agent (such as PPO,
//! A2C, SAC, DQN, TD3, or DDPG) without modifying the agent's architecture.

use bon::bon;
use burn::{
    module::Module,
    optim::{GradientsParams, ModuleOptimizer},
    tensor::{DType, Device, Distribution, Float, Int, Tensor, TensorData, kind::Basic},
};

use crate::{
    gym::{MultiGym, MultiGymStepInfo},
    models::Forward,
    observation_batch::{ObservationBatch, ObservationBatchError},
    spaces::{ActionSpace, ObservationSpace},
};

const RUNNING_STATS_EPSILON: f64 = 1e-4;
const NORMALIZATION_EPSILON: f64 = 1e-8;

/// Converts a native observation tensor (`Float` or `Int`, such as Atari `U8` frames) into a
/// detached `Float` tensor for RND normalization and target/predictor evaluation.
pub trait IntoRndFloatTensor<const O: usize>: Basic {
    /// Converts a rank-`O` batched observation tensor `[num_envs, ...observation_shape]` into a detached `Float` tensor.
    fn into_rnd_float(tensor: Tensor<O, Self>) -> Tensor<O, Float>;
}

impl<const O: usize> IntoRndFloatTensor<O> for Float {
    /// Detaches a rank-`O` `Float` observation batch `[num_envs, ...observation_shape]`.
    fn into_rnd_float(tensor: Tensor<O, Float>) -> Tensor<O, Float> {
        tensor.without_autodiff()
    }
}

impl<const O: usize> IntoRndFloatTensor<O> for Int {
    /// Casts a rank-`O` `Int` observation batch `[num_envs, ...observation_shape]` to detached `F32`.
    fn into_rnd_float(tensor: Tensor<O, Int>) -> Tensor<O, Float> {
        tensor.without_autodiff().float().cast(DType::F32)
    }
}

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
    #[error("observation clip must be finite and positive")]
    InvalidObservationClip,
    #[error("update interval must be nonzero")]
    InvalidUpdateInterval,
    #[error("update proportion must be finite and in (0, 1]")]
    InvalidUpdateProportion,
    #[error("gradient clip must be finite and positive")]
    InvalidGradientClip,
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
    #[error("RND target output shape {target:?} does not match predictor output shape {predictor:?}")]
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

    /// Centers and scales `[batch_size, size]` values, then optionally clips them to `±clip`.
    fn normalize(&self, batch: Tensor<2>, clip: Option<f64>) -> Tensor<2> {
        let original_dtype = batch.dtype();
        let batch = batch.without_autodiff().cast(self.dtype);
        let mean = self.mean.clone().unsqueeze_dim::<2>(0);
        let std = self
            .variance
            .clone()
            .add_scalar(NORMALIZATION_EPSILON)
            .sqrt()
            .unsqueeze_dim::<2>(0);
        let normalized = (batch - mean) / std;
        let normalized = clip.map_or(normalized.clone(), |limit| normalized.clamp(-limit, limit));
        normalized.cast(original_dtype)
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
}

/// Wraps a [`MultiGym`] to add Random Network Distillation (RND) intrinsic exploration rewards.
///
/// On each `step`, the wrapper:
/// 1. Extracts true next observations via [`MultiGymStepInfo::transition_next_observations`].
/// 2. Optionally normalizes and clips those observations for the RND networks (leaving the
///    observations returned to the downstream agent untouched).
/// 3. Computes per-environment novelty bonuses as the MSE between a frozen random `target_network`
///    and a trained `predictor_network`.
/// 4. Optionally normalizes intrinsic rewards by the running standard deviation of discounted
///    intrinsic returns and combines them with extrinsic rewards:
///    `rewards = extrinsic_coef * extrinsic + intrinsic_coef * intrinsic`.
/// 5. Buffers normalized observations and updates `predictor_network` every `update_interval`
///    steps while `training` is enabled.
pub struct RndMultiGymWrapper<G, T, P, const O: usize = 2>
where
    T: Module,
    P: Module,
{
    gym: G,
    target_network: T,
    predictor_network: P,
    optimizer: ModuleOptimizer,
    learning_rate: f64,
    extrinsic_coef: f64,
    intrinsic_coef: f64,
    gamma_intrinsic: f64,
    normalize_observations: bool,
    observation_clip: Option<f64>,
    normalize_intrinsic_rewards: bool,
    non_episodic_intrinsic_returns: bool,
    update_interval: usize,
    update_proportion: f64,
    gradient_clip: Option<f64>,
    training: bool,
    obs_stats: Option<BatchedRunningStats>,
    return_stats: Option<BatchedRunningStats>,
    discounted_intrinsic_returns: Option<Tensor<2>>,
    buffered_observations: Vec<Tensor<O>>,
    last_intrinsic_rewards: Option<Tensor<2>>,
    last_predictor_loss: Option<Tensor<1>>,
}

#[bon]
impl<G, T, P, const O: usize> RndMultiGymWrapper<G, T, P, O>
where
    T: Module,
    P: Module,
{
    /// Builds an RND wrapper around `gym`.
    ///
    /// `target_network` is frozen with `.valid()`/`.no_grad()` so its parameters never update.
    /// `predictor_network` is placed in training mode and should live on an autodiff-enabled
    /// device (e.g. `Device::flex().autodiff()`).
    #[builder]
    pub fn new(
        gym: G,
        target_network: T,
        predictor_network: P,
        #[builder(into)] optimizer: ModuleOptimizer,
        #[builder(default = 1e-4)] learning_rate: f64,
        #[builder(default = 1.0)] extrinsic_coef: f64,
        #[builder(default = 1.0)] intrinsic_coef: f64,
        #[builder(default = 0.99)] gamma_intrinsic: f64,
        #[builder(default = true)] normalize_observations: bool,
        #[builder(default = 5.0)] observation_clip: f64,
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
        if !observation_clip.is_finite() || observation_clip <= 0.0 {
            return Err(RndMultiGymConfigurationError::InvalidObservationClip);
        }
        if update_interval == 0 {
            return Err(RndMultiGymConfigurationError::InvalidUpdateInterval);
        }
        if !update_proportion.is_finite() || update_proportion <= 0.0 || update_proportion > 1.0 {
            return Err(RndMultiGymConfigurationError::InvalidUpdateProportion);
        }
        if let Some(clip) = gradient_clip
            && (!clip.is_finite() || clip <= 0.0)
        {
            return Err(RndMultiGymConfigurationError::InvalidGradientClip);
        }

        Ok(Self {
            gym,
            target_network: target_network.valid().no_grad(),
            predictor_network: predictor_network.train(),
            optimizer,
            learning_rate,
            extrinsic_coef,
            intrinsic_coef,
            gamma_intrinsic,
            normalize_observations,
            observation_clip: Some(observation_clip),
            normalize_intrinsic_rewards,
            non_episodic_intrinsic_returns,
            update_interval,
            update_proportion,
            gradient_clip,
            training,
            obs_stats: None,
            return_stats: None,
            discounted_intrinsic_returns: None,
            buffered_observations: Vec::with_capacity(update_interval),
            last_intrinsic_rewards: None,
            last_predictor_loss: None,
        })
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

    pub fn target_network(&self) -> &T {
        &self.target_network
    }

    pub fn predictor_network(&self) -> &P {
        &self.predictor_network
    }

    /// Returns whether predictor weights and running normalization statistics update on `step`.
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Enables or disables predictor weight updates and running statistics updates.
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
        if !training {
            self.buffered_observations.clear();
        }
    }

    pub fn set_extrinsic_coef(
        &mut self,
        coef: f64,
    ) -> Result<(), RndMultiGymConfigurationError> {
        if !coef.is_finite() {
            return Err(RndMultiGymConfigurationError::InvalidExtrinsicCoefficient);
        }
        self.extrinsic_coef = coef;
        Ok(())
    }

    pub fn set_intrinsic_coef(
        &mut self,
        coef: f64,
    ) -> Result<(), RndMultiGymConfigurationError> {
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

    /// Normalizes `[num_envs, ...obs_shape]` observations for RND input without modifying the caller's tensor.
    fn prepare_rnd_observations(&mut self, observations: Tensor<O>) -> Tensor<O> {
        let observations = observations.without_autodiff();
        if !self.normalize_observations {
            return observations;
        }
        let dims = observations.dims();
        let batch_size = dims[0];
        let feature_size: usize = dims[1..].iter().product();
        let flat = observations.reshape([batch_size, feature_size]);
        let device = flat.device();

        let stats = self
            .obs_stats
            .get_or_insert_with(|| BatchedRunningStats::new(feature_size, &device));
        if self.training {
            stats.update(flat.clone());
        }
        let normalized = stats.normalize(flat, self.observation_clip);
        normalized.reshape(dims)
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
            let mask = Tensor::<2>::from_data(TensorData::new(not_done, [num_envs, 1]), (&device, dtype));
            updated_returns * mask
        };
        self.discounted_intrinsic_returns = Some(next_returns);

        return_stats.scale_by_std(raw_intrinsic)
    }
}

impl<G, T, P, const O: usize> RndMultiGymWrapper<G, T, P, O>
where
    T: Module + Forward<Tensor<O>, Output = Tensor<2>>,
    P: Module + Forward<Tensor<O>, Output = Tensor<2>>,
{
    /// Runs a predictor optimization step on all currently buffered observations and clears the buffer.
    pub fn flush_predictor_updates(&mut self) -> Result<(), RndMultiGymError<std::convert::Infallible, T::Error, P::Error>> {
        if self.buffered_observations.is_empty() {
            return Ok(());
        }
        self.update_predictor()
    }

    fn update_predictor<GE>(&mut self) -> Result<(), RndMultiGymError<GE, T::Error, P::Error>> {
        let batch = if self.buffered_observations.len() == 1 {
            self.buffered_observations.pop().unwrap()
        } else {
            let chunks = std::mem::take(&mut self.buffered_observations);
            Tensor::cat(chunks, 0)
        };

        let target_features = self
            .target_network
            .forward(batch.clone().without_autodiff())
            .map_err(RndMultiGymError::TargetNetwork)?
            .without_autodiff();

        let predictor_features = self
            .predictor_network
            .forward(batch)
            .map_err(RndMultiGymError::PredictorNetwork)?;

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

        let mut grads = GradientsParams::from_grads(loss.backward(), &self.predictor_network);
        if let Some(max_norm) = self.gradient_clip {
            crate::tensor_operations::clip_gradients(&self.predictor_network, &mut grads, max_norm);
        }
        self.predictor_network =
            self.optimizer
                .step(self.learning_rate, self.predictor_network.clone(), grads);
        Ok(())
    }
}

impl<G, T, P, I, const O: usize, const A: usize, K, AK: Basic> MultiGym<I, A>
    for RndMultiGymWrapper<G, T, P, O>
where
    G: MultiGym<I, A>,
    K: IntoRndFloatTensor<O>,
    Tensor<O, K>: ObservationBatch,
    G::ObservationSpace: ObservationSpace<Batch = Tensor<O, K>>,
    G::ActionSpace: ActionSpace<A, Kind = AK>,
    T: Module + Forward<Tensor<O>, Output = Tensor<2>>,
    P: Module + Forward<Tensor<O>, Output = Tensor<2>>,
{
    type Error = RndMultiGymError<G::Error, T::Error, P::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    fn step(
        &mut self,
        action: <Self::ActionSpace as crate::tensor_rank::TensorBatchTypes>::Batch,
    ) -> Result<MultiGymStepInfo<I, Tensor<O, K>>, Self::Error> {
        let mut step = self.gym.step(action).map_err(RndMultiGymError::Gym)?;
        let num_envs = step.rewards.dims()[0];

        let next_observations = K::into_rnd_float(step.transition_next_observations()?);
        let rnd_observations = self.prepare_rnd_observations(next_observations);

        let target_features = self
            .target_network
            .forward(rnd_observations.clone())
            .map_err(RndMultiGymError::TargetNetwork)?
            .without_autodiff();
        let predictor_valid = self.predictor_network.valid();
        let predictor_features = predictor_valid
            .forward(rnd_observations.clone())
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

        let raw_intrinsic = (predictor_features - target_features)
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
            self.buffered_observations.push(rnd_observations);
            if self.buffered_observations.len() >= self.update_interval {
                self.update_predictor()?;
            }
        }

        Ok(step)
    }

    fn reset(&mut self) -> Result<Tensor<O, K>, Self::Error> {
        self.discounted_intrinsic_returns = None;
        self.gym.reset().map_err(RndMultiGymError::Gym)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.gym.action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.gym.observation_space()
    }

    fn num_envs(&self) -> usize {
        self.gym.num_envs()
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        advantage_estimation::GAE,
        agents::{
            Agent,
            ppo::{PPOAgent, SeparatePPONetwork},
        },
        distributions::CategoricalDistribution,
        models::{MLP, ModelError, probabilistic_model::ProbabilisticPolicyModel},
        parameter_schedule::ConstantSchedule,
        spaces::{BoxSpace, Discrete, Shape},
    };
    use burn::{
        nn::Initializer,
        optim::AdamConfig,
        tensor::TensorData,
    };
    use std::convert::Infallible;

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
            .build()
            .unwrap()
    }

    #[test]
    fn rejects_invalid_configuration() {
        let device = Device::flex().autodiff();
        let gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 0.0, device.clone());
        let target = make_mlp(4, 8, &device, 0.5);
        let predictor = make_mlp(4, 8, &device, 0.1);
        let optimizer = AdamConfig::new().init();

        assert!(matches!(
            RndMultiGymWrapper::<_, _, _, 2>::builder()
                .gym(gym)
                .target_network(target)
                .predictor_network(predictor)
                .optimizer(optimizer)
                .learning_rate(0.0)
                .build(),
            Err(RndMultiGymConfigurationError::InvalidLearningRate)
        ));

        let gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 0.0, device.clone());
        let target = make_mlp(4, 8, &device, 0.5);
        let predictor = make_mlp(4, 8, &device, 0.1);
        let optimizer = AdamConfig::new().init();
        assert!(matches!(
            RndMultiGymWrapper::<_, _, _, 2>::builder()
                .gym(gym)
                .target_network(target)
                .predictor_network(predictor)
                .optimizer(optimizer)
                .update_interval(0)
                .build(),
            Err(RndMultiGymConfigurationError::InvalidUpdateInterval)
        ));

        let gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 0.0, device.clone());
        let target = make_mlp(4, 8, &device, 0.5);
        let predictor = make_mlp(4, 8, &device, 0.1);
        let optimizer = AdamConfig::new().init();
        assert!(matches!(
            RndMultiGymWrapper::<_, _, _, 2>::builder()
                .gym(gym)
                .target_network(target)
                .predictor_network(predictor)
                .optimizer(optimizer)
                .update_proportion(0.0)
                .build(),
            Err(RndMultiGymConfigurationError::InvalidUpdateProportion)
        ));
    }

    #[test]
    fn eval_mode_freezes_predictor_updates() {
        let device = Device::flex().autodiff();
        let gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 2.0, device.clone());
        let target = make_mlp(4, 8, &device, 0.5);
        let predictor = make_mlp(4, 8, &device, 0.1);
        let optimizer = AdamConfig::new().init();

        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(gym)
            .target_network(target)
            .predictor_network(predictor)
            .optimizer(optimizer)
            .learning_rate(1e-2)
            .extrinsic_coef(1.0)
            .intrinsic_coef(0.5)
            .normalize_observations(false)
            .normalize_intrinsic_rewards(false)
            .training(false)
            .build()
            .unwrap();

        let actions = Tensor::<2, Int>::zeros([2, 1], &device);
        let r1 = wrapper
            .step(actions.clone())
            .unwrap()
            .rewards
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let r2 = wrapper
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
        let predictor = make_mlp(4, 8, &device, 0.1);
        let optimizer = AdamConfig::new().init();

        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(gym)
            .target_network(target)
            .predictor_network(predictor)
            .optimizer(optimizer)
            .normalize_observations(false)
            .normalize_intrinsic_rewards(false)
            .training(false)
            .build()
            .unwrap();

        let step = wrapper.step(Tensor::<2, Int>::zeros([2, 1], &device)).unwrap();
        let rewards = step.rewards.into_data().try_to_vec::<f32>().unwrap();
        assert!(
            rewards[0] > rewards[1],
            "terminal slot should score its terminal obs rather than reset obs: {rewards:?}"
        );
    }

    #[test]
    fn predictor_learns_seen_observations_while_target_stays_frozen() {
        let device = Device::flex().autodiff();
        let seen_obs = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let gym = ConstantObsMultiGym::new(seen_obs.clone(), 2, 0.0, device.clone());
        let target = make_mlp(4, 8, &device, 0.5);
        let predictor = make_mlp(4, 8, &device, 0.1);
        let optimizer = AdamConfig::new().init();

        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(gym)
            .target_network(target)
            .predictor_network(predictor)
            .optimizer(optimizer)
            .learning_rate(1e-2)
            .normalize_observations(false)
            .normalize_intrinsic_rewards(false)
            .build()
            .unwrap();

        let obs_sample = Tensor::<2>::from_data(
            [[1.0f32, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]],
            &device.clone().without_autodiff(),
        );
        let initial_target_out = wrapper
            .target_network()
            .forward(obs_sample.clone())
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let actions = Tensor::<2, Int>::zeros([2, 1], &device);
        let initial_reward = wrapper
            .step(actions.clone())
            .unwrap()
            .rewards
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(initial_reward > 0.0);

        for _ in 0..40 {
            wrapper.step(actions.clone()).unwrap();
        }

        wrapper.set_training(false);
        let seen_reward = wrapper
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

        let final_target_out = wrapper
            .target_network()
            .forward(obs_sample)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(initial_target_out, final_target_out);

        // Switch inner gym to a novel unseen observation.
        wrapper.inner_mut().obs = vec![-2.5, 3.0, -1.5, 2.5, -2.5, 3.0, -1.5, 2.5];
        let unseen_reward = wrapper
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

    #[derive(burn::module::Module, Debug)]
    struct Flatten4dMlp {
        mlp: MLP,
    }

    impl Forward<Tensor<4>> for Flatten4dMlp {
        type Output = Tensor<2>;
        type Error = ModelError;

        /// Flattens rank-4 Float inputs `[batch_size, 4, 8, 8]` and maps them to `[batch_size, output_size]`.
        fn forward(&self, input: Tensor<4>) -> Result<Tensor<2>, Self::Error> {
            let [batch, c, h, w] = input.dims();
            self.mlp.forward(input.reshape([batch, c * h * w]))
        }
    }

    #[test]
    fn handles_4d_u8_int_observations_without_altering_agent_obs() {
        let device = Device::flex().autodiff();
        let gym = U8FrameMultiGym {
            device: device.clone(),
        };
        let target = Flatten4dMlp {
            mlp: make_mlp(4 * 8 * 8, 8, &device, 0.2),
        };
        let predictor = Flatten4dMlp {
            mlp: make_mlp(4 * 8 * 8, 8, &device, 0.05),
        };
        let optimizer = AdamConfig::new().init();

        let mut wrapper = RndMultiGymWrapper::builder()
            .gym(gym)
            .target_network(target)
            .predictor_network(predictor)
            .optimizer(optimizer)
            .build()
            .unwrap();

        let reset_obs = wrapper.reset().unwrap();
        assert_eq!(reset_obs.dims(), [2, 4, 8, 8]);
        assert_eq!(reset_obs.dtype(), DType::U8);

        let step = wrapper
            .step(Tensor::<2, Int>::zeros([2, 1], &device))
            .unwrap();
        assert_eq!(step.observations.dims(), [2, 4, 8, 8]);
        assert_eq!(step.observations.dtype(), DType::U8);
        let rewards = step.rewards.into_data().try_to_vec::<f32>().unwrap();
        assert!(rewards.iter().all(|&r| r.is_finite() && r > 0.0));
        assert!(wrapper.last_predictor_loss().is_some());
    }

    #[test]
    fn episodic_vs_non_episodic_intrinsic_returns() {
        let device = Device::flex().autodiff();
        let target = make_mlp(4, 8, &device, 0.5);
        let predictor = make_mlp(4, 8, &device, 0.1);
        let build_wrapper = |non_episodic: bool| {
            let mut gym = ConstantObsMultiGym::new(vec![1.0; 8], 2, 0.0, device.clone());
            gym.terminal_obs = Some(vec![1.0; 4]);
            RndMultiGymWrapper::builder()
                .gym(gym)
                .target_network(target.clone())
                .predictor_network(predictor.clone())
                .optimizer(AdamConfig::new().init())
                .normalize_observations(false)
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
        non_episodic.step(actions.clone()).unwrap();
        episodic.step(actions.clone()).unwrap();
        non_episodic.step(actions.clone()).unwrap();
        episodic.step(actions).unwrap();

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

    /// Deterministic 1D sparse-reward chain: 0 reward everywhere except +1 at `length - 1`.
    struct SparseChainMultiGym {
        positions: Vec<usize>,
        steps: Vec<usize>,
        length: usize,
        max_steps: usize,
        max_position_reached: usize,
        goals_reached: usize,
        device: Device,
    }

    impl SparseChainMultiGym {
        fn new(num_envs: usize, length: usize, max_steps: usize, device: Device) -> Self {
            Self {
                positions: vec![0; num_envs],
                steps: vec![0; num_envs],
                length,
                max_steps,
                max_position_reached: 0,
                goals_reached: 0,
                device,
            }
        }

        fn encode_positions(&self) -> Tensor<2> {
            let num_envs = self.positions.len();
            let mut data = vec![0.0f32; num_envs * self.length];
            for (env_idx, &pos) in self.positions.iter().enumerate() {
                data[env_idx * self.length + pos] = 1.0;
            }
            Tensor::from_data(TensorData::new(data, [num_envs, self.length]), &self.device)
        }

        fn encode_single(&self, pos: usize) -> Tensor<1> {
            let mut data = vec![0.0f32; self.length];
            data[pos] = 1.0;
            Tensor::from_data(TensorData::new(data, [self.length]), &self.device)
        }
    }

    impl MultiGym<(), 2> for SparseChainMultiGym {
        type Error = Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = BoxSpace<2>;

        /// Steps with Int actions `[num_envs, 1]` and returns one-hot Float observations `[num_envs, length]`.
        fn step(&mut self, action: Tensor<2, Int>) -> Result<MultiGymStepInfo, Self::Error> {
            let actions = action
                .without_autodiff()
                .into_data()
                .try_to_vec::<i32>()
                .unwrap();
            let num_envs = self.positions.len();
            let mut rewards = vec![0.0f32; num_envs];
            let mut terminated = vec![false; num_envs];
            let mut truncated = vec![false; num_envs];
            let mut terminal_observations = vec![None; num_envs];

            for i in 0..num_envs {
                self.steps[i] += 1;
                if actions[i] == 1 {
                    self.positions[i] = (self.positions[i] + 1).min(self.length - 1);
                } else {
                    self.positions[i] = self.positions[i].saturating_sub(1);
                }
                self.max_position_reached = self.max_position_reached.max(self.positions[i]);

                if self.positions[i] == self.length - 1 {
                    rewards[i] = 1.0;
                    terminated[i] = true;
                    self.goals_reached += 1;
                    terminal_observations[i] = Some(self.encode_single(self.positions[i]));
                    self.positions[i] = 0;
                    self.steps[i] = 0;
                } else if self.steps[i] >= self.max_steps {
                    truncated[i] = true;
                    terminal_observations[i] = Some(self.encode_single(self.positions[i]));
                    self.positions[i] = 0;
                    self.steps[i] = 0;
                }
            }

            Ok(MultiGymStepInfo {
                observations: self.encode_positions(),
                rewards: Tensor::from_data(TensorData::new(rewards, [num_envs, 1]), &self.device),
                infos: vec![(); num_envs],
                terminated,
                truncated,
                terminal_observations,
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(2).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            BoxSpace::new_unbounded([1, self.length], &self.device)
        }

        fn num_envs(&self) -> usize {
            self.positions.len()
        }

        fn reset(&mut self) -> Result<Tensor<2>, Self::Error> {
            self.positions.fill(0);
            self.steps.fill(0);
            Ok(self.encode_positions())
        }
    }

    #[test]
    fn sparse_chain_exploration_reaches_goal_with_ppo_and_rnd() {
        let device = Device::flex().autodiff();
        device.seed(42);
        let chain_len = 12;
        let gym = SparseChainMultiGym::new(4, chain_len, 30, device.clone());

        let target = MLP::builder()
            .input_size(chain_len)
            .output_size(16)
            .options((&device, DType::F32))
            .hidden_layer_sizes(vec![16])
            .build()
            .unwrap();
        let predictor = MLP::builder()
            .input_size(chain_len)
            .output_size(16)
            .options((&device, DType::F32))
            .hidden_layer_sizes(vec![32])
            .build()
            .unwrap();

        let mut rnd_env = RndMultiGymWrapper::builder()
            .gym(gym)
            .target_network(target)
            .predictor_network(predictor)
            .optimizer(AdamConfig::new().init())
            .learning_rate(1e-3)
            .extrinsic_coef(1.0)
            .intrinsic_coef(1.0)
            .update_interval(8)
            .build()
            .unwrap();

        let actor = MLP::builder()
            .input_size(chain_len)
            .output_size(2)
            .options((&device, DType::F32))
            .hidden_layer_sizes(vec![32])
            .build()
            .unwrap();
        let critic = MLP::builder()
            .input_size(chain_len)
            .output_size(1)
            .options((&device, DType::F32))
            .hidden_layer_sizes(vec![32])
            .build()
            .unwrap();
        let ppo_network = SeparatePPONetwork::builder()
            .actor_network(ProbabilisticPolicyModel::new(actor, CategoricalDistribution))
            .critic_network(critic)
            .actor_optimizer(AdamConfig::new().init())
            .critic_optimizer(AdamConfig::new().init())
            .actor_learning_rate(3e-3)
            .critic_learning_rate(3e-3)
            .build()
            .unwrap();

        let mut agent = PPOAgent::builder()
            .action_space(rnd_env.action_space())
            .observation_space(rnd_env.observation_space())
            .network_info(ppo_network)
            .batch_size(64)
            .mini_batch_size(32)
            .num_epochs(4)
            .gamma(0.99)
            .ent_coef(0.01)
            .clip_range(ConstantSchedule::new(0.2))
            .advantage_estimator(GAE::new(0.95).unwrap())
            .training_horizon(1024)
            .build()
            .unwrap();

        agent.learn(&mut rnd_env, 1024).unwrap();
        assert_eq!(
            rnd_env.inner().max_position_reached,
            chain_len - 1,
            "expected PPO+RND to explore the full sparse chain"
        );
        assert!(
            rnd_env.inner().goals_reached > 0,
            "expected PPO+RND to reach the sparse goal at least once"
        );
    }
}
