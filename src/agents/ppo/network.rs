use bon::bon;
use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    optim::{GradientsParams, ModuleOptimizer},
    tensor::{Device, Tensor},
};
use std::{marker::PhantomData, sync::Arc};

use super::PPOConfigurationError;
use crate::{
    ClipGradientsError,
    agents::checked_learning_rate,
    models::{Forward, probabilistic_model::ProbabilisticPolicy},
    observation_batch::ObservationBatch,
    parameter_schedule::{ParameterSchedule, ScheduleProgress},
    tensor_operations::{clip_gradients, clip_gradients_with_order},
    tensor_rank::NextRank,
};

struct PPOGradientSelection<'a> {
    gradients: &'a GradientsParams,
    selected: GradientsParams,
}

impl ModuleVisitor for PPOGradientSelection<'_> {
    /// Copies a parameter's rank-D gradient into the actor's store, preserving shape, dtype, and device.
    /// Keeps the combined store intact so shared parameter IDs remain available to the critic optimizer.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(gradient) = self.gradients.get::<D>(param.id) {
            self.selected.register(param.id, gradient);
        }
    }
}

/// Owns a shared model whose output feeds both actor and critic heads.
/// One optimizer updates all three models using one learning rate and schedule.
/// Module operations affect the models. Validation snapshots clone optimizer state and share schedules.
/// Learning-rate schedules must implement `Send + Sync`.
#[derive(Clone)]
pub struct SharedPPONetwork<T: Module, A: Module, C: Module> {
    optimizer: ModuleOptimizer,
    learning_rate: f64,
    learning_rate_schedule: Arc<dyn ParameterSchedule + Send + Sync>,
    model: (T, A, C),
}

impl<T: Module, A: Module, C: Module> std::fmt::Debug for SharedPPONetwork<T, A, C> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SharedPPONetwork")
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl<T: Module, A: Module, C: Module> Module for SharedPPONetwork<T, A, C> {
    fn collect_devices(&self, devices: Vec<Device>) -> Vec<Device> {
        self.model.collect_devices(devices)
    }

    fn fork(mut self, device: &Device) -> Self {
        self.model = self.model.fork(device);
        self
    }

    fn to_device(mut self, device: &Device) -> Self {
        self.model = self.model.to_device(device);
        self
    }

    fn visit<Visitor: ModuleVisitor>(&self, visitor: &mut Visitor) {
        self.model.visit(visitor);
    }

    fn map<Mapper: ModuleMapper>(mut self, mapper: &mut Mapper) -> Self {
        self.model = self.model.map(mapper);
        self
    }

    fn train(mut self) -> Self {
        self.model = self.model.train();
        self
    }

    fn valid(&self) -> Self {
        Self {
            model: self.model.valid(),
            ..self.clone()
        }
    }

    fn materialize(mut self) -> Self {
        self.model = self.model.materialize();
        self
    }
}

#[bon]
impl<T: Module, A: Module, C: Module> SharedPPONetwork<T, A, C> {
    /// Returns a snapshot of the shared model, actor head, and critic head, in that order.
    /// Parameter tensors retain their shape, dtype, device, and current values.
    pub fn models(&self) -> (T, A, C) {
        self.model.clone()
    }

    /// Owns the models and optimizer, and enables training on the models.
    /// Model input and output contracts must agree. Models must share a device; Critic outputs and PPO statistics must use the environment reward dtype.
    /// `learning_rate` is a fixed `f64` or a schedule; rejects a nonpositive or non-finite initial rate.
    #[builder]
    pub fn new(
        #[builder(into)] optimizer: ModuleOptimizer,
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        shared_network: T,
        critic_head: C,
        actor_head: A,
    ) -> Result<Self, PPOConfigurationError> {
        Ok(Self {
            optimizer,
            learning_rate: initial_learning_rate(&*learning_rate)?,
            learning_rate_schedule: learning_rate,
            model: (shared_network, actor_head, critic_head).train(),
        })
    }
}

/// Owns separate actor and critic models with independently configurable optimizers, rates, and schedules.
/// `combined_loss` selects a shared gradient-clipping norm instead of independent actor and critic norms.
/// Module operations affect the models. Validation snapshots clone optimizer state and share schedules.
/// Learning-rate schedules must implement `Send + Sync`.
#[derive(Clone)]
pub struct SeparatePPONetwork<A: Module, C: Module> {
    actor_optimizer: ModuleOptimizer,
    critic_optimizer: ModuleOptimizer,
    combined_optimizer: Option<ModuleOptimizer>,
    deterministic_gradient_norm: bool,
    actor_learning_rate: f64,
    critic_learning_rate: f64,
    actor_learning_rate_schedule: Arc<dyn ParameterSchedule + Send + Sync>,
    critic_learning_rate_schedule: Arc<dyn ParameterSchedule + Send + Sync>,
    model: (A, C),
    combined_loss: bool,
}

impl<A: Module, C: Module> std::fmt::Debug for SeparatePPONetwork<A, C> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SeparatePPONetwork")
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl<A: Module, C: Module> Module for SeparatePPONetwork<A, C> {
    fn collect_devices(&self, devices: Vec<Device>) -> Vec<Device> {
        self.model.collect_devices(devices)
    }

    fn fork(mut self, device: &Device) -> Self {
        self.model = self.model.fork(device);
        self
    }

    fn to_device(mut self, device: &Device) -> Self {
        self.model = self.model.to_device(device);
        self
    }

    fn visit<Visitor: ModuleVisitor>(&self, visitor: &mut Visitor) {
        self.model.visit(visitor);
    }

    fn map<Mapper: ModuleMapper>(mut self, mapper: &mut Mapper) -> Self {
        self.model = self.model.map(mapper);
        self
    }

    fn train(mut self) -> Self {
        self.model = self.model.train();
        self
    }

    fn valid(&self) -> Self {
        Self {
            model: self.model.valid(),
            ..self.clone()
        }
    }

    fn materialize(mut self) -> Self {
        self.model = self.model.materialize();
        self
    }
}

#[bon]
impl<A: Module, C: Module> SeparatePPONetwork<A, C> {
    /// Returns a snapshot of the actor and critic models, in that order.
    /// Parameter tensors retain their shape, dtype, device, and current values.
    pub fn models(&self) -> (A, C) {
        self.model.clone()
    }

    /// Owns the models and optimizers, and enables training on both models.
    /// An optional combined optimizer replaces both optimizers in combined-loss mode and uses the actor learning rate.
    /// In combined-loss mode, `deterministic_gradient_norm` sorts norm contributions before reduction by default.
    /// Models must accept the same native observation kind and share a device. Critic outputs and PPO statistics must use the environment reward dtype.
    /// Learning rates are fixed `f64`s or schedules; rejects nonpositive or non-finite initial rates.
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
        #[builder(into)] combined_optimizer: Option<ModuleOptimizer>,
        #[builder(default = true)] deterministic_gradient_norm: bool,
    ) -> Result<Self, PPOConfigurationError> {
        Ok(Self {
            actor_optimizer,
            critic_optimizer,
            combined_optimizer,
            deterministic_gradient_norm,
            actor_learning_rate: initial_learning_rate(&*actor_learning_rate)?,
            critic_learning_rate: initial_learning_rate(&*critic_learning_rate)?,
            actor_learning_rate_schedule: actor_learning_rate,
            critic_learning_rate_schedule: critic_learning_rate,
            model: (actor_network, critic_network).train(),
            combined_loss,
        })
    }
}

fn initial_learning_rate(schedule: &dyn ParameterSchedule) -> Result<f64, PPOConfigurationError> {
    checked_learning_rate(schedule.value(0.0)).ok_or(PPOConfigurationError::InvalidLearningRate)
}

/// Executes an owned PPO network configuration with observation batch `O` and policy action rank `L`.
/// Validation inputs must have autodiff removed explicitly.
pub trait PPONetwork<O: ObservationBatch, const L: usize>: Module {
    type Latent: Clone;
    type Error: std::fmt::Debug;

    /// Supplies the network and native execution types used to construct an agent.
    /// Use `PPOModelGroup<Self, O, Self::Latent, Tensor<L>>`
    /// for the observation batch, latent representation, and policy-action batch.
    type ModelGroup: PPOModelTypes<Network = Self, Observation = O, Error = Self::Error>;

    /// Maps batched observations `O` to head inputs `Self::Latent`.
    /// Preserves the batch axis. Models own kind and dtype conversions; separate configurations return the input unchanged.
    fn forward_observations(&self, observations: O) -> Result<Self::Latent, Self::Error>;

    /// Returns Float values [batch_size, 1] from head inputs `Self::Latent`.
    /// The critic determines dtype. Training retains model gradients; validation views disable autodiff.
    /// Inputs and model parameters must share a device.
    fn forward_values(&self, observations: Self::Latent) -> Result<Tensor<2>, Self::Error>;

    /// Samples Float policy actions [batch_size, ...action_shape] from head inputs `Self::Latent`.
    /// The policy determines action dtype; the batch axis and model gradient connections remain available.
    fn sample(&self, observations: Self::Latent) -> Result<Tensor<L>, Self::Error>;

    /// Returns modal Float policy actions [batch_size, ...action_shape] from head inputs `Self::Latent`.
    /// Preserves the batch axis. The policy defines action dtype and device requirements.
    fn mode(&self, observations: Self::Latent) -> Result<Tensor<L>, Self::Error>;

    /// Evaluates Float policy actions [batch_size, ...action_shape] for head inputs `Self::Latent`.
    /// Returns log probabilities and entropy [batch_size, 1], preserving dtype and training gradients.
    fn log_prob_and_entropy(
        &self,
        observations: Self::Latent,
        actions: Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), Self::Error>;

    /// Updates owned parameters from actor and critic losses `[1]`, preserving the configuration's clipping and optimizer behavior.
    /// Losses must come from the owned models on their device.
    /// Built-in networks reject a negative or non-finite `gradient_clip` before updating parameters.
    fn backpropagate_loss(
        &mut self,
        actor_loss: Tensor<1>,
        critic_loss: Tensor<1>,
        gradient_clip: f64,
    ) -> Result<(), Self::Error>;

    /// Updates each learning rate from its schedule at the current training progress.
    fn update_learning_rates(&mut self, progress: &ScheduleProgress);

    /// Replaces the shared schedule or both separate schedules, setting each rate to the new schedule's value at `progress`.
    /// Rejects a nonpositive or non-finite rate at `progress` and leaves the current schedules unchanged.
    fn set_learning_rate(
        &mut self,
        learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        progress: &ScheduleProgress,
    ) -> Result<(), PPOConfigurationError>;
}

impl<T, P, C, O, const L: usize> PPONetwork<O, L> for SharedPPONetwork<T, P, C>
where
    O: ObservationBatch,
    T: Module + Forward<O, Output = P::Observation, Error: std::fmt::Debug>,
    Tensor<L>: NextRank,
    P: Module + ProbabilisticPolicy<L, Error: std::fmt::Debug>,
    C: Module + Forward<P::Observation, Output = Tensor<2>, Error: std::fmt::Debug>,
{
    type ModelGroup = PPOModelGroup<Self, O, P::Observation, Tensor<L>>;

    type Latent = P::Observation;
    type Error = PPONetworkError<P::Error, C::Error, T::Error>;

    /// Forwards batched observations `O` through the shared model into head inputs `P::Observation`, preserving batch size.
    /// Retains the model gradient graph.
    fn forward_observations(&self, observations: O) -> Result<Self::Latent, Self::Error> {
        let model = &self.model.0;
        model.forward(observations).map_err(PPONetworkError::Shared)
    }

    /// Returns Float critic values [batch_size, 1] from head inputs, preserving critic dtype and training gradients.
    fn forward_values(&self, observations: Self::Latent) -> Result<Tensor<2>, Self::Error> {
        let model = &self.model.2;
        model.forward(observations).map_err(PPONetworkError::Critic)
    }

    /// Samples rank-L Float actions from head inputs, preserving policy dtype.
    fn sample(&self, observations: Self::Latent) -> Result<Tensor<L>, Self::Error> {
        let model = &self.model.1;
        model.sample(observations).map_err(PPONetworkError::Policy)
    }

    /// Returns rank-L modal Float actions from head inputs, preserving policy dtype.
    fn mode(&self, observations: Self::Latent) -> Result<Tensor<L>, Self::Error> {
        let model = &self.model.1;
        model.mode(observations).map_err(PPONetworkError::Policy)
    }

    /// Evaluates rank-L Float actions for head inputs, returning policy statistics [batch_size, 1].
    /// Retains training gradients and dtype; input and action batch sizes and devices must match.
    fn log_prob_and_entropy(
        &self,
        observations: Self::Latent,
        actions: Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), Self::Error> {
        let model = &self.model.1;
        model
            .log_prob_and_entropy(observations, actions)
            .map_err(PPONetworkError::Policy)
    }

    /// Updates the shared model and both heads from losses `[1]`, clipping one global norm before a single optimizer step.
    fn backpropagate_loss(
        &mut self,
        actor_loss: Tensor<1>,
        critic_loss: Tensor<1>,
        gradient_clip: f64,
    ) -> Result<(), Self::Error> {
        let total_loss = actor_loss + critic_loss;
        let mut total_grad = GradientsParams::from_grads(total_loss.backward(), &self.model);
        clip_gradients(&self.model, &mut total_grad, gradient_clip)?;
        self.model = self
            .optimizer
            .step(self.learning_rate, self.model.clone(), total_grad);
        Ok(())
    }

    fn update_learning_rates(&mut self, progress: &ScheduleProgress) {
        self.learning_rate = progress.parameter(&*self.learning_rate_schedule);
    }

    fn set_learning_rate(
        &mut self,
        learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        progress: &ScheduleProgress,
    ) -> Result<(), PPOConfigurationError> {
        self.learning_rate = checked_learning_rate(progress.parameter(&*learning_rate))
            .ok_or(PPOConfigurationError::InvalidLearningRate)?;
        self.learning_rate_schedule = learning_rate;
        Ok(())
    }
}

impl<P, C, const L: usize> PPONetwork<P::Observation, L> for SeparatePPONetwork<P, C>
where
    P: Module + ProbabilisticPolicy<L, Error: std::fmt::Debug>,
    Tensor<L>: NextRank,
    C: Module + Forward<P::Observation, Output = Tensor<2>, Error: std::fmt::Debug>,
{
    type ModelGroup = PPOModelGroup<Self, P::Observation, P::Observation, Tensor<L>>;

    type Latent = P::Observation;
    type Error = PPONetworkError<P::Error, C::Error>;

    /// Returns batched observations unchanged, preserving kind, dtype, device, and gradients.
    fn forward_observations(
        &self,
        observations: P::Observation,
    ) -> Result<Self::Latent, Self::Error> {
        Ok(observations)
    }

    /// Returns Float critic values [batch_size, 1] from batched observations, preserving critic dtype and training gradients.
    fn forward_values(&self, observations: Self::Latent) -> Result<Tensor<2>, Self::Error> {
        let model = &self.model.1;
        model.forward(observations).map_err(PPONetworkError::Critic)
    }

    /// Samples rank-L Float actions from batched observations. Preserves policy dtype.
    fn sample(&self, observations: Self::Latent) -> Result<Tensor<L>, Self::Error> {
        let model = &self.model.0;
        model.sample(observations).map_err(PPONetworkError::Policy)
    }

    /// Returns rank-L modal Float actions from batched observations. Preserves policy dtype.
    fn mode(&self, observations: Self::Latent) -> Result<Tensor<L>, Self::Error> {
        let model = &self.model.0;
        model.mode(observations).map_err(PPONetworkError::Policy)
    }

    /// Evaluates rank-L Float actions for batched observations, returning policy statistics [batch_size, 1].
    /// Retains policy gradients and dtype; input and action batch sizes and devices must match.
    fn log_prob_and_entropy(
        &self,
        observations: Self::Latent,
        actions: Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), Self::Error> {
        let model = &self.model.0;
        model
            .log_prob_and_entropy(observations, actions)
            .map_err(PPONetworkError::Policy)
    }

    /// Updates separate models from losses `[1]`, using the configured combined or independent clipping norms.
    fn backpropagate_loss(
        &mut self,
        actor_loss: Tensor<1>,
        critic_loss: Tensor<1>,
        gradient_clip: f64,
    ) -> Result<(), Self::Error> {
        match self.combined_loss {
            true => {
                let total_loss = actor_loss + critic_loss;
                let models = self.model.clone();
                let mut total_grad = GradientsParams::from_grads(total_loss.backward(), &models);
                clip_gradients_with_order(
                    &models,
                    &mut total_grad,
                    gradient_clip,
                    self.deterministic_gradient_norm,
                )?;
                if let Some(optimizer) = &mut self.combined_optimizer {
                    self.model = optimizer.step(self.actor_learning_rate, models, total_grad);
                    return Ok(());
                }
                let mut actor_gradients = PPOGradientSelection {
                    gradients: &total_grad,
                    selected: GradientsParams::new(),
                };
                self.model.0.visit(&mut actor_gradients);
                self.model.0 = self.actor_optimizer.step(
                    self.actor_learning_rate,
                    self.model.0.clone(),
                    actor_gradients.selected,
                );
                self.model.1 = self.critic_optimizer.step(
                    self.critic_learning_rate,
                    self.model.1.clone(),
                    total_grad,
                );
            }
            false => {
                let mut actor_grad =
                    GradientsParams::from_grads(actor_loss.backward(), &self.model.0);
                clip_gradients(&self.model.0, &mut actor_grad, gradient_clip)?;
                self.model.0 = self.actor_optimizer.step(
                    self.actor_learning_rate,
                    self.model.0.clone(),
                    actor_grad,
                );

                let mut critic_grad =
                    GradientsParams::from_grads(critic_loss.backward(), &self.model.1);
                clip_gradients(&self.model.1, &mut critic_grad, gradient_clip)?;
                self.model.1 = self.critic_optimizer.step(
                    self.critic_learning_rate,
                    self.model.1.clone(),
                    critic_grad,
                );
            }
        }
        Ok(())
    }

    fn update_learning_rates(&mut self, progress: &ScheduleProgress) {
        self.actor_learning_rate = progress.parameter(&*self.actor_learning_rate_schedule);
        self.critic_learning_rate = progress.parameter(&*self.critic_learning_rate_schedule);
    }

    fn set_learning_rate(
        &mut self,
        learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        progress: &ScheduleProgress,
    ) -> Result<(), PPOConfigurationError> {
        let rate = checked_learning_rate(progress.parameter(&*learning_rate))
            .ok_or(PPOConfigurationError::InvalidLearningRate)?;
        self.actor_learning_rate = rate;
        self.critic_learning_rate = rate;
        self.actor_learning_rate_schedule = learning_rate.clone();
        self.critic_learning_rate_schedule = learning_rate;
        Ok(())
    }
}

/// Groups the owned network configuration and native execution tensor types without adding execution methods.
pub trait PPOModelTypes {
    type Network;
    type Observation: ObservationBatch;
    type Action: NextRank;
    type Error: std::fmt::Debug;
}

/// A type-only group for the network configuration and native observation, latent, and policy-action tensors.
/// PPO stores the actual models and tensors directly; this group contains no runtime values.
pub struct PPOModelGroup<N, O = Tensor<2>, H = O, L = Tensor<2>> {
    types: PhantomData<(N, O, H, L)>,
}

#[derive(Debug, thiserror::Error)]
pub enum PPONetworkError<
    AE: std::fmt::Debug,
    CE: std::fmt::Debug,
    TE: std::fmt::Debug = std::convert::Infallible,
> {
    #[error("policy failed: {0}")]
    Policy(#[source] AE),
    #[error("critic failed: {0}")]
    Critic(#[source] CE),
    #[error("shared model failed: {0}")]
    Shared(#[source] TE),
    #[error("gradient clipping failed: {0}")]
    ClipGradients(#[from] ClipGradientsError),
}

impl<N, O, const L: usize> PPOModelTypes for PPOModelGroup<N, O, N::Latent, Tensor<L>>
where
    O: ObservationBatch,
    N: PPONetwork<O, L>,
    Tensor<L>: NextRank,
{
    type Network = N;
    type Observation = O;
    type Action = Tensor<L>;
    type Error = N::Error;
}

#[cfg(test)]
mod tests {
    use burn::{
        module::{Module, ModuleVisitor, Param, ParamGroup},
        nn::{Dropout, DropoutConfig, Initializer, Linear, LinearConfig, Relu},
        optim::{AdamConfig, GradientsParams, SgdConfig},
        tensor::{DType, Device, Tensor},
    };

    use super::super::{
        PPOAgent,
        tests::{NoopLogger, TwoStepTestGym, assert_close, mlp},
    };
    use super::{
        PPOConfigurationError, PPONetwork, PPONetworkError, SeparatePPONetwork, SharedPPONetwork,
    };
    use crate::{
        ClipGradientsError,
        agents::Agent,
        distributions::{CategoricalDistribution, GaussianDistribution},
        gym::{MultiGym, VectorizedGymWrapper},
        models::{Forward, probabilistic_model::ProbabilisticPolicyModel},
        parameter_schedule::{LinearSchedule, ScheduleProgress},
        spaces::BoxSpace,
    };
    use std::convert::Infallible;

    fn layer(device: &Device) -> Linear {
        LinearConfig::new(2, 2)
            .with_initializer(Initializer::Constant { value: 0.5 })
            .init(device)
            .valid()
    }

    #[derive(Module, Debug)]
    struct DropoutTrunk {
        dropout: Dropout,
    }

    impl Forward<Tensor<2>> for DropoutTrunk {
        type Output = Tensor<2>;
        type Error = Infallible;

        /// Applies dropout to `[batch_size, features]`, preserving shape, dtype, and device.
        fn forward(&self, observations: Tensor<2>) -> Result<Tensor<2>, Self::Error> {
            Ok(self.dropout.forward(observations))
        }
    }

    #[test]
    fn networks_traverse_and_map_parameters() {
        let device = Device::flex().autodiff();
        let shared = SharedPPONetwork::builder()
            .shared_network(layer(&device))
            .actor_head(layer(&device))
            .critic_head(layer(&device))
            .optimizer(SgdConfig::new().init())
            .learning_rate(0.01)
            .build()
            .unwrap();
        assert_eq!(shared.num_params(), 18);
        assert_eq!(shared.devices(), vec![device.clone()]);
        let frozen = shared.freeze_group(ParamGroup::from_path("1.weight"));
        assert!(!frozen.model.1.weight.is_require_grad());
        assert!(frozen.model.0.weight.is_require_grad());
        assert!(frozen.model.2.weight.is_require_grad());

        let separate = SeparatePPONetwork::builder()
            .actor_network(layer(&device))
            .critic_network(layer(&device))
            .actor_optimizer(SgdConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
            .actor_learning_rate(0.01)
            .critic_learning_rate(0.01)
            .build()
            .unwrap();
        assert_eq!(separate.num_params(), 12);
        let frozen = separate.freeze_group(ParamGroup::from_path("1.weight"));
        assert!(frozen.model.0.weight.is_require_grad());
        assert!(!frozen.model.1.weight.is_require_grad());
    }

    #[test]
    fn validation_networks_share_captured_schedules() {
        let start = 0.01;
        let shared = SharedPPONetwork::builder()
            .shared_network(Relu)
            .actor_head(Relu)
            .critic_head(Relu)
            .optimizer(SgdConfig::new().init())
            .learning_rate(move |progress| start * (1.0 - progress))
            .build()
            .unwrap();
        let validation = shared.valid();
        assert!(std::sync::Arc::ptr_eq(
            &shared.learning_rate_schedule,
            &validation.learning_rate_schedule,
        ));
        assert_eq!(validation.learning_rate_schedule.value(0.5), 0.005);

        let separate = SeparatePPONetwork::builder()
            .actor_network(Relu)
            .critic_network(Relu)
            .actor_optimizer(SgdConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
            .actor_learning_rate(move |progress| start * (1.0 - progress))
            .critic_learning_rate(move |progress| start * (1.0 - progress))
            .build()
            .unwrap();
        let validation = separate.valid();
        assert!(std::sync::Arc::ptr_eq(
            &separate.actor_learning_rate_schedule,
            &validation.actor_learning_rate_schedule,
        ));
        assert!(std::sync::Arc::ptr_eq(
            &separate.critic_learning_rate_schedule,
            &validation.critic_learning_rate_schedule,
        ));
    }

    #[test]
    fn validation_views_preserve_training_flags_and_frozen_parameters() {
        let device = Device::flex().autodiff().gradient_checkpointing();
        let network = SharedPPONetwork::builder()
            .shared_network(DropoutTrunk {
                dropout: DropoutConfig::new(0.5).init(),
            })
            .actor_head(ProbabilisticPolicyModel::new(
                layer(&device),
                CategoricalDistribution,
            ))
            .critic_head(
                LinearConfig::new(2, 1)
                    .with_initializer(Initializer::Constant { value: 0.5 })
                    .init(&device)
                    .no_grad(),
            )
            .optimizer(SgdConfig::new().init())
            .learning_rate(0.01)
            .build()
            .unwrap();
        let critic_id = network.model.2.weight.id;
        let observations = Tensor::<2>::ones([2, 2], &device);

        {
            let validation = Module::valid(&network);
            assert!(!validation.model.0.dropout.training.is_enabled());
            assert!(network.model.0.dropout.training.is_enabled());
            assert_eq!(validation.model.2.weight.id, critic_id);
            assert_eq!(
                validation.model.2.weight.val().to_data(),
                network.model.2.weight.val().to_data(),
            );
            let latent = validation
                .forward_observations(observations.without_autodiff())
                .unwrap();
            assert!(!latent.device().is_autodiff());
            assert_eq!(latent.to_data().try_to_vec::<f32>().unwrap(), [1.0; 4]);
        }

        assert!(network.model.0.dropout.training.is_enabled());
        assert!(!network.model.2.weight.is_require_grad());
        assert_eq!(network.model.2.weight.id, critic_id);
        assert_eq!(
            network
                .model
                .2
                .weight
                .val()
                .device()
                .gradient_checkpointing_strategy(),
            device.gradient_checkpointing_strategy(),
        );
    }

    #[test]
    fn shared_validation_views_disable_gradients_and_refresh_after_updates() {
        let device = Device::flex().autodiff();
        let mut network = SharedPPONetwork::builder()
            .shared_network(layer(&device))
            .actor_head(ProbabilisticPolicyModel::new(
                layer(&device),
                CategoricalDistribution,
            ))
            .critic_head(
                LinearConfig::new(2, 1)
                    .with_initializer(Initializer::Constant { value: 0.5 })
                    .init(&device),
            )
            .optimizer(SgdConfig::new().init())
            .learning_rate(0.01)
            .build()
            .unwrap();
        let observations = Tensor::from_data([[1.0f32, 2.0], [3.0, 4.0]], &device);

        let previous = {
            let validation = Module::valid(&network);
            let latent = PPONetwork::<Tensor<2>, 2>::forward_observations(
                &validation,
                observations.clone().without_autodiff(),
            )
            .unwrap();
            let values =
                PPONetwork::<Tensor<2>, 2>::forward_values(&validation, latent.clone()).unwrap();
            let actions = PPONetwork::<Tensor<2>, 2>::mode(&validation, latent.clone()).unwrap();
            let (log_probs, entropy) = PPONetwork::<Tensor<2>, 2>::log_prob_and_entropy(
                &validation,
                latent.clone(),
                actions,
            )
            .unwrap();
            assert!(!latent.device().is_autodiff());
            assert!(!values.is_require_grad());
            assert!(!log_probs.is_require_grad());
            assert!(!entropy.is_require_grad());
            let previous = values.to_data().try_to_vec::<f32>().unwrap();
            assert!(network.models().0.weight.is_require_grad());

            previous
        };

        let latent =
            PPONetwork::<Tensor<2>, 2>::forward_observations(&network, observations.clone())
                .unwrap();
        let values = PPONetwork::<Tensor<2>, 2>::forward_values(&network, latent.clone()).unwrap();
        let actions = PPONetwork::<Tensor<2>, 2>::mode(&network, latent.clone()).unwrap();
        let (log_probs, _) =
            PPONetwork::<Tensor<2>, 2>::log_prob_and_entropy(&network, latent, actions).unwrap();
        assert!(values.device().is_autodiff());
        assert!(log_probs.device().is_autodiff());
        PPONetwork::<Tensor<2>, 2>::backpropagate_loss(
            &mut network,
            -log_probs.mean(),
            values.square().mean(),
            1.0,
        )
        .unwrap();

        let validation = Module::valid(&network);
        let latent = PPONetwork::<Tensor<2>, 2>::forward_observations(
            &validation,
            observations.without_autodiff(),
        )
        .unwrap();
        let current = PPONetwork::<Tensor<2>, 2>::forward_values(&validation, latent)
            .unwrap()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            previous
                .iter()
                .zip(current)
                .any(|(before, after)| (before - after).abs() > 1e-6)
        );
    }

    #[test]
    fn backpropagate_loss_rejects_invalid_gradient_clipping() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        for combined_loss in [false, true] {
            let mut network = SeparatePPONetwork::builder()
                .actor_network(ProbabilisticPolicyModel::new(
                    layer(&device),
                    CategoricalDistribution,
                ))
                .critic_network(LinearConfig::new(2, 1).init(&device))
                .actor_optimizer(SgdConfig::new().init())
                .critic_optimizer(SgdConfig::new().init())
                .actor_learning_rate(0.01)
                .critic_learning_rate(0.01)
                .combined_loss(combined_loss)
                .build()
                .unwrap();
            let observations = Tensor::from_data([[1.0f32, 2.0]], &device);
            let values =
                PPONetwork::<Tensor<2>, 2>::forward_values(&network, observations.clone()).unwrap();
            let actions = PPONetwork::<Tensor<2>, 2>::mode(&network, observations.clone()).unwrap();
            let (log_probs, _) =
                PPONetwork::<Tensor<2>, 2>::log_prob_and_entropy(&network, observations, actions)
                    .unwrap();
            assert!(matches!(
                PPONetwork::<Tensor<2>, 2>::backpropagate_loss(
                    &mut network,
                    -log_probs.mean(),
                    values.square().mean(),
                    f64::NAN,
                ),
                Err(PPONetworkError::ClipGradients(
                    ClipGradientsError::InvalidMaxNorm
                ))
            ));
        }
    }

    #[test]
    fn separate_validation_views_preserve_training_models_and_gradient_flow() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let mut network = SeparatePPONetwork::builder()
            .actor_network(ProbabilisticPolicyModel::new(
                layer(&device),
                CategoricalDistribution,
            ))
            .critic_network(LinearConfig::new(2, 1).init(&device))
            .actor_optimizer(SgdConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
            .actor_learning_rate(0.01)
            .critic_learning_rate(0.01)
            .build()
            .unwrap();
        let observations = Tensor::from_data([[1.0f32, 2.0], [3.0, 4.0]], &device);

        {
            let validation = Module::valid(&network);
            let values = PPONetwork::<Tensor<2>, 2>::forward_values(
                &validation,
                observations.clone().without_autodiff(),
            )
            .unwrap();
            let actions = PPONetwork::<Tensor<2>, 2>::mode(
                &validation,
                observations.clone().without_autodiff(),
            )
            .unwrap();
            let (log_probs, entropy) = PPONetwork::<Tensor<2>, 2>::log_prob_and_entropy(
                &validation,
                observations.clone().without_autodiff(),
                actions,
            )
            .unwrap();
            assert!(!values.device().is_autodiff());
            assert!(!log_probs.is_require_grad());
            assert!(!entropy.is_require_grad());
            assert!(network.models().1.weight.is_require_grad());
        }

        let values =
            PPONetwork::<Tensor<2>, 2>::forward_values(&network, observations.clone()).unwrap();
        let actions = PPONetwork::<Tensor<2>, 2>::mode(&network, observations.clone()).unwrap();
        let (log_probs, _) =
            PPONetwork::<Tensor<2>, 2>::log_prob_and_entropy(&network, observations, actions)
                .unwrap();
        assert!(values.device().is_autodiff());
        assert!(log_probs.device().is_autodiff());
        let before = network
            .models()
            .1
            .weight
            .val()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        PPONetwork::<Tensor<2>, 2>::backpropagate_loss(
            &mut network,
            -log_probs.mean(),
            values.square().mean(),
            1.0,
        )
        .unwrap();
        let after = network
            .models()
            .1
            .weight
            .val()
            .to_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert!(
            before
                .iter()
                .zip(after)
                .any(|(before, after)| (before - after).abs() > 1e-6)
        );
    }

    #[test]
    fn shared_builder_owns_models_and_enables_parameter_gradients() {
        let device = Device::flex().autodiff();
        let network = SharedPPONetwork::builder()
            .shared_network(layer(&device))
            .actor_head(layer(&device))
            .critic_head(layer(&device))
            .optimizer(SgdConfig::new().init())
            .learning_rate(|progress| 0.001 * (1.0 - progress))
            .build()
            .unwrap();
        let mut network = network;

        assert!(network.model.0.weight.val().is_require_grad());
        assert!(network.model.1.weight.val().is_require_grad());
        assert!(network.model.2.weight.val().is_require_grad());
        assert_eq!(network.learning_rate, 0.001);
        assert_eq!(network.learning_rate_schedule.value(0.5), 0.0005);

        let models = (network.model.0, network.model.1, network.model.2);
        let loss =
            models.0.weight.val().sum() + models.1.weight.val().sum() + models.2.weight.val().sum();
        let gradients = GradientsParams::from_grads(loss.backward(), &models);
        let models = network
            .optimizer
            .step(network.learning_rate, models, gradients);
        for model in [models.0, models.1, models.2] {
            assert!(
                (model.weight.val().into_data().try_to_vec::<f32>().unwrap()[0] - 0.499).abs()
                    < 1e-6
            );
        }
    }

    #[test]
    fn separate_builder_preserves_independent_rates_and_combined_loss() {
        let device = Device::flex().autodiff();
        let network = SeparatePPONetwork::builder()
            .actor_network(layer(&device))
            .critic_network(layer(&device))
            .actor_optimizer(AdamConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
            .actor_learning_rate(|progress| 0.001 * (1.0 - progress))
            .critic_learning_rate(|progress| 0.002 * (1.0 - progress))
            .combined_loss(true)
            .build()
            .unwrap();
        let mut network = network;

        assert!(network.model.0.weight.val().is_require_grad());
        assert!(network.model.1.weight.val().is_require_grad());
        assert_eq!(network.actor_learning_rate, 0.001);
        assert_eq!(network.critic_learning_rate, 0.002);
        assert_eq!(network.actor_learning_rate_schedule.value(0.5), 0.0005);
        assert_eq!(network.critic_learning_rate_schedule.value(0.5), 0.001);
        assert!(network.combined_loss);

        let actor_gradients = GradientsParams::from_grads(
            network.model.0.weight.val().sum().backward(),
            &network.model.0,
        );
        let critic_gradients = GradientsParams::from_grads(
            network.model.1.weight.val().sum().backward(),
            &network.model.1,
        );
        let actor = network.actor_optimizer.step(
            network.actor_learning_rate,
            network.model.0,
            actor_gradients,
        );
        let critic = network.critic_optimizer.step(
            network.critic_learning_rate,
            network.model.1,
            critic_gradients,
        );
        assert!(
            (actor.weight.val().into_data().try_to_vec::<f32>().unwrap()[0] - 0.499).abs() < 1e-6
        );
        assert!(
            (critic.weight.val().into_data().try_to_vec::<f32>().unwrap()[0] - 0.498).abs() < 1e-6
        );
    }

    #[test]
    fn network_builders_reject_invalid_learning_rates() {
        for rate in [0.0, -0.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let shared = SharedPPONetwork::builder()
                .shared_network(Relu)
                .actor_head(Relu)
                .critic_head(Relu)
                .optimizer(SgdConfig::new().init())
                .learning_rate(rate)
                .build();
            assert!(matches!(
                shared,
                Err(PPOConfigurationError::InvalidLearningRate)
            ));

            for (actor_rate, critic_rate) in [(rate, 0.001), (0.001, rate)] {
                let separate = SeparatePPONetwork::builder()
                    .actor_network(Relu)
                    .critic_network(Relu)
                    .actor_optimizer(SgdConfig::new().init())
                    .critic_optimizer(SgdConfig::new().init())
                    .actor_learning_rate(actor_rate)
                    .critic_learning_rate(critic_rate)
                    .build();
                assert!(matches!(
                    separate,
                    Err(PPOConfigurationError::InvalidLearningRate)
                ));
            }
        }
    }

    #[test]
    fn combined_optimizer_uses_actor_rate_for_both_models() {
        let device = Device::flex().autodiff();
        let linear = |outputs| {
            LinearConfig::new(4, outputs)
                .with_initializer(Initializer::Constant { value: 0.0 })
                .init(&device)
        };
        let mut network = SeparatePPONetwork::builder()
            .actor_network(ProbabilisticPolicyModel::new(
                linear(2),
                CategoricalDistribution,
            ))
            .critic_network(linear(1))
            .actor_optimizer(SgdConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
            .combined_optimizer(SgdConfig::new().init())
            .actor_learning_rate(0.1)
            .critic_learning_rate(0.01)
            .combined_loss(true)
            .deterministic_gradient_norm(false)
            .build()
            .unwrap();
        let observation = Tensor::<2>::zeros([1, 4], &device);
        let actor_prediction = network.model.0.module().forward(observation.clone());
        let critic_prediction = network.model.1.forward(observation.clone());
        network
            .backpropagate_loss(actor_prediction.sum(), critic_prediction.sum(), 100.0)
            .unwrap();
        let actor = network
            .model
            .0
            .module()
            .forward(observation.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let critic = network
            .model
            .1
            .forward(observation)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(actor, [-0.1; 2]);
        assert_eq!(critic, [-0.1]);
    }

    #[test]
    fn separate_updates_both_models_with_combined_or_independent_losses() {
        struct Parameters(Vec<f32>);

        impl ModuleVisitor for Parameters {
            /// Reads each rank-D Float parameter to the host in visit order, preserving its shape and the model.
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0
                    .extend(param.val().into_data().try_to_vec::<f32>().unwrap());
            }
        }
        let device = Device::flex().autodiff();
        let mut updates = Vec::new();
        for combined in [false, true] {
            let actor =
                ProbabilisticPolicyModel::new(mlp(4, 6, &device), GaussianDistribution::default());
            let critic = mlp(4, 1, &device);
            let mut before_actor = Parameters(Vec::new());
            let mut before_critic = Parameters(Vec::new());
            actor.visit(&mut before_actor);
            critic.visit(&mut before_critic);
            let networks = SeparatePPONetwork::builder()
                .actor_network(actor)
                .critic_network(critic)
                .actor_optimizer(SgdConfig::new().init())
                .critic_optimizer(SgdConfig::new().init())
                .actor_learning_rate(0.01)
                .critic_learning_rate(0.02)
                .combined_loss(combined)
                .build()
                .unwrap();
            let mut agent = PPOAgent::<_, _, _, Infallible>::builder()
                .action_space(BoxSpace::new_with_universal_bounds(
                    [1, 3],
                    -1.0,
                    1.0,
                    &device,
                ))
                .observation_space(BoxSpace::new_unbounded([1, 4], &device))
                .network_info(networks)
                .normalize_advantage(false)
                .gradient_clip(100.0)
                .training_horizon(1)
                .build()
                .unwrap();
            let losses = agent
                .compute_loss()
                .observations(Tensor::ones([2, 4], (&device, DType::F32)))
                .actions(Tensor::full([2, 3], 0.1, (&device, DType::F32)))
                .old_log_probs(Tensor::zeros([2, 1], (&device, DType::F32)))
                .advantages(Tensor::ones([2, 1], (&device, DType::F32)))
                .returns(Tensor::ones([2, 1], (&device, DType::F32)))
                .rewards(Tensor::ones([2, 1], (&device, DType::F32)))
                .explained_variance(Tensor::zeros([1], (&device, DType::F32)))
                .clip_range(0.2)
                .call()
                .unwrap();
            agent.backpropagate_loss(losses).unwrap();
            let network = &agent.network_info;
            let mut after_actor = Parameters(Vec::new());
            let mut after_critic = Parameters(Vec::new());
            network.model.0.visit(&mut after_actor);
            network.model.1.visit(&mut after_critic);
            assert_ne!(before_actor.0, after_actor.0);
            assert_ne!(before_critic.0, after_critic.0);
            updates.push((after_actor.0, after_critic.0));
        }
        assert_eq!(updates[0], updates[1]);
    }

    #[test]
    fn shared_agent_runs_collection_training_actions_and_observation_reset() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let mut env: VectorizedGymWrapper<TwoStepTestGym, usize> = vec![
            TwoStepTestGym::new(device.clone(), false),
            TwoStepTestGym::new(device.clone(), false),
        ]
        .try_into()
        .unwrap();
        let actor = ProbabilisticPolicyModel::new(mlp(4, 2, &device), CategoricalDistribution);
        let networks = SharedPPONetwork::builder()
            .shared_network(mlp(4, 4, &device))
            .actor_head(actor)
            .critic_head(mlp(4, 1, &device))
            .optimizer(SgdConfig::new().init())
            .learning_rate(LinearSchedule::new(1e-3, 1e-4))
            .build()
            .unwrap();
        let mut logger = NoopLogger::default();
        let mut agent = PPOAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .network_info(networks)
            .batch_size(2)
            .mini_batch_size(2)
            .num_epochs(1)
            .training_horizon(10)
            .logger(&mut logger)
            .build()
            .unwrap();
        agent.learn(&mut env, 2).unwrap();
        let observations = agent.current_observations.as_ref().unwrap().clone();
        assert_eq!(agent.act(&observations, &mut ()).unwrap().dims(), [2, 1]);
        assert_eq!(
            agent.act_deterministic(&observations).unwrap().dims(),
            [2, 1]
        );
        assert_eq!(agent.episode_tracker.environment_count(), 2);
        let network = &agent.network_info;
        assert_close(network.learning_rate, 0.00082);
        agent
            .set_learning_rate(LinearSchedule::new(0.5, 0.0))
            .unwrap();
        assert_close(agent.network_info.learning_rate, 0.4);
        assert!(matches!(
            agent.set_learning_rate(-1.0),
            Err(PPOConfigurationError::InvalidLearningRate)
        ));
        assert_close(agent.network_info.learning_rate, 0.4);
        agent.reset_current_observations();
        assert!(agent.current_observations.is_none());
        assert_eq!(agent.episode_tracker.environment_count(), 0);
        assert_eq!(logger.updates, 1);
    }

    #[test]
    fn schedules_continue_across_learn_calls() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let mut env: VectorizedGymWrapper<TwoStepTestGym, usize> = vec![
            TwoStepTestGym::new(device.clone(), false),
            TwoStepTestGym::new(device.clone(), false),
        ]
        .try_into()
        .unwrap();
        let actor = ProbabilisticPolicyModel::new(mlp(4, 2, &device), CategoricalDistribution);
        let networks = SeparatePPONetwork::builder()
            .actor_optimizer(SgdConfig::new().init())
            .critic_optimizer(SgdConfig::new().init())
            .actor_network(actor)
            .critic_network(mlp(4, 1, &device))
            .actor_learning_rate(LinearSchedule::new(1e-3, 1e-4))
            .critic_learning_rate(LinearSchedule::new(1e-3, 1e-4))
            .build()
            .unwrap();
        let mut logger = NoopLogger::default();
        let mut agent = PPOAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .network_info(networks)
            .batch_size(2)
            .mini_batch_size(2)
            .num_epochs(1)
            .clip_range(LinearSchedule::new(0.2, 0.1))
            .training_horizon(10)
            .logger(&mut logger)
            .build()
            .unwrap();
        for (steps, rate, clip) in [(2, 0.00082, 0.18), (4, 0.00064, 0.16)] {
            agent.learn(&mut env, 2).unwrap();
            assert_eq!(agent.schedule_progress.elapsed_steps(), steps);
            assert_close(agent.schedule_progress.parameter(&*agent.clip_range), clip);
            let network = &agent.network_info;
            assert_close(network.actor_learning_rate, rate);
            assert_close(network.critic_learning_rate, rate);
            if steps == 2 {
                let saved = agent.schedule_progress();
                assert_eq!(saved.training_horizon(), Some(10));
                agent.set_schedule_progress(ScheduleProgress::new(None).unwrap());
                assert_eq!(agent.schedule_progress().training_horizon(), None);
                agent.set_schedule_progress(saved);
                assert_eq!(agent.schedule_progress(), saved);
            }
        }
        let observations = Tensor::zeros([2, 4], (&device, DType::F32));
        assert_eq!(agent.act(&observations, &mut ()).unwrap().dims(), [2, 1]);
        assert_eq!(
            agent.act_deterministic(&observations).unwrap().dims(),
            [2, 1]
        );
        agent
            .set_learning_rate(LinearSchedule::new(0.5, 0.0))
            .unwrap();
        let network = &agent.network_info;
        assert_close(network.actor_learning_rate, 0.3);
        assert_close(network.critic_learning_rate, 0.3);
        agent.learn(&mut env, 2).unwrap();
        let network = &agent.network_info;
        assert_close(network.actor_learning_rate, 0.2);
        assert_close(network.critic_learning_rate, 0.2);
        assert_eq!(logger.updates, 3);
    }

    #[test]
    fn failed_first_learn_does_not_fix_default_horizon() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        let env = |count| -> VectorizedGymWrapper<TwoStepTestGym, usize> {
            (0..count)
                .map(|_| TwoStepTestGym::new(device.clone(), false))
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        };
        let mut invalid_env = env(3);
        let mut valid_env = env(2);
        let actor = ProbabilisticPolicyModel::new(mlp(4, 2, &device), CategoricalDistribution);
        let networks = SharedPPONetwork::builder()
            .shared_network(mlp(4, 4, &device))
            .actor_head(actor)
            .critic_head(mlp(4, 1, &device))
            .optimizer(SgdConfig::new().init())
            .learning_rate(1e-3)
            .build()
            .unwrap();
        let mut agent = PPOAgent::builder()
            .action_space(valid_env.action_space())
            .observation_space(valid_env.observation_space())
            .network_info(networks)
            .batch_size(2)
            .mini_batch_size(2)
            .num_epochs(1)
            .clip_range(LinearSchedule::new(0.2, 0.1))
            .build()
            .unwrap();
        assert!(matches!(
            agent.learn(&mut invalid_env, 100),
            Err(super::super::PPOError::ConfigurationError(
                PPOConfigurationError::BatchNotDivisibleByEnvironmentCount
            ))
        ));
        agent.learn(&mut valid_env, 4).unwrap();
        assert_close(agent.schedule_progress.parameter(&*agent.clip_range), 0.1);
    }
}
