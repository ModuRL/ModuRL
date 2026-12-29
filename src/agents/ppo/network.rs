use bon::bon;
use burn::{
    module::{Module, ModuleVisitor, Param},
    optim::{GradientsParams, ModuleOptimizer},
    tensor::Tensor,
};
use std::{marker::PhantomData, sync::Arc};

use super::PPOConfigurationError;
use crate::{
    ClipGradientsError,
    agents::checked_learning_rate,
    models::{Forward, probabilistic_model::ProbabilisticPolicy},
    observation_batch::ObservationBatch,
    parameter_schedule::{ParameterSchedule, ScheduleProgress},
    tensor_operations::clip_gradients,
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

/// Borrowed shared backbone and actor head passed into PPO/A2C `act`, `act_for_training`, and `act_deterministic`.
#[derive(bon::Builder)]
pub struct SharedPPOActModels<'m, T, A> {
    pub(crate) shared: &'m T,
    pub(crate) actor: &'m A,
}

impl<T, A> Clone for SharedPPOActModels<'_, T, A> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, A> Copy for SharedPPOActModels<'_, T, A> {}

/// Borrowed shared backbone, actor head, critic head, and optimizer passed into PPO/A2C `learn` / `learn_from_timesteps`.
#[derive(bon::Builder)]
pub struct SharedPPOModels<'m, T, A, C> {
    pub(crate) shared: &'m mut T,
    pub(crate) actor: &'m mut A,
    pub(crate) critic: &'m mut C,
    pub(crate) optimizer: &'m mut ModuleOptimizer,
}

/// Borrowed separate actor, critic, and optimizers passed into PPO/A2C `learn` / `learn_from_timesteps`.
/// An optional `combined_optimizer` replaces both optimizers in `combined_loss` mode and uses the actor learning rate.
#[derive(bon::Builder)]
pub struct SeparatePPOModels<'m, A, C> {
    pub(crate) actor: &'m mut A,
    pub(crate) actor_optimizer: &'m mut ModuleOptimizer,
    pub(crate) critic: &'m mut C,
    pub(crate) critic_optimizer: &'m mut ModuleOptimizer,
    pub(crate) combined_optimizer: Option<&'m mut ModuleOptimizer>,
}

/// Configuration for a shared-backbone PPO/A2C network whose models and optimizer are borrowed per call.
/// One optimizer updates all three models using one learning rate and schedule.
/// Learning-rate schedules must implement `Send + Sync`.
pub struct SharedPPOConfig<T: Module, A: Module, C: Module> {
    learning_rate: f64,
    learning_rate_schedule: Arc<dyn ParameterSchedule + Send + Sync>,
    _models: PhantomData<(T, A, C)>,
}

impl<T: Module, A: Module, C: Module> Clone for SharedPPOConfig<T, A, C> {
    fn clone(&self) -> Self {
        Self {
            learning_rate: self.learning_rate,
            learning_rate_schedule: Arc::clone(&self.learning_rate_schedule),
            _models: PhantomData,
        }
    }
}

impl<T: Module, A: Module, C: Module> std::fmt::Debug for SharedPPOConfig<T, A, C> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SharedPPOConfig")
            .field("learning_rate", &self.learning_rate)
            .finish_non_exhaustive()
    }
}

#[bon]
impl<T: Module, A: Module, C: Module> SharedPPOConfig<T, A, C> {
    /// Creates a shared-backbone PPO/A2C configuration.
    /// `learning_rate` is a fixed `f64` or a schedule; rejects a nonpositive or non-finite initial rate.
    #[builder]
    pub fn new(
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
    ) -> Result<Self, PPOConfigurationError> {
        Ok(Self {
            learning_rate: initial_learning_rate(&*learning_rate)?,
            learning_rate_schedule: learning_rate,
            _models: PhantomData,
        })
    }
}

/// Configuration for separate actor and critic PPO/A2C models borrowed per call.
/// `combined_loss` selects a shared gradient-clipping norm instead of independent actor and critic norms.
/// Learning-rate schedules must implement `Send + Sync`.
pub struct SeparatePPOConfig<A: Module, C: Module> {
    actor_learning_rate: f64,
    critic_learning_rate: f64,
    actor_learning_rate_schedule: Arc<dyn ParameterSchedule + Send + Sync>,
    critic_learning_rate_schedule: Arc<dyn ParameterSchedule + Send + Sync>,
    combined_loss: bool,
    _models: PhantomData<(A, C)>,
}

impl<A: Module, C: Module> Clone for SeparatePPOConfig<A, C> {
    fn clone(&self) -> Self {
        Self {
            actor_learning_rate: self.actor_learning_rate,
            critic_learning_rate: self.critic_learning_rate,
            actor_learning_rate_schedule: Arc::clone(&self.actor_learning_rate_schedule),
            critic_learning_rate_schedule: Arc::clone(&self.critic_learning_rate_schedule),
            combined_loss: self.combined_loss,
            _models: PhantomData,
        }
    }
}

impl<A: Module, C: Module> std::fmt::Debug for SeparatePPOConfig<A, C> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SeparatePPOConfig")
            .field("actor_learning_rate", &self.actor_learning_rate)
            .field("critic_learning_rate", &self.critic_learning_rate)
            .field("combined_loss", &self.combined_loss)
            .finish_non_exhaustive()
    }
}

#[bon]
impl<A: Module, C: Module> SeparatePPOConfig<A, C> {
    /// Creates a separate actor/critic PPO/A2C configuration.
    /// Learning rates are fixed `f64`s or schedules; rejects nonpositive or non-finite initial rates.
    #[builder]
    pub fn new(
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        actor_learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        #[builder(with = |schedule: impl ParameterSchedule + Send + Sync + 'static| Arc::new(schedule))]
        critic_learning_rate: Arc<dyn ParameterSchedule + Send + Sync>,
        #[builder(default = false)] combined_loss: bool,
    ) -> Result<Self, PPOConfigurationError> {
        Ok(Self {
            actor_learning_rate: initial_learning_rate(&*actor_learning_rate)?,
            critic_learning_rate: initial_learning_rate(&*critic_learning_rate)?,
            actor_learning_rate_schedule: actor_learning_rate,
            critic_learning_rate_schedule: critic_learning_rate,
            combined_loss,
            _models: PhantomData,
        })
    }
}

fn initial_learning_rate(schedule: &dyn ParameterSchedule) -> Result<f64, PPOConfigurationError> {
    checked_learning_rate(schedule.value(0.0)).ok_or(PPOConfigurationError::InvalidLearningRate)
}

/// Executes a PPO/A2C network configuration with borrowed models, observation batch `O`, and policy action rank `L`.
/// Validation inputs must have autodiff removed explicitly.
pub trait PPONetwork<O: ObservationBatch, const L: usize> {
    type Latent: Clone;
    type Error: std::fmt::Debug;

    /// Borrowed models required for inference (`act`, `act_for_training`, `act_deterministic`).
    type ActModels<'m>
    where
        Self: 'm;

    /// Borrowed models and optimizers required for training (`learn`, `learn_from_timesteps`).
    type TrainModels<'m>
    where
        Self: 'm;

    /// Validation-mode snapshot of the borrowed models used during rollout collection and bootstrapping.
    type ValidModels: Module;

    /// Supplies the network configuration and native execution types used to construct an agent.
    type ModelGroup: PPOModelTypes<Network = Self, Observation = O, Error = Self::Error>;

    /// Creates a validation-mode snapshot of the borrowed training models.
    fn valid_models<'m>(&self, models: &Self::TrainModels<'m>) -> Self::ValidModels
    where
        Self: 'm;

    /// Returns devices owned by the borrowed training models.
    fn train_model_devices<'m>(&self, models: &Self::TrainModels<'m>) -> Vec<burn::tensor::Device>
    where
        Self: 'm;

    /// Ensures the borrowed training models are in training mode.
    fn ensure_train<'m>(&self, models: &mut Self::TrainModels<'m>)
    where
        Self: 'm;

    /// Maps batched observations `O` to head inputs `Self::Latent` in validation mode for inference.
    fn forward_observations_act<'m>(
        &self,
        models: &Self::ActModels<'m>,
        observations: O,
    ) -> Result<Self::Latent, Self::Error>
    where
        Self: 'm;

    /// Samples Float policy actions `[batch_size, ...action_shape]` in validation mode for inference.
    fn sample_act<'m>(
        &self,
        models: &Self::ActModels<'m>,
        observations: Self::Latent,
    ) -> Result<Tensor<L>, Self::Error>
    where
        Self: 'm;

    /// Returns modal Float policy actions `[batch_size, ...action_shape]` in validation mode for inference.
    fn mode_act<'m>(
        &self,
        models: &Self::ActModels<'m>,
        observations: Self::Latent,
    ) -> Result<Tensor<L>, Self::Error>
    where
        Self: 'm;

    /// Maps batched observations `O` to head inputs `Self::Latent` using a validation snapshot.
    fn forward_observations_valid(
        &self,
        valid: &Self::ValidModels,
        observations: O,
    ) -> Result<Self::Latent, Self::Error>;

    /// Returns Float values `[batch_size, 1]` using a validation snapshot.
    fn forward_values_valid(
        &self,
        valid: &Self::ValidModels,
        observations: Self::Latent,
    ) -> Result<Tensor<2>, Self::Error>;

    /// Samples Float policy actions `[batch_size, ...action_shape]` using a validation snapshot.
    fn sample_valid(
        &self,
        valid: &Self::ValidModels,
        observations: Self::Latent,
    ) -> Result<Tensor<L>, Self::Error>;

    /// Evaluates Float policy actions `[batch_size, ...action_shape]` using a validation snapshot.
    fn log_prob_and_entropy_valid(
        &self,
        valid: &Self::ValidModels,
        observations: Self::Latent,
        actions: Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), Self::Error>;

    /// Maps batched observations `O` to head inputs `Self::Latent` during optimization.
    fn forward_observations<'m>(
        &self,
        models: &Self::TrainModels<'m>,
        observations: O,
    ) -> Result<Self::Latent, Self::Error>
    where
        Self: 'm;

    /// Returns Float values `[batch_size, 1]` during optimization.
    fn forward_values<'m>(
        &self,
        models: &Self::TrainModels<'m>,
        observations: Self::Latent,
    ) -> Result<Tensor<2>, Self::Error>
    where
        Self: 'm;

    /// Evaluates Float policy actions `[batch_size, ...action_shape]` during optimization.
    fn log_prob_and_entropy<'m>(
        &self,
        models: &Self::TrainModels<'m>,
        observations: Self::Latent,
        actions: Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), Self::Error>
    where
        Self: 'm;

    /// Updates borrowed parameters from actor and critic losses `[1]`.
    fn backpropagate_loss<'m>(
        &mut self,
        models: &mut Self::TrainModels<'m>,
        actor_loss: Tensor<1>,
        critic_loss: Tensor<1>,
        gradient_clip: f64,
    ) -> Result<(), Self::Error>
    where
        Self: 'm;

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

impl<T, P, C, O, const L: usize> PPONetwork<O, L> for SharedPPOConfig<T, P, C>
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
    type ActModels<'m>
        = SharedPPOActModels<'m, T, P>
    where
        Self: 'm;
    type TrainModels<'m>
        = SharedPPOModels<'m, T, P, C>
    where
        Self: 'm;
    type ValidModels = (T, P, C);

    fn valid_models<'m>(&self, models: &Self::TrainModels<'m>) -> Self::ValidModels
    where
        Self: 'm,
    {
        (
            models.shared.valid(),
            models.actor.valid(),
            models.critic.valid(),
        )
    }

    fn train_model_devices<'m>(&self, models: &Self::TrainModels<'m>) -> Vec<burn::tensor::Device>
    where
        Self: 'm,
    {
        let devices = models.shared.collect_devices(Vec::new());
        let devices = models.actor.collect_devices(devices);
        models.critic.collect_devices(devices)
    }

    fn ensure_train<'m>(&self, models: &mut Self::TrainModels<'m>)
    where
        Self: 'm,
    {
        *models.shared = models.shared.clone().train();
        *models.actor = models.actor.clone().train();
        *models.critic = models.critic.clone().train();
    }

    fn forward_observations_act<'m>(
        &self,
        models: &Self::ActModels<'m>,
        observations: O,
    ) -> Result<Self::Latent, Self::Error>
    where
        Self: 'm,
    {
        models
            .shared
            .valid()
            .forward(observations)
            .map_err(PPONetworkError::Shared)
    }

    fn sample_act<'m>(
        &self,
        models: &Self::ActModels<'m>,
        observations: Self::Latent,
    ) -> Result<Tensor<L>, Self::Error>
    where
        Self: 'm,
    {
        models
            .actor
            .valid()
            .sample(observations)
            .map_err(PPONetworkError::Policy)
    }

    fn mode_act<'m>(
        &self,
        models: &Self::ActModels<'m>,
        observations: Self::Latent,
    ) -> Result<Tensor<L>, Self::Error>
    where
        Self: 'm,
    {
        models
            .actor
            .valid()
            .mode(observations)
            .map_err(PPONetworkError::Policy)
    }

    fn forward_observations_valid(
        &self,
        valid: &Self::ValidModels,
        observations: O,
    ) -> Result<Self::Latent, Self::Error> {
        valid
            .0
            .forward(observations)
            .map_err(PPONetworkError::Shared)
    }

    fn forward_values_valid(
        &self,
        valid: &Self::ValidModels,
        observations: Self::Latent,
    ) -> Result<Tensor<2>, Self::Error> {
        valid
            .2
            .forward(observations)
            .map_err(PPONetworkError::Critic)
    }

    fn sample_valid(
        &self,
        valid: &Self::ValidModels,
        observations: Self::Latent,
    ) -> Result<Tensor<L>, Self::Error> {
        valid
            .1
            .sample(observations)
            .map_err(PPONetworkError::Policy)
    }

    /// Evaluates log probabilities `[batch, 1]` and entropy `[batch, 1]` on validation models for rank-L actions.
    fn log_prob_and_entropy_valid(
        &self,
        valid: &Self::ValidModels,
        observations: Self::Latent,
        actions: Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), Self::Error> {
        valid
            .1
            .log_prob_and_entropy(observations, actions)
            .map_err(PPONetworkError::Policy)
    }

    fn forward_observations<'m>(
        &self,
        models: &Self::TrainModels<'m>,
        observations: O,
    ) -> Result<Self::Latent, Self::Error>
    where
        Self: 'm,
    {
        models
            .shared
            .forward(observations)
            .map_err(PPONetworkError::Shared)
    }

    fn forward_values<'m>(
        &self,
        models: &Self::TrainModels<'m>,
        observations: Self::Latent,
    ) -> Result<Tensor<2>, Self::Error>
    where
        Self: 'm,
    {
        models
            .critic
            .forward(observations)
            .map_err(PPONetworkError::Critic)
    }

    /// Evaluates log probabilities `[batch, 1]` and entropy `[batch, 1]` on training models for rank-L actions.
    fn log_prob_and_entropy<'m>(
        &self,
        models: &Self::TrainModels<'m>,
        observations: Self::Latent,
        actions: Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), Self::Error>
    where
        Self: 'm,
    {
        models
            .actor
            .log_prob_and_entropy(observations, actions)
            .map_err(PPONetworkError::Policy)
    }

    /// Updates the shared model and both heads from losses `[1]`, clipping one global norm before a single optimizer step.
    fn backpropagate_loss<'m>(
        &mut self,
        models: &mut Self::TrainModels<'m>,
        actor_loss: Tensor<1>,
        critic_loss: Tensor<1>,
        gradient_clip: f64,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        let total_loss = actor_loss + critic_loss;
        let tuple_model = (
            models.shared.clone(),
            models.actor.clone(),
            models.critic.clone(),
        );
        let mut total_grad = GradientsParams::from_grads(total_loss.backward(), &tuple_model);
        clip_gradients(&tuple_model, &mut total_grad, gradient_clip)?;
        let (shared, actor, critic) =
            models
                .optimizer
                .step(self.learning_rate, tuple_model, total_grad);
        *models.shared = shared;
        *models.actor = actor;
        *models.critic = critic;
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

impl<P, C, const L: usize> PPONetwork<P::Observation, L> for SeparatePPOConfig<P, C>
where
    P: Module + ProbabilisticPolicy<L, Error: std::fmt::Debug>,
    Tensor<L>: NextRank,
    C: Module + Forward<P::Observation, Output = Tensor<2>, Error: std::fmt::Debug>,
{
    type ModelGroup = PPOModelGroup<Self, P::Observation, P::Observation, Tensor<L>>;
    type Latent = P::Observation;
    type Error = PPONetworkError<P::Error, C::Error>;
    type ActModels<'m>
        = &'m P
    where
        Self: 'm;
    type TrainModels<'m>
        = SeparatePPOModels<'m, P, C>
    where
        Self: 'm;
    type ValidModels = (P, C);

    fn valid_models<'m>(&self, models: &Self::TrainModels<'m>) -> Self::ValidModels
    where
        Self: 'm,
    {
        (models.actor.valid(), models.critic.valid())
    }

    fn train_model_devices<'m>(&self, models: &Self::TrainModels<'m>) -> Vec<burn::tensor::Device>
    where
        Self: 'm,
    {
        let devices = models.actor.collect_devices(Vec::new());
        models.critic.collect_devices(devices)
    }

    fn ensure_train<'m>(&self, models: &mut Self::TrainModels<'m>)
    where
        Self: 'm,
    {
        *models.actor = models.actor.clone().train();
        *models.critic = models.critic.clone().train();
    }

    fn forward_observations_act<'m>(
        &self,
        _models: &Self::ActModels<'m>,
        observations: P::Observation,
    ) -> Result<Self::Latent, Self::Error>
    where
        Self: 'm,
    {
        Ok(observations)
    }

    fn sample_act<'m>(
        &self,
        models: &Self::ActModels<'m>,
        observations: Self::Latent,
    ) -> Result<Tensor<L>, Self::Error>
    where
        Self: 'm,
    {
        models
            .valid()
            .sample(observations)
            .map_err(PPONetworkError::Policy)
    }

    fn mode_act<'m>(
        &self,
        models: &Self::ActModels<'m>,
        observations: Self::Latent,
    ) -> Result<Tensor<L>, Self::Error>
    where
        Self: 'm,
    {
        models
            .valid()
            .mode(observations)
            .map_err(PPONetworkError::Policy)
    }

    fn forward_observations_valid(
        &self,
        _valid: &Self::ValidModels,
        observations: P::Observation,
    ) -> Result<Self::Latent, Self::Error> {
        Ok(observations)
    }

    fn forward_values_valid(
        &self,
        valid: &Self::ValidModels,
        observations: Self::Latent,
    ) -> Result<Tensor<2>, Self::Error> {
        valid
            .1
            .forward(observations)
            .map_err(PPONetworkError::Critic)
    }

    fn sample_valid(
        &self,
        valid: &Self::ValidModels,
        observations: Self::Latent,
    ) -> Result<Tensor<L>, Self::Error> {
        valid
            .0
            .sample(observations)
            .map_err(PPONetworkError::Policy)
    }

    /// Evaluates log probabilities `[batch, 1]` and entropy `[batch, 1]` on validation models for rank-L actions.
    fn log_prob_and_entropy_valid(
        &self,
        valid: &Self::ValidModels,
        observations: Self::Latent,
        actions: Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), Self::Error> {
        valid
            .0
            .log_prob_and_entropy(observations, actions)
            .map_err(PPONetworkError::Policy)
    }

    fn forward_observations<'m>(
        &self,
        _models: &Self::TrainModels<'m>,
        observations: P::Observation,
    ) -> Result<Self::Latent, Self::Error>
    where
        Self: 'm,
    {
        Ok(observations)
    }

    fn forward_values<'m>(
        &self,
        models: &Self::TrainModels<'m>,
        observations: Self::Latent,
    ) -> Result<Tensor<2>, Self::Error>
    where
        Self: 'm,
    {
        models
            .critic
            .forward(observations)
            .map_err(PPONetworkError::Critic)
    }

    /// Evaluates log probabilities `[batch, 1]` and entropy `[batch, 1]` on training models for rank-L actions.
    fn log_prob_and_entropy<'m>(
        &self,
        models: &Self::TrainModels<'m>,
        observations: Self::Latent,
        actions: Tensor<L>,
    ) -> Result<(Tensor<2>, Tensor<2>), Self::Error>
    where
        Self: 'm,
    {
        models
            .actor
            .log_prob_and_entropy(observations, actions)
            .map_err(PPONetworkError::Policy)
    }

    /// Updates separate models from losses `[1]`, using the configured combined or independent clipping norms.
    fn backpropagate_loss<'m>(
        &mut self,
        models: &mut Self::TrainModels<'m>,
        actor_loss: Tensor<1>,
        critic_loss: Tensor<1>,
        gradient_clip: f64,
    ) -> Result<(), Self::Error>
    where
        Self: 'm,
    {
        match self.combined_loss {
            true => {
                let total_loss = actor_loss + critic_loss;
                let tuple_model = (models.actor.clone(), models.critic.clone());
                let mut total_grad =
                    GradientsParams::from_grads(total_loss.backward(), &tuple_model);
                clip_gradients(&tuple_model, &mut total_grad, gradient_clip)?;
                if let Some(optimizer) = models.combined_optimizer.as_deref_mut() {
                    let (actor, critic) =
                        optimizer.step(self.actor_learning_rate, tuple_model, total_grad);
                    *models.actor = actor;
                    *models.critic = critic;
                    return Ok(());
                }
                let mut actor_gradients = PPOGradientSelection {
                    gradients: &total_grad,
                    selected: GradientsParams::new(),
                };
                models.actor.visit(&mut actor_gradients);
                *models.actor = models.actor_optimizer.step(
                    self.actor_learning_rate,
                    models.actor.clone(),
                    actor_gradients.selected,
                );
                *models.critic = models.critic_optimizer.step(
                    self.critic_learning_rate,
                    models.critic.clone(),
                    total_grad,
                );
            }
            false => {
                let mut actor_grad =
                    GradientsParams::from_grads(actor_loss.backward(), models.actor);
                clip_gradients(models.actor, &mut actor_grad, gradient_clip)?;
                *models.actor = models.actor_optimizer.step(
                    self.actor_learning_rate,
                    models.actor.clone(),
                    actor_grad,
                );

                let mut critic_grad =
                    GradientsParams::from_grads(critic_loss.backward(), models.critic);
                clip_gradients(models.critic, &mut critic_grad, gradient_clip)?;
                *models.critic = models.critic_optimizer.step(
                    self.critic_learning_rate,
                    models.critic.clone(),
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

/// Groups the network configuration and native execution tensor types without adding execution methods.
pub trait PPOModelTypes {
    type Network;
    type Observation: ObservationBatch;
    type Action: NextRank;
    type Error: std::fmt::Debug;
}

/// A type-only group for the network configuration and native observation, latent, and policy-action tensors.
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
        module::{Module, ModuleVisitor, Param},
        nn::{Initializer, Linear, LinearConfig, Relu},
        optim::{ModuleOptimizer, SgdConfig},
        tensor::{DType, Device, Tensor},
    };

    use super::super::{
        PPOAgent,
        tests::{NoopLogger, TwoStepTestGym, assert_close, mlp},
    };
    use super::{
        PPOConfigurationError, PPONetwork, PPONetworkError, SeparatePPOConfig, SeparatePPOModels,
        SharedPPOActModels, SharedPPOConfig, SharedPPOModels,
    };
    use crate::{
        ClipGradientsError,
        agents::Agent,
        distributions::{CategoricalDistribution, GaussianDistribution},
        gym::{MultiGym, VectorizedGymWrapper},
        models::probabilistic_model::ProbabilisticPolicyModel,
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

    fn sgd() -> ModuleOptimizer {
        SgdConfig::new().init()
    }

    #[test]
    fn backpropagate_loss_rejects_invalid_gradient_clipping() {
        let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
        let device = Device::flex().autodiff();
        for combined_loss in [false, true] {
            let mut actor =
                ProbabilisticPolicyModel::new(layer(&device), CategoricalDistribution).train();
            let mut critic = LinearConfig::new(2, 1).init(&device).train();
            let mut actor_opt = sgd();
            let mut critic_opt = sgd();
            let mut config = SeparatePPOConfig::builder()
                .actor_learning_rate(0.01)
                .critic_learning_rate(0.01)
                .combined_loss(combined_loss)
                .build()
                .unwrap();
            let mut models = SeparatePPOModels::builder()
                .actor(&mut actor)
                .actor_optimizer(&mut actor_opt)
                .critic(&mut critic)
                .critic_optimizer(&mut critic_opt)
                .build();
            let observations = Tensor::from_data([[1.0f32, 2.0]], &device);
            let values =
                PPONetwork::<Tensor<2>, 2>::forward_values(&config, &models, observations.clone())
                    .unwrap();
            let valid = PPONetwork::<Tensor<2>, 2>::valid_models(&config, &models);
            let actions =
                PPONetwork::<Tensor<2>, 2>::sample_valid(&config, &valid, observations.clone())
                    .unwrap();
            let (log_probs, _) = PPONetwork::<Tensor<2>, 2>::log_prob_and_entropy(
                &config,
                &models,
                observations,
                actions,
            )
            .unwrap();
            assert!(matches!(
                PPONetwork::<Tensor<2>, 2>::backpropagate_loss(
                    &mut config,
                    &mut models,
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
        let mut actor =
            ProbabilisticPolicyModel::new(layer(&device), CategoricalDistribution).train();
        let mut critic = LinearConfig::new(2, 1).init(&device).train();
        let mut actor_opt = sgd();
        let mut critic_opt = sgd();
        let mut config = SeparatePPOConfig::builder()
            .actor_learning_rate(0.01)
            .critic_learning_rate(0.01)
            .build()
            .unwrap();
        let observations = Tensor::from_data([[1.0f32, 2.0], [3.0, 4.0]], &device);

        {
            let models = SeparatePPOModels::builder()
                .actor(&mut actor)
                .actor_optimizer(&mut actor_opt)
                .critic(&mut critic)
                .critic_optimizer(&mut critic_opt)
                .build();
            let valid = PPONetwork::<Tensor<2>, 2>::valid_models(&config, &models);
            let values = PPONetwork::<Tensor<2>, 2>::forward_values_valid(
                &config,
                &valid,
                observations.clone().without_autodiff(),
            )
            .unwrap();
            let actions = PPONetwork::<Tensor<2>, 2>::sample_valid(
                &config,
                &valid,
                observations.clone().without_autodiff(),
            )
            .unwrap();
            let (log_probs, entropy) = PPONetwork::<Tensor<2>, 2>::log_prob_and_entropy_valid(
                &config,
                &valid,
                observations.clone().without_autodiff(),
                actions,
            )
            .unwrap();
            assert!(!values.device().is_autodiff());
            assert!(!log_probs.is_require_grad());
            assert!(!entropy.is_require_grad());
        }
        assert!(critic.weight.is_require_grad());

        let before = critic.weight.val().to_data().try_to_vec::<f32>().unwrap();
        let mut models = SeparatePPOModels::builder()
            .actor(&mut actor)
            .actor_optimizer(&mut actor_opt)
            .critic(&mut critic)
            .critic_optimizer(&mut critic_opt)
            .build();
        let values =
            PPONetwork::<Tensor<2>, 2>::forward_values(&config, &models, observations.clone())
                .unwrap();
        let valid = PPONetwork::<Tensor<2>, 2>::valid_models(&config, &models);
        let actions =
            PPONetwork::<Tensor<2>, 2>::sample_valid(&config, &valid, observations.clone())
                .unwrap();
        let (log_probs, _) = PPONetwork::<Tensor<2>, 2>::log_prob_and_entropy(
            &config,
            &models,
            observations,
            actions,
        )
        .unwrap();
        assert!(values.device().is_autodiff());
        assert!(log_probs.device().is_autodiff());
        PPONetwork::<Tensor<2>, 2>::backpropagate_loss(
            &mut config,
            &mut models,
            -log_probs.mean(),
            values.square().mean(),
            1.0,
        )
        .unwrap();
        let after = critic.weight.val().to_data().try_to_vec::<f32>().unwrap();
        assert!(
            before
                .iter()
                .zip(after)
                .any(|(before, after)| (before - after).abs() > 1e-6)
        );
    }

    #[test]
    fn config_builders_reject_invalid_learning_rates() {
        for rate in [0.0, -0.001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let shared = SharedPPOConfig::<Relu, Relu, Relu>::builder()
                .learning_rate(rate)
                .build();
            assert!(matches!(
                shared,
                Err(PPOConfigurationError::InvalidLearningRate)
            ));

            for (actor_rate, critic_rate) in [(rate, 0.001), (0.001, rate)] {
                let separate = SeparatePPOConfig::<Relu, Relu>::builder()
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
        let mut actor = ProbabilisticPolicyModel::new(linear(2), CategoricalDistribution);
        let mut critic = linear(1);
        let mut actor_optimizer = SgdConfig::new().init();
        let mut critic_optimizer = SgdConfig::new().init();
        let mut combined_optimizer = SgdConfig::new().init();
        let mut network = SeparatePPOConfig::builder()
            .actor_learning_rate(0.1)
            .critic_learning_rate(0.01)
            .combined_loss(true)
            .build()
            .unwrap();
        let observation = Tensor::<2>::zeros([1, 4], &device);
        let actor_prediction = actor.module().forward(observation.clone());
        let critic_prediction = critic.forward(observation.clone());
        let mut models = SeparatePPOModels::builder()
            .actor(&mut actor)
            .actor_optimizer(&mut actor_optimizer)
            .critic(&mut critic)
            .critic_optimizer(&mut critic_optimizer)
            .combined_optimizer(&mut combined_optimizer)
            .build();
        network
            .backpropagate_loss(
                &mut models,
                actor_prediction.sum(),
                critic_prediction.sum(),
                100.0,
            )
            .unwrap();
        let actor_values = actor
            .module()
            .forward(observation.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let critic_values = critic
            .forward(observation)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(actor_values, [-0.1; 2]);
        assert_eq!(critic_values, [-0.1]);
    }

    #[test]
    fn separate_updates_both_models_with_combined_or_independent_losses() {
        struct Parameters(Vec<f32>);

        impl ModuleVisitor for Parameters {
            /// Visits rank-D Float parameter values while preserving their tensor shape.
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                self.0
                    .extend(param.val().into_data().try_to_vec::<f32>().unwrap());
            }
        }
        let device = Device::flex().autodiff();
        let mut updates = Vec::new();
        for combined in [false, true] {
            let mut actor =
                ProbabilisticPolicyModel::new(mlp(4, 6, &device), GaussianDistribution::default());
            let mut critic = mlp(4, 1, &device);
            let mut actor_opt = sgd();
            let mut critic_opt = sgd();
            let mut before_actor = Parameters(Vec::new());
            let mut before_critic = Parameters(Vec::new());
            actor.visit(&mut before_actor);
            critic.visit(&mut before_critic);
            let config = SeparatePPOConfig::builder()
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
                .network_config(config)
                .normalize_advantage(false)
                .gradient_clip(100.0)
                .training_horizon(1)
                .build()
                .unwrap();
            let mut models = SeparatePPOModels::builder()
                .actor(&mut actor)
                .actor_optimizer(&mut actor_opt)
                .critic(&mut critic)
                .critic_optimizer(&mut critic_opt)
                .build();
            let losses = agent
                .compute_loss(
                    &models,
                    Tensor::ones([2, 4], (&device, DType::F32)),
                    Tensor::full([2, 3], 0.1, (&device, DType::F32)),
                    Tensor::zeros([2, 1], (&device, DType::F32)),
                    Tensor::ones([2, 1], (&device, DType::F32)),
                    Tensor::ones([2, 1], (&device, DType::F32)),
                    Tensor::ones([2, 1], (&device, DType::F32)),
                    None,
                    Tensor::zeros([1], (&device, DType::F32)),
                    0.2,
                )
                .unwrap();
            agent.backpropagate_loss(&mut models, losses).unwrap();
            let mut after_actor = Parameters(Vec::new());
            let mut after_critic = Parameters(Vec::new());
            actor.visit(&mut after_actor);
            critic.visit(&mut after_critic);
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
        let mut shared = mlp(4, 4, &device);
        let mut actor = ProbabilisticPolicyModel::new(mlp(4, 2, &device), CategoricalDistribution);
        let mut critic = mlp(4, 1, &device);
        let mut optimizer = sgd();
        let config = SharedPPOConfig::builder()
            .learning_rate(LinearSchedule::new(1e-3, 1e-4))
            .build()
            .unwrap();
        let mut logger = NoopLogger::default();
        let mut agent = PPOAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .network_config(config)
            .batch_size(2)
            .mini_batch_size(2)
            .num_epochs(1)
            .training_horizon(10)
            .logger(&mut logger)
            .build()
            .unwrap();
        agent
            .learn(
                SharedPPOModels::builder()
                    .shared(&mut shared)
                    .actor(&mut actor)
                    .critic(&mut critic)
                    .optimizer(&mut optimizer)
                    .build(),
                &mut env,
                2,
            )
            .unwrap();
        let observations = agent.current_observations.as_ref().unwrap().clone();
        assert_eq!(
            agent
                .act(
                    SharedPPOActModels::builder()
                        .shared(&shared)
                        .actor(&actor)
                        .build(),
                    &observations,
                    &mut (),
                )
                .unwrap()
                .dims(),
            [2, 1]
        );
        assert_eq!(
            agent
                .act_deterministic(
                    SharedPPOActModels::builder()
                        .shared(&shared)
                        .actor(&actor)
                        .build(),
                    &observations,
                )
                .unwrap()
                .dims(),
            [2, 1]
        );
        assert_eq!(agent.episode_tracker.environment_count(), 2);
        assert_close(agent.network_config.learning_rate, 0.00082);
        agent
            .set_learning_rate(LinearSchedule::new(0.5, 0.0))
            .unwrap();
        assert_close(agent.network_config.learning_rate, 0.4);
        assert!(matches!(
            agent.set_learning_rate(-1.0),
            Err(PPOConfigurationError::InvalidLearningRate)
        ));
        assert_close(agent.network_config.learning_rate, 0.4);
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
        let mut actor = ProbabilisticPolicyModel::new(mlp(4, 2, &device), CategoricalDistribution);
        let mut critic = mlp(4, 1, &device);
        let mut actor_opt = sgd();
        let mut critic_opt = sgd();
        let config = SeparatePPOConfig::builder()
            .actor_learning_rate(LinearSchedule::new(1e-3, 1e-4))
            .critic_learning_rate(LinearSchedule::new(1e-3, 1e-4))
            .build()
            .unwrap();
        let mut logger = NoopLogger::default();
        let mut agent = PPOAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .network_config(config)
            .batch_size(2)
            .mini_batch_size(2)
            .num_epochs(1)
            .clip_range(LinearSchedule::new(0.2, 0.1))
            .training_horizon(10)
            .logger(&mut logger)
            .build()
            .unwrap();
        for (steps, rate, clip) in [(2, 0.00082, 0.18), (4, 0.00064, 0.16)] {
            agent
                .learn(
                    SeparatePPOModels::builder()
                        .actor(&mut actor)
                        .actor_optimizer(&mut actor_opt)
                        .critic(&mut critic)
                        .critic_optimizer(&mut critic_opt)
                        .build(),
                    &mut env,
                    2,
                )
                .unwrap();
            assert_eq!(agent.schedule_progress.elapsed_steps(), steps);
            assert_close(agent.schedule_progress.parameter(&*agent.clip_range), clip);
            assert_close(agent.network_config.actor_learning_rate, rate);
            assert_close(agent.network_config.critic_learning_rate, rate);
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
        assert_eq!(
            agent.act(&actor, &observations, &mut ()).unwrap().dims(),
            [2, 1]
        );
        assert_eq!(
            agent
                .act_deterministic(&actor, &observations)
                .unwrap()
                .dims(),
            [2, 1]
        );
        agent
            .set_learning_rate(LinearSchedule::new(0.5, 0.0))
            .unwrap();
        assert_close(agent.network_config.actor_learning_rate, 0.3);
        assert_close(agent.network_config.critic_learning_rate, 0.3);
        agent
            .learn(
                SeparatePPOModels::builder()
                    .actor(&mut actor)
                    .actor_optimizer(&mut actor_opt)
                    .critic(&mut critic)
                    .critic_optimizer(&mut critic_opt)
                    .build(),
                &mut env,
                2,
            )
            .unwrap();
        assert_close(agent.network_config.actor_learning_rate, 0.2);
        assert_close(agent.network_config.critic_learning_rate, 0.2);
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
        let mut shared = mlp(4, 4, &device);
        let mut actor = ProbabilisticPolicyModel::new(mlp(4, 2, &device), CategoricalDistribution);
        let mut critic = mlp(4, 1, &device);
        let mut optimizer = sgd();
        let config = SharedPPOConfig::builder()
            .learning_rate(1e-3)
            .build()
            .unwrap();
        let mut agent = PPOAgent::builder()
            .action_space(valid_env.action_space())
            .observation_space(valid_env.observation_space())
            .network_config(config)
            .batch_size(2)
            .mini_batch_size(2)
            .num_epochs(1)
            .clip_range(LinearSchedule::new(0.2, 0.1))
            .build()
            .unwrap();
        assert!(matches!(
            agent.learn(
                SharedPPOModels::builder()
                    .shared(&mut shared)
                    .actor(&mut actor)
                    .critic(&mut critic)
                    .optimizer(&mut optimizer)
                    .build(),
                &mut invalid_env,
                100,
            ),
            Err(super::super::PPOError::ConfigurationError(
                PPOConfigurationError::BatchNotDivisibleByEnvironmentCount
            ))
        ));
        agent
            .learn(
                SharedPPOModels::builder()
                    .shared(&mut shared)
                    .actor(&mut actor)
                    .critic(&mut critic)
                    .optimizer(&mut optimizer)
                    .build(),
                &mut valid_env,
                4,
            )
            .unwrap();
        assert_close(agent.schedule_progress.parameter(&*agent.clip_range), 0.1);
    }

    #[test]
    fn shared_ppo_act_models_is_copy_without_copy_model_bounds() {
        struct NonCopy;
        let shared = NonCopy;
        let actor = NonCopy;
        let act_models = SharedPPOActModels::builder()
            .shared(&shared)
            .actor(&actor)
            .build();
        let first = act_models;
        let second = act_models;
        assert!(std::ptr::eq(first.shared, second.shared));
        assert!(std::ptr::eq(first.actor, second.actor));
    }
}
