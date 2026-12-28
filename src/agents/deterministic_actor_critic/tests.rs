use super::*;
use crate::{
    agents::action_value_critic::{
        ActionValueCriticAggregationMode, ScalarStateActionCritic, aggregate_critic_values,
    },
    buffers::experience_replay::ReplayStorage,
    gym::{Gym, ResetInfo, StepInfo, VectorizedGymWrapper},
    spaces::{BoxSpace, Shape},
    wrappers::{OutputMapMultiGymWrapper, TensorMapMultiGymError},
};
use burn::{
    module::Param,
    optim::SgdConfig,
    tensor::{Bool, Device, Float},
};
use std::convert::Infallible;

#[test]
fn validates_shared_and_strategy_configuration() {
    assert_eq!(
        DeterministicActorCriticConfigurationValidator::validate_configuration()
            .actor_learning_rate(0.01)
            .dtype(DType::F32)
            .critic_count_requirement(CriticCountRequirement::Exact(2))
            .actual_critic_count(1)
            .replay_capacity(10)
            .batch_size(2)
            .gamma(0.99)
            .tau(0.005)
            .exploration_noise(0.1)
            .target_policy_noise(0.2)
            .target_noise_clip(0.5)
            .actor_update_interval(2)
            .update_frequency(1)
            .training_horizon(10)
            .call(),
        Err(
            DeterministicActorCriticConfigurationError::IncorrectCriticCount {
                expected: 2,
                actual: 1,
            }
        )
    );
    assert_eq!(
        DeterministicActorCriticConfigurationValidator::validate_configuration()
            .actor_learning_rate(0.01)
            .dtype(DType::F32)
            .critic_count_requirement(CriticCountRequirement::NonEmpty)
            .actual_critic_count(0)
            .replay_capacity(10)
            .batch_size(2)
            .gamma(0.99)
            .tau(0.005)
            .exploration_noise(0.1)
            .target_policy_noise(0.0)
            .target_noise_clip(0.0)
            .actor_update_interval(1)
            .update_frequency(1)
            .training_horizon(10)
            .call(),
        Err(DeterministicActorCriticConfigurationError::NoCritics)
    );
    assert_eq!(
        DeterministicActorCriticConfigurationValidator::validate_configuration()
            .actor_learning_rate(0.01)
            .dtype(DType::F32)
            .critic_count_requirement(CriticCountRequirement::Exact(1))
            .actual_critic_count(1)
            .replay_capacity(10)
            .batch_size(2)
            .gamma(0.99)
            .tau(0.005)
            .exploration_noise(-0.1)
            .target_policy_noise(0.0)
            .target_noise_clip(0.0)
            .actor_update_interval(1)
            .update_frequency(1)
            .training_horizon(10)
            .call(),
        Err(DeterministicActorCriticConfigurationError::InvalidExplorationNoise)
    );
    assert_eq!(
        DeterministicActorCriticConfigurationValidator::validate_configuration()
            .actor_learning_rate(0.01)
            .dtype(DType::F32)
            .critic_count_requirement(CriticCountRequirement::NonEmpty)
            .actual_critic_count(3)
            .replay_capacity(10)
            .batch_size(2)
            .gamma(0.99)
            .tau(0.005)
            .exploration_noise(0.1)
            .target_policy_noise(0.0)
            .target_noise_clip(0.0)
            .actor_update_interval(1)
            .update_frequency(1)
            .training_horizon(10)
            .call(),
        Ok(())
    );
}

#[test]
fn zero_noise_preserves_values() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let values = Tensor::<2>::from_data([[1.0f32, 2.0]], &Device::flex());
    assert_eq!(
        add_gaussian_noise(&values, 0.0, Some(0.0))
            .into_data()
            .try_to_vec::<f32>()
            .unwrap(),
        [1.0, 2.0]
    );
}

#[derive(Module, Debug)]
struct LinearModel {
    weight: Param<Tensor<2>>,
}

impl Forward<Tensor<2>> for LinearModel {
    type Output = Tensor<2>;
    type Error = Infallible;

    /// Maps Float observations [batch_size, features] through weights [features, outputs] to Float [batch_size, outputs].
    fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>, Self::Error> {
        Ok(input.matmul(self.weight.val()))
    }
}

struct TestStrategy {
    interval: usize,
    noise: f64,
    clip: f64,
}

impl DeterministicActorCriticStrategy for TestStrategy {
    fn critic_count_requirement(&self) -> CriticCountRequirement {
        CriticCountRequirement::NonEmpty
    }

    fn actor_update_interval(&self) -> usize {
        self.interval
    }

    fn target_policy_noise(&self) -> f64 {
        self.noise
    }

    fn target_noise_clip(&self) -> f64 {
        self.clip
    }

    /// Combines target Q values [batch_size, 1] by minimum, preserving the scalar axis and dtype.
    fn aggregate_target_values(
        &self,
        values: Vec<Tensor<2>>,
    ) -> Result<Tensor<2>, ActionValueCriticError> {
        aggregate_critic_values::<2, 3>(&values, ActionValueCriticAggregationMode::Min)
    }

    /// Uses the first critic's Q values [batch_size, 1] for the actor loss, preserving gradients.
    fn aggregate_actor_values(
        &self,
        values: Vec<Tensor<2>>,
    ) -> Result<Tensor<2>, ActionValueCriticError> {
        values
            .into_iter()
            .next()
            .ok_or(ActionValueCriticError::NoCriticValues)
    }
}

fn linear_model(weights: &[f64], device: &Device, dtype: DType) -> LinearModel {
    LinearModel {
        weight: Param::from_tensor(Tensor::from_data(
            TensorData::new(weights.to_vec(), [weights.len(), 1]),
            (device, dtype),
        )),
    }
}

fn critic(device: &Device, dtype: DType) -> OnlineTarget<ScalarStateActionCritic<LinearModel>> {
    OnlineTarget::new(ScalarStateActionCritic::new(linear_model(
        &[0.5, 1.0],
        device,
        dtype,
    )))
}

struct TestModels {
    actor: OnlineTarget<LinearModel>,
    actor_optimizer: ModuleOptimizer,
    critics: Vec<OnlineTarget<ScalarStateActionCritic<LinearModel>>>,
    critic_optimizers: Vec<ModuleOptimizer>,
}

impl TestModels {
    fn new(device: &Device, dtype: DType) -> Self {
        Self {
            actor: OnlineTarget::new(linear_model(&[0.25], device, dtype)),
            actor_optimizer: SgdConfig::new().init(),
            critics: vec![critic(device, dtype), critic(device, dtype)],
            critic_optimizers: vec![SgdConfig::new().init(), SgdConfig::new().init()],
        }
    }

    fn as_models(
        &mut self,
    ) -> DeterministicActorCriticModels<'_, LinearModel, ScalarStateActionCritic<LinearModel>> {
        DeterministicActorCriticModels {
            actor: &mut self.actor,
            actor_optimizer: &mut self.actor_optimizer,
            critics: &mut self.critics,
            critic_optimizers: &mut self.critic_optimizers,
        }
    }
}

type TestAgent = DeterministicActorCriticAgent<
    DeterministicActorCriticModelGroup<LinearModel, ScalarStateActionCritic<LinearModel>>,
    BoxSpace<2>,
    BoxSpace<2>,
    TestStrategy,
    TensorMapMultiGymError<crate::gym::VectorizedGymError<Infallible>, Infallible>,
>;

fn agent(device: &Device, dtype: DType, interval: usize) -> TestAgent {
    DeterministicActorCriticAgent::builder()
        .actor_learning_rate(Arc::new(0.01))
        .critic_learning_rates(vec![Arc::new(0.01), Arc::new(0.01)])
        .strategy(TestStrategy {
            interval,
            noise: 0.0,
            clip: 0.0,
        })
        .action_space(BoxSpace::new_with_universal_bounds(
            [1, 1],
            -1.0,
            1.0,
            device,
        ))
        .observation_space(BoxSpace::new_unbounded([1, 1], device))
        .gamma(0.9)
        .tau(0.25)
        .exploration_noise(0.0)
        .training_start(0)
        .replay_capacity(8)
        .batch_size(2)
        .update_frequency(2)
        .training_horizon(20)
        .dtype(dtype)
        .build()
        .unwrap()
}

/// Reads rank-D Float tensor values with any shape into flattened F64 host values.
fn numbers<const D: usize>(values: Tensor<D>) -> Vec<f64> {
    values
        .into_data()
        .convert::<f64>()
        .try_to_vec::<f64>()
        .unwrap()
}

#[derive(Default)]
struct Logger {
    updates: Vec<usize>,
    actor_updated: Vec<bool>,
    actor_learning_rates: Vec<Option<f64>>,
    rewards: Vec<Vec<f64>>,
    episodes: Vec<(f32, usize, bool, bool, usize)>,
    replay_lengths: Vec<usize>,
}

impl DeterministicActorCriticLogger for Logger {
    fn log_update(&mut self, entry: &DeterministicActorCriticLogEntry) {
        self.updates.push(entry.collection_timestep);
        self.actor_updated.push(entry.actor_updated);
        assert!(
            entry
                .critic_losses
                .iter()
                .all(|loss| loss.dims() == [1] && !loss.is_require_grad())
        );
        assert!(
            entry
                .critic_q_values
                .iter()
                .all(|values| values.dims()[1] == 1 && !values.is_require_grad())
        );
        assert_eq!(entry.actor_loss.is_some(), entry.actor_updated);
        assert_eq!(entry.policy_q_values.is_some(), entry.actor_updated);
        assert_eq!(entry.policy_actions.is_some(), entry.actor_updated);
        self.actor_learning_rates.push(entry.actor_learning_rate);
        assert_eq!(entry.critic_learning_rates, [0.01, 0.01]);
        assert_eq!(entry.exploration_noise_standard_deviation, 0.0);
        assert_eq!(entry.update_index + 1, self.updates.len());
        assert_eq!(entry.replay_actions.dims(), [2, 1]);
        assert_eq!(entry.replay_rewards.dims(), [2, 1]);
        assert_eq!(entry.bellman_targets.dims(), [2, 1]);
        assert!(!entry.bellman_targets.is_require_grad());
    }

    fn log_collection(&mut self, entry: &DeterministicActorCriticCollectionLogEntry) {
        self.rewards.push(numbers(entry.collection_rewards.clone()));
        self.replay_lengths.push(entry.replay_len);
        assert_eq!(entry.infos.len(), 2);
        for episode in &entry.completed_episodes {
            self.episodes.push((
                episode.episode_return,
                episode.episode_length,
                episode.terminated,
                episode.truncated,
                episode.collection_timestep,
            ));
            assert!(episode.environment_index < 2);
        }
    }
}

pub(super) struct EpisodeEnv {
    pub(super) device: Device,
    pub(super) truncate: bool,
    pub(super) steps: usize,
}

impl Gym for EpisodeEnv {
    type Error = Infallible;
    type ActionSpace = BoxSpace<2>;
    type ObservationSpace = BoxSpace<2>;

    /// Accepts Float action [1] and returns Float terminal-capable observation [1] on the CPU device.
    fn step(&mut self, action: Tensor<1>) -> Result<StepInfo, Self::Error> {
        assert_eq!(action.dims(), [1]);
        assert!(!action.is_autodiff());
        self.steps += 1;
        Ok(StepInfo {
            observation: Tensor::from_data([self.steps as f64], (&self.device, DType::F64)),
            reward: 2.0,
            terminated: self.steps == 2 && !self.truncate,
            truncated: self.steps == 2 && self.truncate,
            info: (),
        })
    }

    /// Returns Float observation [1] after resetting the episode counter on the CPU device.
    /// Uses nonzero observations so every replay sample can update the linear actor.
    fn reset(&mut self) -> Result<ResetInfo, Self::Error> {
        self.steps = 0;
        Ok(ResetInfo {
            observation: Tensor::ones([1], (&self.device, DType::F64)),
            info: (),
        })
    }

    fn action_space(&self) -> BoxSpace<2> {
        BoxSpace::new_with_universal_bounds([1, 1], -1.0, 1.0, &self.device)
    }

    fn observation_space(&self) -> BoxSpace<2> {
        BoxSpace::new_unbounded([1, 1], &self.device)
    }
}

#[test]
fn full_mse_targets_and_actor_gradient_boundaries_are_preserved() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    for dtype in [DType::F32, DType::F64] {
        let device = Device::flex().autodiff();
        let mut agent = agent(&device, dtype, 1);
        let mut test_models = TestModels::new(&device, dtype);
        let batch = DeterministicBatch {
            observations: Tensor::from_data([[1.0f64], [2.0]], (&device, dtype)),
            next_observations: Tensor::from_data([[2.0f64], [3.0]], (&device, dtype)),
            actions: Tensor::from_data([[0.1f64], [0.2]], (&device, dtype)),
            rewards: Tensor::from_data([[1.0f64], [2.0]], (&device, dtype)),
            terminated: Tensor::from_data([[false], [true]], &device),
        };
        let mut models = test_models.as_models();
        agent.validate_train_models(&models).unwrap();
        let targets = agent.bellman_targets(&models, &batch).unwrap();
        assert_eq!(targets.dtype(), dtype);
        assert!(!targets.is_require_grad());
        for (actual, expected) in numbers(targets.clone()).into_iter().zip([2.35, 2.0]) {
            assert!((actual - expected).abs() < 1e-6);
        }
        let actor_before = models.actor.online().weight.val().into_data();
        let critic_before = numbers(
            ActionValueCriticNetwork::<_, 2, 3>::replay_values(
                models.critics[0].online(),
                &batch.observations,
                &batch.actions,
            )
            .unwrap(),
        );
        let progress = ScheduleProgress::new(None).unwrap();
        let critic_update = agent
            .optimize_critics(&mut models, &batch, &targets, &progress)
            .unwrap();
        let expected_loss =
            ((critic_before[0] - 2.35).powi(2) + (critic_before[1] - 2.0).powi(2)) / 2.0;
        assert!((numbers(critic_update.losses[0].clone())[0] - expected_loss).abs() < 1e-6);
        assert_eq!(models.actor.online().weight.val().into_data(), actor_before);
        let before = numbers(
            ActionValueCriticNetwork::<_, 2, 3>::replay_values(
                models.critics[0].online(),
                &batch.observations,
                &batch.actions,
            )
            .unwrap(),
        );
        let actor_update = agent
            .optimize_actor(&mut models, &batch.observations, &progress)
            .unwrap();
        assert_eq!(actor_update.loss.dims(), [1]);
        assert_ne!(models.actor.online().weight.val().into_data(), actor_before);
        assert_eq!(
            numbers(
                ActionValueCriticNetwork::<_, 2, 3>::replay_values(
                    models.critics[0].online(),
                    &batch.observations,
                    &batch.actions,
                )
                .unwrap()
            ),
            before
        );
        assert_eq!(models.actor.target().weight.val().into_data(), actor_before);
        agent.update_targets(&mut models).unwrap();
        assert_eq!(
            models.actor.target().weight.id,
            models.actor.online().weight.id
        );
        assert!(!models.actor.target().weight.val().is_require_grad());
        let expected = 0.25 * numbers(models.actor.online().weight.val())[0] + 0.75 * 0.25;
        assert!((numbers(models.actor.target().weight.val())[0] - expected).abs() < 1e-6);
    }
}

#[test]
fn collection_keeps_delay_cadence_terminal_targets_and_episode_metrics() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut agent = agent(&device, DType::F64, 2);
    let mut test_models = TestModels::new(&device, DType::F64);
    agent.actor_learning_rate_schedule =
        Arc::new(|progress: f64| if progress >= 0.2 { 0.02 } else { 0.01 });
    let env_device = device.clone().without_autodiff();
    let env = VectorizedGymWrapper::new(vec![
        EpisodeEnv {
            device: env_device.clone(),
            truncate: false,
            steps: 0,
        },
        EpisodeEnv {
            device: env_device.clone(),
            truncate: true,
            steps: 0,
        },
    ])
    .unwrap();
    let mut env = OutputMapMultiGymWrapper::new(env, Ok, f64_rewards);
    let initial = test_models.actor.target().weight.val().into_data();
    let mut logger = Logger::default();
    agent
        .learn(test_models.as_models(), &mut env, 4, &mut logger)
        .unwrap();
    assert_eq!(agent.schedule_progress.elapsed_steps(), 4);
    assert_eq!(logger.updates, [2, 4]);
    assert_eq!(logger.actor_updated, [false, true]);
    assert_eq!(logger.actor_learning_rates, [None, Some(0.02)]);
    assert_eq!(logger.rewards, [vec![2.0, 2.0], vec![2.0, 2.0]]);
    assert_eq!(
        logger.episodes,
        [(4.0, 2, true, false, 3), (4.0, 2, false, true, 4)]
    );
    assert_eq!(logger.replay_lengths, [2, 4]);
    assert_ne!(test_models.actor.target().weight.val().into_data(), initial);
    assert_eq!(agent.get_action_space().shape().as_leaf().unwrap(), [1]);
    assert_eq!(
        agent.get_observation_space().shape().as_leaf().unwrap(),
        [1]
    );
    let batch = agent
        .replay
        .as_mut()
        .unwrap()
        .storage_mut()
        .gather(&[2, 3])
        .unwrap();
    assert_eq!(numbers(batch.next_observations), [2.0, 2.0]);
    assert_eq!(
        batch
            .terminated
            .into_data()
            .iter::<bool>()
            .collect::<Vec<_>>(),
        [true, false]
    );
    agent
        .learn(test_models.as_models(), &mut env, 2, &mut logger)
        .unwrap();
    assert_eq!(logger.updates, [2, 4, 6]);
    assert_eq!(logger.actor_learning_rates, [None, Some(0.02), None]);
    assert_eq!(logger.actor_updated, [false, true, false]);
    assert_eq!(agent.schedule_progress.elapsed_steps(), 6);
    let len = agent.replay.as_ref().unwrap().len();
    let single = VectorizedGymWrapper::from(EpisodeEnv {
        device: env_device,
        truncate: false,
        steps: 0,
    });
    let mut single = OutputMapMultiGymWrapper::new(single, Ok, f64_rewards);
    assert!(matches!(
        agent.learn(test_models.as_models(), &mut single, 1, &mut logger),
        Err(DeterministicActorCriticError::ReplayStorageError(
            DeterministicReplayError::Storage(ReplayStorageError::EnvironmentCountMismatch {
                expected: 2,
                actual: 1
            })
        ))
    ));
    assert_eq!(agent.replay.as_ref().unwrap().len(), len);
}

#[test]
fn caller_collected_steps_reject_length_mismatches_and_recover() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let env_device = device.clone().without_autodiff();
    let mut env = VectorizedGymWrapper::new(vec![
        EpisodeEnv {
            device: env_device.clone(),
            truncate: false,
            steps: 0,
        },
        EpisodeEnv {
            device: env_device,
            truncate: false,
            steps: 0,
        },
    ])
    .unwrap();
    let mut agent = agent(&device, DType::F64, 2);
    let mut test_models = TestModels::new(&device, DType::F64);
    let mut logger = Logger::default();

    let observations = env.reset().unwrap();
    let actions = agent
        .act(test_models.actor.online(), &observations)
        .unwrap()
        .without_autodiff();
    let mut bad_step = env.step(actions.clone()).unwrap();
    bad_step.terminated.pop();
    assert!(
        agent
            .learn_from_timesteps(
                test_models.as_models(),
                &observations,
                actions.clone(),
                bad_step,
                &mut logger,
            )
            .is_err()
    );

    let observations = env.reset().unwrap();
    let actions = agent
        .act(test_models.actor.online(), &observations)
        .unwrap()
        .without_autodiff();
    let step = env.step(actions.clone()).unwrap();
    assert!(matches!(
        agent.learn_from_timesteps(
            test_models.as_models(),
            &observations,
            actions.clone(),
            step.clone(),
            &mut logger
        ),
        Err(DeterministicActorCriticError::ReplayStorageError(
            DeterministicReplayError::Storage(ReplayStorageError::DTypeMismatch {
                field: "rewards",
                expected: DType::F64,
                actual: DType::F32,
            })
        ))
    ));
    assert_eq!(agent.schedule_progress.elapsed_steps(), 0);
    agent
        .learn_from_timesteps(
            test_models.as_models(),
            &observations,
            actions,
            f64_rewards(step).unwrap(),
            &mut logger,
        )
        .unwrap();
    assert_eq!(agent.schedule_progress.elapsed_steps(), 2);
}

fn f64_rewards(mut step: MultiGymStepInfo) -> Result<MultiGymStepInfo, Infallible> {
    step.rewards = step.rewards.cast(DType::F64);
    Ok(step)
}

#[test]
fn noise_is_seeded_clipped_and_keeps_float_dtypes() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    for dtype in [DType::F32, DType::F64] {
        let values = Tensor::<2>::zeros([8, 2], (&device, dtype)).require_grad();
        device.seed(18);
        let first = add_gaussian_noise(&values, 0.5, Some(0.1));
        device.seed(18);
        assert_eq!(
            first.clone().into_data(),
            add_gaussian_noise(&values, 0.5, Some(0.1)).into_data()
        );
        assert!(
            numbers(first.clone())
                .iter()
                .all(|value| value.abs() <= 0.100001)
        );
        assert_eq!(first.dtype(), dtype);
        assert_eq!(
            numbers(values.grad(&first.sum().backward()).unwrap()),
            [1.0; 16]
        );
    }
}

struct BooleanSpace;

impl ObservationSpace for BooleanSpace {
    type Batch = Tensor<3, Bool>;

    /// Checks native Bool observations [batch_size, 1, 1] without changing axes or dtype.
    fn contains(&self, values: &Tensor<3, Bool>) -> bool {
        values.dims()[1..] == [1, 1]
    }

    fn shape(&self) -> Shape {
        Shape::Leaf(vec![1, 1])
    }
}

#[derive(Module, Debug)]
struct BooleanActor {
    weight: Param<Tensor<2>>,
}

impl Forward<Tensor<3, Bool>> for BooleanActor {
    type Output = Tensor<2>;
    type Error = Infallible;

    /// Converts native Bool observations [batch_size, 1, 1] explicitly to Float features [batch_size, 1] and returns Float actions [batch_size, 1].
    fn forward(&self, input: Tensor<3, Bool>) -> Result<Tensor<2>, Self::Error> {
        let count = input.dims()[0];
        Ok(input
            .float()
            .cast(self.weight.val().dtype())
            .reshape([count, 1])
            .matmul(self.weight.val()))
    }
}

#[derive(Module, Debug)]
struct BooleanCritic {
    weight: Param<Tensor<2>>,
}

impl ActionValueCriticNetwork<Tensor<3, Bool>, 2, 3> for BooleanCritic {
    type ActionKind = Float;
    type Error = Infallible;

    /// Converts native Bool observations [batch_size, 1, 1] to Float and joins actions [batch_size, 1], returning Q values [batch_size, 1].
    fn replay_values(
        &self,
        observations: &Tensor<3, Bool>,
        actions: &Tensor<2>,
    ) -> Result<Tensor<2>, Self::Error> {
        let count = observations.dims()[0];
        Ok(Tensor::cat(
            vec![
                observations
                    .clone()
                    .float()
                    .cast(self.weight.val().dtype())
                    .reshape([count, 1]),
                actions.clone(),
            ],
            1,
        )
        .matmul(self.weight.val()))
    }

    /// Broadcasts native Bool observations [batch_size, 1, 1] over Float candidates [batch_size, candidate_count, 1].
    /// Returns Q values [batch_size, candidate_count, 1] in the parameter dtype, preserving gradients.
    fn policy_values(
        &self,
        observations: &Tensor<3, Bool>,
        actions: &Tensor<3>,
    ) -> Result<Tensor<3>, Self::Error> {
        let [count, candidates, _] = actions.dims();
        let features = observations
            .clone()
            .float()
            .cast(self.weight.val().dtype())
            .reshape([count, 1, 1])
            .expand([count, candidates, 1]);
        Ok(Tensor::cat(vec![features, actions.clone()], 2)
            .reshape([count * candidates, 2])
            .matmul(self.weight.val())
            .reshape([count, candidates, 1]))
    }

    /// Returns Q values [batch_size, candidate_count, 1] from native Bool observations and Float candidates with the policy layouts.
    /// Freezes critic parameters while retaining candidate-action gradients.
    fn actor_values(
        &self,
        observations: &Tensor<3, Bool>,
        actions: &Tensor<3>,
    ) -> Result<Tensor<3>, Self::Error> {
        self.clone()
            .set_require_grad(false)
            .policy_values(observations, actions)
    }
}

struct BooleanEnv {
    device: Device,
    malformed: bool,
}

impl MultiGym<(), 2> for BooleanEnv {
    type Error = Infallible;
    type ActionSpace = BoxSpace<2>;
    type ObservationSpace = BooleanSpace;

    /// Accepts Float actions [2, 1] and returns Bool reset observations [2, 1, 1] with unbatched terminal observations [1, 1].
    fn step(
        &mut self,
        actions: Tensor<2>,
    ) -> Result<MultiGymStepInfo<(), Tensor<3, Bool>>, Self::Error> {
        assert_eq!(actions.dims(), [2, 1]);
        assert!(!actions.is_autodiff());
        let terminal = if self.malformed {
            Tensor::from_data([[true, false]], &self.device)
        } else {
            Tensor::from_data([[true]], &self.device)
        };
        Ok(MultiGymStepInfo {
            observations: Tensor::from_data([[[false]], [[true]]], &self.device),
            rewards: Tensor::ones([2, 1], (&self.device, DType::F64)),
            infos: vec![(), ()],
            terminated: vec![false, true],
            truncated: vec![true, false],
            terminal_observations: vec![
                Some(terminal),
                Some(Tensor::from_data([[false]], &self.device)),
            ],
        })
    }

    fn action_space(&self) -> BoxSpace<2> {
        BoxSpace::new_with_universal_bounds([1, 1], -1.0, 1.0, &self.device)
    }

    fn observation_space(&self) -> BooleanSpace {
        BooleanSpace
    }

    fn num_envs(&self) -> usize {
        2
    }

    /// Returns native Bool observations [2, 1, 1] on the CPU environment device.
    fn reset(&mut self) -> Result<Tensor<3, Bool>, Self::Error> {
        Ok(Tensor::from_data([[[true]], [[false]]], &self.device))
    }
}

#[test]
fn native_high_rank_boolean_collection_trains_and_rejects_invalid_terminals() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut env = BooleanEnv {
        device: device.clone().without_autodiff(),
        malformed: false,
    };
    let mut actor = OnlineTarget::new(BooleanActor {
        weight: Param::from_tensor(Tensor::from_data([[0.25f64]], (&device, DType::F64))),
    });
    let mut actor_opt = SgdConfig::new().init();
    let mut critics = vec![OnlineTarget::new(BooleanCritic {
        weight: Param::from_tensor(Tensor::from_data([[0.5f64], [1.0]], (&device, DType::F64))),
    })];
    let mut critic_opts = vec![SgdConfig::new().init()];
    let mut agent = DeterministicActorCriticAgent::<
        DeterministicActorCriticModelGroup<
            BooleanActor,
            BooleanCritic,
            Tensor<3, Bool>,
            Tensor<2>,
            Tensor<3>,
        >,
        _,
        _,
        _,
        Infallible,
    >::builder()
    .actor_learning_rate(Arc::new(0.01))
    .critic_learning_rates(vec![Arc::new(0.01)])
    .strategy(TestStrategy {
        interval: 1,
        noise: 0.0,
        clip: 0.0,
    })
    .action_space(env.action_space())
    .observation_space(BooleanSpace)
    .replay_device(Device::cpu())
    .dtype(DType::F64)
    .replay_capacity(8)
    .batch_size(2)
    .training_horizon(10)
    .training_start(0)
    .exploration_noise(0.0)
    .build()
    .unwrap();
    let observations = env.reset().unwrap();
    assert_eq!(
        numbers(
            agent
                .act_deterministic(actor.online(), &observations)
                .unwrap()
        ),
        [0.25, 0.0]
    );
    let actor_before = actor.online().weight.val().into_data();
    struct Silent;
    impl DeterministicActorCriticLogger for Silent {
        fn log_update(&mut self, _entry: &DeterministicActorCriticLogEntry) {}

        fn log_collection(&mut self, _entry: &DeterministicActorCriticCollectionLogEntry) {}
    }
    agent
        .learn(
            DeterministicActorCriticModels {
                actor: &mut actor,
                actor_optimizer: &mut actor_opt,
                critics: &mut critics,
                critic_optimizers: &mut critic_opts,
            },
            &mut env,
            2,
            &mut Silent,
        )
        .unwrap();
    assert_ne!(actor.online().weight.val().into_data(), actor_before);
    let batch = agent
        .replay
        .as_mut()
        .unwrap()
        .storage_mut()
        .gather(&[0, 1])
        .unwrap();
    assert_eq!(batch.observations.device(), Device::cpu());
    assert_eq!(batch.actions.device(), Device::cpu());
    assert_eq!(batch.observations.dims(), [2, 1, 1]);
    assert_eq!(
        batch
            .observations
            .into_data()
            .iter::<bool>()
            .collect::<Vec<_>>(),
        [true, false]
    );
    assert_eq!(
        batch
            .next_observations
            .into_data()
            .iter::<bool>()
            .collect::<Vec<_>>(),
        [true, false]
    );
    assert_eq!(batch.actions.dtype(), DType::F64);
    assert_eq!(batch.rewards.dtype(), DType::F64);
    let len = agent.replay.as_ref().unwrap().len();
    let elapsed = agent.schedule_progress.elapsed_steps();
    env.malformed = true;
    assert!(matches!(
        agent.learn(
            DeterministicActorCriticModels {
                actor: &mut actor,
                actor_optimizer: &mut actor_opt,
                critics: &mut critics,
                critic_optimizers: &mut critic_opts,
            },
            &mut env,
            2,
            &mut Silent,
        ),
        Err(DeterministicActorCriticError::Shape {
            field: "terminal observations",
            ..
        })
    ));
    assert_eq!(agent.replay.as_ref().unwrap().len(), len);
    assert_eq!(agent.schedule_progress.elapsed_steps(), elapsed);
}

#[test]
fn builder_and_actions_reject_invalid_contracts() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let build = |rate, dtype| {
        DeterministicActorCriticAgent::<
            DeterministicActorCriticModelGroup<LinearModel, ScalarStateActionCritic<LinearModel>>,
            _,
            _,
            _,
            Infallible,
        >::builder()
        .actor_learning_rate(Arc::new(rate))
        .critic_learning_rates(vec![Arc::new(0.01)])
        .strategy(TestStrategy {
            interval: 1,
            noise: 0.0,
            clip: 0.0,
        })
        .action_space(BoxSpace::new_with_universal_bounds(
            [1, 1],
            -1.0,
            1.0,
            &device,
        ))
        .observation_space(BoxSpace::new_unbounded([1, 1], &device))
        .dtype(dtype)
        .training_horizon(10)
        .build()
    };
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            build(rate, DType::F32),
            Err(DeterministicActorCriticConfigurationError::InvalidActorLearningRate)
        ));
    }
    assert!(matches!(
        build(0.01, DType::U32),
        Err(DeterministicActorCriticConfigurationError::InvalidDType(
            DType::U32
        ))
    ));
    assert!(matches!(
        space_storage_shape::<3>("observation", Shape::Leaf(vec![1]), 8),
        Err(DeterministicActorCriticConfigurationError::SpaceRank {
            expected: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        space_storage_shape::<2>("action", Shape::Leaf(vec![0]), 8),
        Err(DeterministicActorCriticConfigurationError::ZeroItemDimension { .. })
    ));
    let mut agent = agent(&device, DType::F32, 1);
    let actor = linear_model(&[0.25], &device, DType::F32);
    assert!(matches!(
        agent.act(&actor, &Tensor::zeros([2, 2], &device)),
        Err(DeterministicActorCriticError::Shape {
            field: "observations",
            ..
        })
    ));
    assert!(matches!(
        agent.act(&actor, &Tensor::zeros([0, 1], &device)),
        Err(DeterministicActorCriticError::EmptyBatch)
    ));
    assert!(matches!(
        agent.decode_actions(Tensor::zeros([2, 1], (&device, DType::F64)), 2),
        Err(DeterministicActorCriticError::DType {
            field: "policy actions",
            ..
        })
    ));
    assert!(matches!(
        agent.decode_actions(Tensor::zeros([2, 2], &device), 2),
        Err(DeterministicActorCriticError::Shape {
            field: "policy actions",
            ..
        })
    ));
}

#[test]
fn ddpg_and_td3_train_on_mixed_dtype_tuple_observations() {
    use super::{ddpg::DDPGAgent, td3::TD3Agent};
    use crate::agents::Agent;
    use crate::gym::{Gym, ResetInfo, StepInfo, VectorizedGymWrapper};
    use burn::tensor::Int;

    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    type MixedObs = (Tensor<4, Int>, Tensor<2, Int>, Tensor<2>);
    type MixedItem = (Tensor<3, Int>, Tensor<1, Int>, Tensor<1>);

    struct IntSpace<const R: usize> {
        shape: Vec<usize>,
    }

    impl<const R: usize> ObservationSpace for IntSpace<R>
    where
        Tensor<R, Int>: ObservationBatch,
    {
        type Batch = Tensor<R, Int>;

        fn contains(&self, values: &Self::Batch) -> bool {
            values.dims()[1..] == self.shape[..]
        }

        fn shape(&self) -> Shape {
            Shape::Leaf(self.shape.clone())
        }
    }

    type MixedSpace = (IntSpace<4>, IntSpace<2>, BoxSpace<2>);

    struct MixedContinuousGym {
        device: Device,
        step_count: usize,
    }

    impl MixedContinuousGym {
        fn obs(&self) -> MixedItem {
            let value = (self.step_count as i32) + 1;
            (
                Tensor::full([1, 2, 2], value, (&self.device, DType::U8)),
                Tensor::from_data([2i64], (&self.device, DType::I64)),
                Tensor::from_data([0.5f32, -0.25], (&self.device, DType::F32)),
            )
        }
    }

    impl Gym for MixedContinuousGym {
        type Error = Infallible;
        type ActionSpace = BoxSpace<2>;
        type ObservationSpace = MixedSpace;

        /// Accepts continuous action `[1]` and returns a mixed-dtype tuple observation.
        fn step(&mut self, _action: Tensor<1>) -> Result<StepInfo<(), MixedItem>, Self::Error> {
            self.step_count += 1;
            Ok(StepInfo {
                observation: self.obs(),
                reward: 1.0,
                terminated: self.step_count.is_multiple_of(3),
                truncated: false,
                info: (),
            })
        }

        fn reset(&mut self) -> Result<ResetInfo<(), MixedItem>, Self::Error> {
            self.step_count = 0;
            Ok(ResetInfo {
                observation: self.obs(),
                info: (),
            })
        }

        fn action_space(&self) -> BoxSpace<2> {
            BoxSpace::new_with_universal_bounds([1, 1], -1.0, 1.0, &self.device)
        }

        fn observation_space(&self) -> MixedSpace {
            (
                IntSpace {
                    shape: vec![1, 2, 2],
                },
                IntSpace { shape: vec![1] },
                BoxSpace::new_unbounded([1, 2], &self.device),
            )
        }
    }

    #[derive(Module, Debug)]
    struct MixedTupleActor {
        weight: Param<Tensor<2>>,
    }

    impl Forward<MixedObs> for MixedTupleActor {
        type Output = Tensor<2>;
        type Error = Infallible;

        fn forward(&self, input: MixedObs) -> Result<Tensor<2>, Self::Error> {
            let (image, lives, velocity) = input;
            assert_eq!(image.dtype(), DType::U8);
            assert_eq!(lives.dtype(), DType::I64);
            assert_eq!(velocity.dtype(), DType::F32);
            let batch = velocity.dims()[0];
            let features = Tensor::cat(
                vec![
                    image.float().reshape([batch, 4]),
                    lives.float().reshape([batch, 1]),
                    velocity,
                ],
                1,
            );
            Ok(features.matmul(self.weight.val()))
        }
    }

    #[derive(Module, Debug)]
    struct MixedTupleCritic {
        weight: Param<Tensor<2>>,
    }

    impl ActionValueCriticNetwork<MixedObs, 2, 3> for MixedTupleCritic {
        type ActionKind = Float;
        type Error = Infallible;

        /// Joins mixed-dtype tuple observations with Float actions `[batch_size, 1]`, returning Q values `[batch_size, 1]`.
        fn replay_values(
            &self,
            observations: &MixedObs,
            actions: &Tensor<2>,
        ) -> Result<Tensor<2>, Self::Error> {
            let (image, lives, velocity) = observations;
            assert_eq!(image.dtype(), DType::U8);
            assert_eq!(lives.dtype(), DType::I64);
            assert_eq!(velocity.dtype(), DType::F32);
            let batch = velocity.dims()[0];
            let features = Tensor::cat(
                vec![
                    image.clone().float().reshape([batch, 4]),
                    lives.clone().float().reshape([batch, 1]),
                    velocity.clone(),
                    actions.clone(),
                ],
                1,
            );
            Ok(features.matmul(self.weight.val()))
        }

        /// Broadcasts mixed-dtype tuple observations over Float candidates `[batch_size, candidates, 1]`, returning `[batch_size, candidates, 1]`.
        fn policy_values(
            &self,
            observations: &MixedObs,
            actions: &Tensor<3>,
        ) -> Result<Tensor<3>, Self::Error> {
            let (image, lives, velocity) = observations;
            let [batch, candidates, _] = actions.dims();
            let features = Tensor::cat(
                vec![
                    image.clone().float().reshape([batch, 4]),
                    lives.clone().float().reshape([batch, 1]),
                    velocity.clone(),
                ],
                1,
            )
            .unsqueeze_dim::<3>(1)
            .repeat_dim(1, candidates);
            Ok(Tensor::cat(vec![features, actions.clone()], 2)
                .reshape([batch * candidates, 8])
                .matmul(self.weight.val())
                .reshape([batch, candidates, 1]))
        }

        /// Evaluates mixed-dtype tuple observations with Float candidates `[batch_size, candidates, 1]` without critic gradients.
        fn actor_values(
            &self,
            observations: &MixedObs,
            actions: &Tensor<3>,
        ) -> Result<Tensor<3>, Self::Error> {
            let (image, lives, velocity) = observations;
            let [batch, candidates, _] = actions.dims();
            let features = Tensor::cat(
                vec![
                    image.clone().float().reshape([batch, 4]),
                    lives.clone().float().reshape([batch, 1]),
                    velocity.clone(),
                ],
                1,
            )
            .unsqueeze_dim::<3>(1)
            .repeat_dim(1, candidates);
            Ok(Tensor::cat(vec![features, actions.clone()], 2)
                .reshape([batch * candidates, 8])
                .matmul(self.weight.val().detach())
                .reshape([batch, candidates, 1]))
        }
    }

    let make_env = || {
        VectorizedGymWrapper::new(vec![
            MixedContinuousGym {
                device: device.clone(),
                step_count: 0,
            },
            MixedContinuousGym {
                device: device.clone(),
                step_count: 0,
            },
        ])
        .unwrap()
    };
    let make_actor = || {
        OnlineTarget::new(MixedTupleActor {
            weight: Param::from_tensor(Tensor::full([7, 1], 0.1, &device)),
        })
    };
    let make_critic = || {
        OnlineTarget::new(MixedTupleCritic {
            weight: Param::from_tensor(Tensor::full([8, 1], 0.2, &device)),
        })
    };

    let mut ddpg_env = make_env();
    let mut ddpg_actor = make_actor();
    let mut ddpg_actor_opt = SgdConfig::new().init();
    let mut ddpg_critic = make_critic();
    let mut ddpg_critic_opt = SgdConfig::new().init();
    let mut ddpg = DDPGAgent::builder()
        .actor_learning_rate(0.05)
        .critic_learning_rate(0.05)
        .action_space(ddpg_env.action_space())
        .observation_space(ddpg_env.observation_space())
        .exploration_noise(0.0)
        .replay_capacity(16)
        .batch_size(4)
        .training_start(0)
        .update_frequency(2)
        .training_horizon(8)
        .build()
        .unwrap();
    let mut saved = ScheduleProgress::new(Some(16)).unwrap();
    saved.set_elapsed_steps(4);
    ddpg.set_schedule_progress(saved);
    assert_eq!(ddpg.schedule_progress(), saved);
    ddpg.learn(
        super::ddpg::DDPGModels::builder()
            .actor(&mut ddpg_actor)
            .actor_optimizer(&mut ddpg_actor_opt)
            .critic(&mut ddpg_critic)
            .critic_optimizer(&mut ddpg_critic_opt)
            .build(),
        &mut ddpg_env,
        8,
    )
    .unwrap();
    assert_eq!(ddpg.schedule_progress().get_elapsed_fraction(), 0.75);

    let mut td3_env = make_env();
    let mut td3_actor = make_actor();
    let mut td3_actor_opt = SgdConfig::new().init();
    let mut td3_critics = vec![make_critic(), make_critic()];
    let mut td3_critic_opts = vec![SgdConfig::new().init(), SgdConfig::new().init()];
    let mut td3 = TD3Agent::builder()
        .actor_learning_rate(0.05)
        .critic_learning_rates(vec![0.05, 0.05])
        .action_space(td3_env.action_space())
        .observation_space(td3_env.observation_space())
        .exploration_noise(0.0)
        .replay_capacity(16)
        .batch_size(4)
        .training_start(0)
        .update_frequency(2)
        .training_horizon(8)
        .build()
        .unwrap();
    td3.set_schedule_progress(saved);
    assert_eq!(td3.schedule_progress(), saved);
    td3.learn(
        super::td3::TD3Models::builder()
            .actor(&mut td3_actor)
            .actor_optimizer(&mut td3_actor_opt)
            .critics(&mut td3_critics)
            .critic_optimizers(&mut td3_critic_opts)
            .build(),
        &mut td3_env,
        8,
    )
    .unwrap();
    assert_eq!(td3.schedule_progress().get_elapsed_fraction(), 0.75);
}

#[test]
fn rejected_first_transition_does_not_lock_replay_observation_dtype() {
    use super::ddpg::{DDPGAgent, DDPGModels};
    use crate::agents::Agent;
    use crate::gym::MultiGymStepInfo;

    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut actor = OnlineTarget::new(linear_model(&[0.25], &device, DType::F32));
    let mut actor_opt = SgdConfig::new().init();
    let mut critic = OnlineTarget::new(ScalarStateActionCritic::new(linear_model(
        &[0.5, 0.5],
        &device,
        DType::F32,
    )));
    let mut critic_opt = SgdConfig::new().init();
    let mut ddpg = DDPGAgent::<_, BoxSpace<2>, BoxSpace<2>, Infallible, ()>::builder()
        .actor_learning_rate(0.05)
        .critic_learning_rate(0.05)
        .action_space(BoxSpace::new_with_universal_bounds(
            [1, 1],
            -1.0,
            1.0,
            &device,
        ))
        .observation_space(BoxSpace::new_unbounded([1, 1], &device))
        .exploration_noise(0.0)
        .replay_capacity(8)
        .batch_size(2)
        .training_start(10)
        .training_horizon(10)
        .build()
        .unwrap();

    let bad_actions = Tensor::<2>::zeros([1, 1], (&device, DType::F32));
    let bad_rewards = Tensor::<2>::ones([1, 1], (&device, DType::F32));
    let bad_observations = Tensor::<2>::ones([1, 1], (&device, DType::F64));
    let bad_next_f32 = Tensor::<2>::ones([1, 1], (&device, DType::F32));
    let bad_step = MultiGymStepInfo {
        observations: bad_next_f32,
        rewards: bad_rewards,
        terminated: vec![false],
        truncated: vec![false],
        infos: vec![()],
        terminal_observations: vec![None],
    };
    assert!(
        ddpg.learn_from_timesteps(
            DDPGModels::builder()
                .actor(&mut actor)
                .actor_optimizer(&mut actor_opt)
                .critic(&mut critic)
                .critic_optimizer(&mut critic_opt)
                .build(),
            &bad_observations,
            bad_actions,
            bad_step,
        )
        .is_err()
    );

    // Retry with a different environment count (2) and valid F32 observations to verify neither
    // replay dtype nor environment_count was locked by the rejected first transition.
    let actions = Tensor::<2>::zeros([2, 1], (&device, DType::F32));
    let rewards = Tensor::<2>::ones([2, 1], (&device, DType::F32));
    let good_observations = Tensor::<2>::ones([2, 1], (&device, DType::F32));
    let next_f32 = Tensor::<2>::ones([2, 1], (&device, DType::F32));
    let good_step = MultiGymStepInfo {
        observations: next_f32,
        rewards,
        terminated: vec![false, false],
        truncated: vec![false, false],
        infos: vec![(), ()],
        terminal_observations: vec![None, None],
    };
    ddpg.learn_from_timesteps(
        DDPGModels::builder()
            .actor(&mut actor)
            .actor_optimizer(&mut actor_opt)
            .critic(&mut critic)
            .critic_optimizer(&mut critic_opt)
            .build(),
        &good_observations,
        actions,
        good_step,
    )
    .unwrap();

    // Once replay is initialized with F32 observations, action selection must reject F64 inputs.
    assert!(matches!(
        ddpg.act(actor.online(), &bad_observations, &mut ()),
        Err(DeterministicActorCriticError::DType {
            field: "observations",
            expected: DType::F32,
            actual: DType::F64,
        })
    ));
}

#[test]
fn act_checks_custom_observation_dtype_without_single_row_write_check() {
    use super::ddpg::DDPGAgent;
    use crate::agents::Agent;
    use crate::gym::MultiGymStepInfo;
    use crate::observation_batch::{ObservationBatch, ObservationBatchError};
    use std::ops::Range;

    #[derive(Clone, Debug)]
    struct EvenWriteBatch(Tensor<2>);

    impl ObservationBatch for EvenWriteBatch {
        type Item = Tensor<1>;

        fn stack(items: Vec<Self::Item>) -> Result<Self, ObservationBatchError> {
            <Tensor<2> as ObservationBatch>::stack(items).map(Self)
        }
        fn cat(batches: Vec<Self>) -> Result<Self, ObservationBatchError> {
            <Tensor<2> as ObservationBatch>::cat(batches.into_iter().map(|b| b.0).collect())
                .map(Self)
        }
        /// Selects rows indexed by rank-1 Int indices `[selection_size]`.
        fn select(
            self,
            indices: Tensor<1, burn::tensor::Int>,
        ) -> Result<Self, ObservationBatchError> {
            <Tensor<2> as ObservationBatch>::select(self.0, indices).map(Self)
        }
        fn slice_rows(&self, range: Range<usize>) -> Result<Self, ObservationBatchError> {
            <Tensor<2> as ObservationBatch>::slice_rows(&self.0, range).map(Self)
        }
        fn row(&self, index: usize) -> Result<Self::Item, ObservationBatchError> {
            <Tensor<2> as ObservationBatch>::row(&self.0, index)
        }
        fn replace_rows(
            self,
            replacements: Vec<(usize, Self::Item)>,
        ) -> Result<Self, ObservationBatchError> {
            <Tensor<2> as ObservationBatch>::replace_rows(self.0, replacements).map(Self)
        }
        fn zeros_like(
            &self,
            batch_size: usize,
            device: &Device,
        ) -> Result<Self, ObservationBatchError> {
            <Tensor<2> as ObservationBatch>::zeros_like(&self.0, batch_size, device).map(Self)
        }
        fn validate_dtypes_match(&self, other: &Self) -> Result<(), ObservationBatchError> {
            self.0.validate_dtypes_match(&other.0)
        }
        fn validate_assign_rows(
            &self,
            range: &Range<usize>,
            values: &Self,
        ) -> Result<(), ObservationBatchError> {
            if !range.len().is_multiple_of(2) {
                return Err(ObservationBatchError::BatchSizeMismatch {
                    expected: 2,
                    actual: range.len(),
                });
            }
            self.0.validate_assign_rows(range, &values.0)
        }
        fn assign_rows(
            &mut self,
            range: Range<usize>,
            values: Self,
        ) -> Result<(), ObservationBatchError> {
            self.validate_assign_rows(&range, &values)?;
            self.0.assign_rows(range, values.0)
        }
        fn batch_size(&self) -> usize {
            self.0.batch_size()
        }
        fn item_shape(&self) -> Shape {
            self.0.item_shape()
        }
        fn device(&self) -> Device {
            self.0.device()
        }
        fn item_is_on_device(item: &Self::Item, device: &Device) -> bool {
            Tensor::<2>::item_is_on_device(item, device)
        }
        fn to_device(self, device: &Device) -> Self {
            Self(self.0.to_device(device))
        }
        fn without_autodiff(self) -> Self {
            Self(self.0.without_autodiff())
        }
    }

    struct EvenWriteSpace;
    impl ObservationSpace for EvenWriteSpace {
        type Batch = EvenWriteBatch;
        fn contains(&self, values: &EvenWriteBatch) -> bool {
            values.0.dims()[1] == 1
        }
        fn shape(&self) -> Shape {
            Shape::Leaf(vec![1])
        }
    }

    #[derive(Module, Debug)]
    struct EvenActor {
        inner: LinearModel,
    }
    impl Forward<EvenWriteBatch> for EvenActor {
        type Output = Tensor<2>;
        type Error = Infallible;
        fn forward(&self, input: EvenWriteBatch) -> Result<Tensor<2>, Self::Error> {
            self.inner.forward(input.0)
        }
    }

    #[derive(Module, Debug)]
    struct EvenCritic {
        inner: LinearModel,
    }
    impl ActionValueCriticNetwork<EvenWriteBatch, 2, 3> for EvenCritic {
        type ActionKind = Float;
        type Error = Infallible;
        /// Maps custom observations and Float actions `[batch_size, 1]` to Q-values `[batch_size, 1]`.
        fn replay_values(
            &self,
            observations: &EvenWriteBatch,
            actions: &Tensor<2>,
        ) -> Result<Tensor<2>, Self::Error> {
            self.inner.forward(Tensor::cat(
                vec![observations.0.clone(), actions.clone()],
                1,
            ))
        }
        /// Maps custom observations and Float candidates `[batch_size, candidates, 1]` to Q-values `[batch_size, candidates, 1]`.
        fn policy_values(
            &self,
            observations: &EvenWriteBatch,
            candidate_actions: &Tensor<3>,
        ) -> Result<Tensor<3>, Self::Error> {
            let [batch, candidates, _] = candidate_actions.dims();
            let actions = candidate_actions.clone().reshape([batch * candidates, 1]);
            let obs = observations
                .0
                .clone()
                .unsqueeze_dim::<3>(1)
                .repeat_dim(1, candidates)
                .reshape([batch * candidates, 1]);
            Ok(self
                .inner
                .forward(Tensor::cat(vec![obs, actions], 1))?
                .reshape([batch, candidates, 1]))
        }
        /// Maps custom observations and Float candidates `[batch_size, candidates, 1]` to actor Q-values `[batch_size, candidates, 1]`.
        fn actor_values(
            &self,
            observations: &EvenWriteBatch,
            candidate_actions: &Tensor<3>,
        ) -> Result<Tensor<3>, Self::Error> {
            self.policy_values(observations, candidate_actions)
        }
    }

    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut actor = OnlineTarget::new(EvenActor {
        inner: linear_model(&[0.25], &device, DType::F32),
    });
    let mut actor_opt = SgdConfig::new().init();
    let mut critic = OnlineTarget::new(EvenCritic {
        inner: linear_model(&[0.5, 0.5], &device, DType::F32),
    });
    let mut critic_opt = SgdConfig::new().init();
    let mut ddpg = DDPGAgent::<_, EvenWriteSpace, BoxSpace<2>, Infallible, ()>::builder()
        .actor_learning_rate(0.05)
        .critic_learning_rate(0.05)
        .action_space(BoxSpace::new_with_universal_bounds(
            [1, 1],
            -1.0,
            1.0,
            &device,
        ))
        .observation_space(EvenWriteSpace)
        .exploration_noise(0.0)
        .replay_capacity(8)
        .batch_size(2)
        .training_start(10)
        .training_horizon(10)
        .build()
        .unwrap();

    let obs_f32 = EvenWriteBatch(Tensor::<2>::ones([2, 1], (&device, DType::F32)));
    let actions = Tensor::<2>::zeros([2, 1], (&device, DType::F32));
    let rewards = Tensor::<2>::ones([2, 1], (&device, DType::F32));
    let step = MultiGymStepInfo {
        observations: obs_f32.clone(),
        rewards,
        terminated: vec![false, false],
        truncated: vec![false, false],
        infos: vec![(), ()],
        terminal_observations: vec![None, None],
    };
    ddpg.learn_from_timesteps(
        super::ddpg::DDPGModels::builder()
            .actor(&mut actor)
            .actor_optimizer(&mut actor_opt)
            .critic(&mut critic)
            .critic_optimizer(&mut critic_opt)
            .build(),
        &obs_f32,
        actions,
        step,
    )
    .unwrap();

    // Even though `EvenWriteBatch::validate_assign_rows` rejects 1-row writes, `act` must accept
    // matching F32 observations (and still reject mismatched F64 observations).
    let single_f32 = EvenWriteBatch(Tensor::<2>::ones([1, 1], (&device, DType::F32)));
    assert_eq!(
        ddpg.act(actor.online(), &single_f32, &mut ())
            .unwrap()
            .dims(),
        [1, 1]
    );

    let single_f64 = EvenWriteBatch(Tensor::<2>::ones([1, 1], (&device, DType::F64)));
    assert!(matches!(
        ddpg.act(actor.online(), &single_f64, &mut ()),
        Err(DeterministicActorCriticError::DType {
            field: "observations",
            expected: DType::F32,
            actual: DType::F64,
        })
    ));
}

#[test]
fn act_accepts_bool_observations_across_different_bool_storage_layouts() {
    use super::ddpg::DDPGAgent;
    use crate::agents::Agent;
    use crate::gym::MultiGymStepInfo;
    use crate::observation_batch::ObservationBatch;

    #[derive(Module, Debug)]
    struct BoolActor {
        inner: LinearModel,
    }
    impl Forward<Tensor<2, Bool>> for BoolActor {
        type Output = Tensor<2>;
        type Error = Infallible;
        /// Maps Bool observations `[batch_size, 1]` to Float actions `[batch_size, 1]`.
        fn forward(&self, input: Tensor<2, Bool>) -> Result<Tensor<2>, Self::Error> {
            self.inner.forward(input.float())
        }
    }

    #[derive(Module, Debug)]
    struct BoolCritic {
        inner: LinearModel,
    }
    impl ActionValueCriticNetwork<Tensor<2, Bool>, 2, 3> for BoolCritic {
        type ActionKind = Float;
        type Error = Infallible;
        /// Maps Bool observations `[batch_size, 1]` and Float actions `[batch_size, 1]` to Q-values `[batch_size, 1]`.
        fn replay_values(
            &self,
            observations: &Tensor<2, Bool>,
            actions: &Tensor<2>,
        ) -> Result<Tensor<2>, Self::Error> {
            self.inner.forward(Tensor::cat(
                vec![observations.clone().float(), actions.clone()],
                1,
            ))
        }
        /// Maps Bool observations `[batch_size, 1]` and Float candidates `[batch_size, candidates, 1]` to Q-values `[batch_size, candidates, 1]`.
        fn policy_values(
            &self,
            observations: &Tensor<2, Bool>,
            candidate_actions: &Tensor<3>,
        ) -> Result<Tensor<3>, Self::Error> {
            let [batch, candidates, _] = candidate_actions.dims();
            let actions = candidate_actions.clone().reshape([batch * candidates, 1]);
            let obs = observations
                .clone()
                .float()
                .unsqueeze_dim::<3>(1)
                .repeat_dim(1, candidates)
                .reshape([batch * candidates, 1]);
            Ok(self
                .inner
                .forward(Tensor::cat(vec![obs, actions], 1))?
                .reshape([batch, candidates, 1]))
        }
        /// Maps Bool observations `[batch_size, 1]` and Float candidates `[batch_size, candidates, 1]` to actor Q-values `[batch_size, candidates, 1]`.
        fn actor_values(
            &self,
            observations: &Tensor<2, Bool>,
            candidate_actions: &Tensor<3>,
        ) -> Result<Tensor<3>, Self::Error> {
            self.policy_values(observations, candidate_actions)
        }
    }

    struct BoolSpace;
    impl ObservationSpace for BoolSpace {
        type Batch = Tensor<2, Bool>;
        /// Checks Bool observations shaped `[batch_size, 1]`.
        fn contains(&self, values: &Tensor<2, Bool>) -> bool {
            values.dims()[1] == 1
        }
        fn shape(&self) -> Shape {
            Shape::Leaf(vec![1])
        }
    }

    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let opt_device = Device::flex().autodiff();
    let env_device = Device::flex();
    let replay_device = Device::cpu();

    // Verify Flex (Bool(Native)) and CubeCL CPU (Bool(U8)) use different Bool storage layouts.
    let flex_bool = Tensor::<2, Bool>::zeros([2, 1], &env_device);
    let cpu_bool =
        <Tensor<2, Bool> as ObservationBatch>::zeros_like(&flex_bool, 2, &replay_device).unwrap();
    assert_eq!(
        flex_bool.dtype(),
        DType::Bool(burn::tensor::BoolStore::Native)
    );
    assert_eq!(cpu_bool.dtype(), DType::Bool(burn::tensor::BoolStore::U8));
    cpu_bool.validate_dtypes_match(&flex_bool).unwrap();

    let mut actor = OnlineTarget::new(BoolActor {
        inner: linear_model(&[0.25], &opt_device, DType::F32),
    });
    let mut actor_opt = SgdConfig::new().init();
    let mut critic = OnlineTarget::new(BoolCritic {
        inner: linear_model(&[0.5, 0.5], &opt_device, DType::F32),
    });
    let mut critic_opt = SgdConfig::new().init();
    let mut ddpg = DDPGAgent::<_, BoolSpace, BoxSpace<2>, Infallible, ()>::builder()
        .actor_learning_rate(0.05)
        .critic_learning_rate(0.05)
        .action_space(BoxSpace::new_with_universal_bounds(
            [1, 1],
            -1.0,
            1.0,
            &opt_device,
        ))
        .observation_space(BoolSpace)
        .exploration_noise(0.0)
        .replay_capacity(8)
        .batch_size(2)
        .replay_device(replay_device)
        .training_start(10)
        .training_horizon(10)
        .build()
        .unwrap();

    let actions = Tensor::<2>::zeros([2, 1], (&opt_device, DType::F32));
    let rewards = Tensor::<2>::ones([2, 1], (&opt_device, DType::F32));
    let step = MultiGymStepInfo {
        observations: flex_bool.clone(),
        rewards,
        terminated: vec![false, false],
        truncated: vec![false, false],
        infos: vec![(), ()],
        terminal_observations: vec![None, None],
    };
    ddpg.learn_from_timesteps(
        super::ddpg::DDPGModels::builder()
            .actor(&mut actor)
            .actor_optimizer(&mut actor_opt)
            .critic(&mut critic)
            .critic_optimizer(&mut critic_opt)
            .build(),
        &flex_bool,
        actions,
        step,
    )
    .unwrap();
    assert_eq!(
        ddpg.act_deterministic(actor.online(), &flex_bool)
            .unwrap()
            .dims(),
        [2, 1]
    );
    assert_eq!(
        ddpg.act(actor.online(), &flex_bool, &mut ())
            .unwrap()
            .dims(),
        [2, 1]
    );
}

#[test]
fn ddpg_rejects_mismatched_online_target_before_mutating_models() {
    use crate::agents::Agent;
    let device = Device::flex().autodiff();
    let obs = Tensor::<2>::from_data([[1.0f32], [0.5]], &device);
    let actions = Tensor::<2>::from_data([[0.25f32], [-0.25]], &device);
    let rewards = Tensor::<2>::from_data([[1.0f32], [2.0]], &device);
    let make_step = || MultiGymStepInfo {
        observations: obs.clone(),
        rewards: rewards.clone(),
        terminated: vec![false, false],
        truncated: vec![false, false],
        infos: vec![(), ()],
        terminal_observations: vec![None, None],
    };

    // DDPG: replace actor's online half with a fresh model (different ParamIds).
    let mut actor = OnlineTarget::new(linear_model(&[0.25], &device, DType::F32));
    let mut actor_opt = SgdConfig::new().init();
    let mut critic = OnlineTarget::new(ScalarStateActionCritic::new(linear_model(
        &[0.5, 0.5],
        &device,
        DType::F32,
    )));
    let mut critic_opt = SgdConfig::new().init();
    let mut ddpg = super::ddpg::DDPGAgent::<_, BoxSpace<2>, BoxSpace<2>, Infallible, ()>::builder()
        .actor_learning_rate(0.1)
        .critic_learning_rate(0.1)
        .action_space(BoxSpace::new_with_universal_bounds(
            [1, 1],
            -1.0,
            1.0,
            &device,
        ))
        .observation_space(BoxSpace::new_with_universal_bounds(
            [1, 1],
            -2.0,
            2.0,
            &device,
        ))
        .exploration_noise(0.0)
        .replay_capacity(8)
        .batch_size(2)
        .training_start(2)
        .tau(0.05)
        .build()
        .unwrap();

    ddpg.learn_from_timesteps(
        super::ddpg::DDPGModels::builder()
            .actor(&mut actor)
            .actor_optimizer(&mut actor_opt)
            .critic(&mut critic)
            .critic_optimizer(&mut critic_opt)
            .build(),
        &obs,
        actions.clone(),
        make_step(),
    )
    .unwrap();

    *actor.online_mut() = linear_model(&[0.25], &device, DType::F32);
    let actor_before = actor
        .online()
        .valid()
        .forward(obs.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let critic_before =
        ActionValueCriticNetwork::<Tensor<2>, 2, 3>::replay_values(critic.online(), &obs, &actions)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

    let err = ddpg
        .learn_from_timesteps(
            super::ddpg::DDPGModels::builder()
                .actor(&mut actor)
                .actor_optimizer(&mut actor_opt)
                .critic(&mut critic)
                .critic_optimizer(&mut critic_opt)
                .build(),
            &obs,
            actions.clone(),
            make_step(),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        DeterministicActorCriticError::OnlineTargetError(OnlineTargetError::ParameterMismatch)
    ));

    let actor_after = actor
        .online()
        .valid()
        .forward(obs.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let critic_after =
        ActionValueCriticNetwork::<Tensor<2>, 2, 3>::replay_values(critic.online(), &obs, &actions)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

    assert_eq!(
        actor_before, actor_after,
        "DDPG actor mutated before rejection"
    );
    assert_eq!(
        critic_before, critic_after,
        "DDPG critic mutated before rejection"
    );
}
