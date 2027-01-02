use super::*;
use crate::{
    agents::action_value_critic::{DiscreteVectorHeadCritic, ScalarStateActionCritic},
    distributions::{
        CategoricalDistribution, GaussianDistribution, TanhTransform, TransformedDistribution,
    },
    gym::{Gym, ResetInfo, StepInfo, VectorizedGymError, VectorizedGymWrapper},
    models::{Forward, probabilistic_model::ProbabilisticPolicyModel},
    spaces::{ActionSpace, BoxSpace, Discrete, Shape},
};
use burn::{
    module::{Module, ModuleVisitor, Param},
    optim::SgdConfig,
    tensor::{Cast, Device, Float, Int},
};
use std::convert::Infallible;

#[derive(Module, Debug)]
struct LinearModel {
    weight: Param<Tensor<2>>,
}

impl Forward<Tensor<2>> for LinearModel {
    type Output = Tensor<2>;
    type Error = Infallible;

    /// Maps Float observations `[batch_size, features]` through weights `[features, outputs]` to `[batch_size, outputs]`, retaining gradients.
    fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>, Self::Error> {
        Ok(input.matmul(self.weight.val()))
    }
}

impl<AS: ActionSpace<A>, const A: usize> SACPolicyModel<Tensor<2>, AS, A> for LinearModel {}

#[derive(Module, Debug)]
struct IntegerModel {
    weight: Param<Tensor<2>>,
}

impl Forward<Tensor<2, Int>> for IntegerModel {
    type Output = Tensor<2>;
    type Error = Infallible;

    /// Explicitly converts native I64 observations `[batch_size, 1]` to the parameter dtype and returns Float `[batch_size, 2]`.
    fn forward(&self, input: Tensor<2, Int>) -> Result<Tensor<2>, Self::Error> {
        assert_eq!(input.dtype(), DType::I64);
        Ok(input
            .float()
            .cast(self.weight.val().dtype())
            .matmul(self.weight.val()))
    }
}

impl<AS: ActionSpace<A>, const A: usize> SACPolicyModel<Tensor<2, Int>, AS, A> for IntegerModel {}

#[derive(Module, Debug)]
struct BooleanModel {
    weight: Param<Tensor<2>>,
}

impl Forward<Tensor<2, Bool>> for BooleanModel {
    type Output = Tensor<2>;
    type Error = Infallible;

    /// Explicitly converts Bool observations `[batch_size, 1]` to the parameter dtype and returns Float `[batch_size, 2]`.
    fn forward(&self, input: Tensor<2, Bool>) -> Result<Tensor<2>, Self::Error> {
        Ok(input
            .float()
            .cast(self.weight.val().dtype())
            .matmul(self.weight.val()))
    }
}

impl<AS: ActionSpace<A>, const A: usize> SACPolicyModel<Tensor<2, Bool>, AS, A> for BooleanModel {}

struct BooleanSpace;

impl ObservationSpace for BooleanSpace {
    type Batch = Tensor<2, Bool>;

    /// Checks the Bool scalar batch layout `[batch_size, 1]` without converting values.
    fn contains(&self, values: &Tensor<2, Bool>) -> bool {
        values.dims()[1] == 1
    }

    fn shape(&self) -> Shape {
        Shape::Leaf(vec![1])
    }
}

/// Creates Float parameters `[features, outputs]` with a fixed initial value on device.
fn linear_model(features: usize, outputs: usize, value: f64, device: &Device) -> LinearModel {
    LinearModel {
        weight: Param::from_tensor(Tensor::full([features, outputs], value, device)),
    }
}

/// Creates a discrete critic whose weights `[1, 2]` are `[1, 3]`, retaining F64 when requested.
fn discrete_critic(
    device: &Device,
    dtype: DType,
) -> OnlineTarget<DiscreteVectorHeadCritic<LinearModel>> {
    OnlineTarget::new(DiscreteVectorHeadCritic::new(LinearModel {
        weight: Param::from_tensor(Tensor::from_data([[1.0f64, 3.0]], (device, dtype))),
    }))
}

fn sgd() -> ModuleOptimizer {
    SgdConfig::new().init()
}

/// Reads rank-D Float tensor values as a flat F64 vector without changing the source shape or device.
fn numbers<const D: usize>(tensor: Tensor<D>) -> Vec<f64> {
    tensor
        .into_data()
        .convert::<f64>()
        .try_to_vec::<f64>()
        .unwrap()
}

/// Creates a detached optimization batch with observations/actions `[2, 1]`, Float statistics `[2, 1]`, and one terminated item.
fn categorical_batch(device: &Device, dtype: DType) -> SACOptimizationBatch<Tensor<2>, 2, Int> {
    SACOptimizationBatch {
        observations: Tensor::ones([2, 1], (device, dtype)),
        next_observations: Tensor::full([2, 1], 2.0, (device, dtype)),
        actions: Tensor::zeros([2, 1], device),
        rewards: Tensor::ones([2, 1], (device, dtype)),
        terminated: Tensor::from_data([[false], [true]], device),
        collection_policy_entropies: Tensor::zeros([2, 1], (device, dtype)),
        entropy_change_weights: Tensor::zeros([2, 1], (device, dtype)),
    }
}

struct EndingEnv {
    device: Device,
    terminated: bool,
    terminal_width: usize,
}

impl Gym for EndingEnv {
    type Error = Infallible;
    type ActionSpace = Discrete;
    type ObservationSpace = BoxSpace<2>;

    /// Accepts an Int scalar action `[1]`, returning a Float terminal vector `[terminal_width]` filled with 10 and reward 2.
    fn step(&mut self, _action: Tensor<1, Int>) -> Result<StepInfo, Self::Error> {
        Ok(StepInfo {
            observation: Tensor::full([self.terminal_width], 10.0, &self.device),
            reward: 2.0,
            terminated: self.terminated,
            truncated: !self.terminated,
            info: (),
        })
    }

    /// Returns reset Float observation `[1]` equal to 1 on the fixture CPU device.
    fn reset(&mut self) -> Result<ResetInfo, Self::Error> {
        Ok(ResetInfo {
            observation: Tensor::from_data([1.0f32], &self.device),
            info: (),
        })
    }

    fn action_space(&self) -> Discrete {
        Discrete::new(2).unwrap()
    }

    fn observation_space(&self) -> BoxSpace<2> {
        BoxSpace::new(
            Tensor::zeros([1, 1], &self.device),
            Tensor::full([1, 1], 100.0, &self.device),
        )
    }
}

#[derive(Default)]
struct RecordingLogger {
    updates: Vec<usize>,
    temperature_updates: usize,
    entropy_penalties: usize,
    collection_times: Vec<usize>,
    episodes: Vec<SACEpisodeLogEntry>,
}

impl SACLogger for RecordingLogger {
    fn log_update(&mut self, entry: &SACLogEntry) {
        self.updates.push(entry.collection_timestep);
        self.temperature_updates += usize::from(entry.alpha_loss.is_some());
        self.entropy_penalties += usize::from(entry.entropy_change_loss.is_some());
        assert!(!entry.actor_loss.is_require_grad());
        assert!(!entry.bellman_targets.is_require_grad());
        assert_eq!(entry.policy_weights.dims()[2], 1);
    }

    fn log_collection(&mut self, entry: &SACCollectionLogEntry) {
        self.collection_times.push(entry.collection_timestep);
        self.episodes
            .extend(entry.completed_episodes.iter().cloned());
    }
}

#[test]
fn alpha_and_entropy_drift_losses_preserve_reference_gradients() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let log_alpha = Tensor::from_data([0.0f64], (&device, DType::F64)).require_grad();
    let random = Tensor::from_data([[-2.0f64]], (&device, DType::F64)).require_grad();
    let gradients = sac_alpha_loss(&log_alpha, &random, 1.0).backward();
    assert_eq!(numbers(log_alpha.grad(&gradients).unwrap()), [1.0]);
    assert!(random.grad(&gradients).is_none());
    let deterministic = Tensor::from_data([[-0.25f64]], (&device, DType::F64));
    assert_eq!(
        numbers(
            log_alpha
                .grad(&sac_alpha_loss(&log_alpha, &deterministic, 1.0).backward())
                .unwrap()
        ),
        [-0.75]
    );
    let current = Tensor::from_data([[0.2f64]], (&device, DType::F64)).require_grad();
    let collection = Tensor::from_data([[0.8f64]], (&device, DType::F64)).require_grad();
    let mask = Tensor::ones([1, 1], (&device, DType::F64)).require_grad();
    let loss = sac_entropy_change_loss(&current, &collection, &mask, 0.5);
    assert!((numbers(loss.clone())[0] - 0.18).abs() < 1e-12);
    let gradients = loss.backward();
    assert!((numbers(current.grad(&gradients).unwrap())[0] + 0.6).abs() < 1e-12);
    assert!(collection.grad(&gradients).is_none());
    assert!(mask.grad(&gradients).is_none());
    assert_eq!(
        numbers(sac_entropy_change_loss(
            &current,
            &collection,
            &Tensor::zeros([1, 1], (&device, DType::F64)),
            0.5
        )),
        [0.0]
    );
}

#[test]
fn entropy_configuration_rejects_invalid_parameters() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    for alpha in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            SACEntropyConfiguration::fixed(alpha),
            Err(SACConfigurationError::InvalidAlpha)
        ));
    }
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            SACEntropyConfiguration::automatic(rate),
            Err(SACConfigurationError::InvalidLearningRate)
        ));
    }
    assert!(matches!(
        SACEntropyConfiguration::automatic_with_target_schedule(0.1, |_| f64::NAN),
        Err(SACConfigurationError::InvalidTargetEntropySchedule)
    ));
}

#[test]
fn categorical_bellman_targets_and_half_mse_preserve_f64() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let actor = LinearModel {
        weight: Param::from_tensor(Tensor::zeros([1, 2], (&device, DType::F64))),
    };
    let policy = ProbabilisticPolicyModel::new(actor, CategoricalDistribution);
    let mut critics = vec![discrete_critic(&device, DType::F64)];
    let mut critic_opts = vec![sgd()];
    let mut agent = SACAgent::<
        SACModelGroup<
            ProbabilisticPolicyModel<(
                LinearModel,
                CategoricalDistribution,
                (Tensor<2>, Tensor<2>, Tensor<2>),
            )>,
            DiscreteVectorHeadCritic<LinearModel>,
            Tensor<2>,
            Tensor<2, Int>,
            Tensor<2>,
            Tensor<3, Int>,
        >,
        _,
        _,
        Infallible,
    >::builder()
    .policy_learning_rate(0.1)
    .critic_learning_rates(vec![0.1])
    .entropy_configuration(SACEntropyConfiguration::fixed(0.5).unwrap())
    .action_space(Discrete::new(2).unwrap())
    .observation_space(BoxSpace::new(
        Tensor::zeros([1, 1], &device),
        Tensor::full([1, 1], 100.0, &device),
    ))
    .dtype(DType::F64)
    .gamma(0.9)
    .training_horizon(4)
    .build()
    .unwrap();
    let mut batch = categorical_batch(&device, DType::F64);
    let targets = agent
        .compute_bellman_targets(&policy, &critics, None, &batch)
        .unwrap();
    assert_eq!(targets.dtype(), DType::F64);
    assert!(!targets.is_require_grad());
    let values = numbers(targets);
    assert!((values[0] - (1.0 + 0.9 * (4.0 + 0.5 * 2.0f64.ln()))).abs() < 1e-12);
    assert_eq!(values[1], 1.0);
    batch.observations = Tensor::ones([2, 1], (&device, DType::F64));
    let targets = Tensor::full([2, 1], 3.0, (&device, DType::F64));
    let progress = ScheduleProgress::new(None).unwrap();
    let losses = agent
        .optimize_critics(&mut critics, &mut critic_opts, &batch, &targets, &progress)
        .unwrap();
    assert_eq!(numbers(losses[0].clone()), [2.0]);
    assert_eq!(
        numbers(
            critics[0]
                .online()
                .replay_values(&batch.observations, &batch.actions)
                .unwrap()
        ),
        [1.2; 2]
    );
    assert_eq!(
        numbers(
            critics[0]
                .target()
                .replay_values(&batch.observations, &batch.actions)
                .unwrap()
        ),
        [1.0; 2]
    );
    agent.q_value_clip = Some(0.05);
    let losses = agent
        .optimize_critics(&mut critics, &mut critic_opts, &batch, &targets, &progress)
        .unwrap();
    assert!((numbers(losses[0].clone())[0] - 1.90125).abs() < 1e-12);
    assert_eq!(
        numbers(
            critics[0]
                .online()
                .replay_values(&batch.observations, &batch.actions)
                .unwrap()
        ),
        [1.2; 2]
    );
}

#[test]
fn agent_builder_rejects_invalid_sizes_ranges_and_dtype() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    for case in 0..13 {
        let critic_lrs = if case == 10 { vec![] } else { vec![0.1] };
        let result = SACAgent::<
            SACModelGroup<
                ProbabilisticPolicyModel<(
                    LinearModel,
                    CategoricalDistribution,
                    (Tensor<2>, Tensor<2>, Tensor<2>),
                )>,
                DiscreteVectorHeadCritic<LinearModel>,
                Tensor<2>,
                Tensor<2, Int>,
                Tensor<2>,
                Tensor<3, Int>,
            >,
            _,
            _,
            Infallible,
        >::builder()
        .policy_learning_rate(if case == 5 { 0.0 } else { 0.1 })
        .critic_learning_rates(critic_lrs)
        .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
        .action_space(Discrete::new(2).unwrap())
        .observation_space(BoxSpace::new(
            Tensor::zeros([1, if case == 11 { 0 } else { 1 }], &device),
            Tensor::ones([1, if case == 11 { 0 } else { 1 }], &device),
        ))
        .replay_capacity(if case == 0 {
            0
        } else if case == 2 {
            1
        } else {
            16
        })
        .batch_size(if case == 1 { 0 } else { 2 })
        .samples(if case == 12 { 0 } else { 1 })
        .gamma(if case == 3 { f64::NAN } else { 0.99 })
        .tau(if case == 4 { 1.1 } else { 0.005 })
        .dtype(if case == 6 { DType::I64 } else { DType::F32 })
        .entropy_change_penalty(if case == 7 { -0.1 } else { 0.0 })
        .q_value_clip(if case == 8 { 0.0 } else { 0.5 })
        .training_horizon(if case == 9 { 0 } else { 4 })
        .build();
        let error = result.err().unwrap();
        assert!(matches!(
            (case, error),
            (0, SACConfigurationError::ZeroReplayCapacity)
                | (1, SACConfigurationError::ZeroBatchSize)
                | (2, SACConfigurationError::ReplayCapacityBelowBatchSize)
                | (3, SACConfigurationError::InvalidGamma)
                | (4, SACConfigurationError::InvalidTau)
                | (5, SACConfigurationError::InvalidLearningRate)
                | (6, SACConfigurationError::InvalidDType(DType::I64))
                | (7, SACConfigurationError::InvalidEntropyChangePenalty)
                | (8, SACConfigurationError::InvalidQValueClip)
                | (9, SACConfigurationError::ZeroTrainingHorizon)
                | (10, SACConfigurationError::NoCritics)
                | (11, SACConfigurationError::EmptySpace)
                | (12, SACConfigurationError::ZeroSamples)
        ));
    }
}

#[test]
fn mismatched_critic_dtype_is_rejected_before_training_arithmetic() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut critics = vec![discrete_critic(&device, DType::F64)];
    let mut critic_opts = vec![sgd()];
    let mut agent = SACAgent::<
        SACModelGroup<
            ProbabilisticPolicyModel<(
                LinearModel,
                CategoricalDistribution,
                (Tensor<2>, Tensor<2>, Tensor<2>),
            )>,
            DiscreteVectorHeadCritic<LinearModel>,
            Tensor<2>,
            Tensor<2, Int>,
            Tensor<2>,
            Tensor<3, Int>,
        >,
        _,
        _,
        Infallible,
    >::builder()
    .policy_learning_rate(0.1)
    .critic_learning_rates(vec![0.1])
    .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
    .action_space(Discrete::new(2).unwrap())
    .observation_space(BoxSpace::new(
        Tensor::zeros([1, 1], &device),
        Tensor::ones([1, 1], &device),
    ))
    .training_horizon(4)
    .build()
    .unwrap();
    let mut batch = categorical_batch(&device, DType::F32);
    // Supply native F64 observations to the F64 critic; the algorithm's statistics remain F32.
    batch.observations = batch.observations.cast(DType::F64);
    let targets = Tensor::ones([2, 1], &device);
    assert!(matches!(
        agent.optimize_critics(
            &mut critics,
            &mut critic_opts,
            &batch,
            &targets,
            &ScheduleProgress::new(None).unwrap()
        ),
        Err(SACError::DType {
            field: "critic values",
            expected: DType::F32,
            actual: DType::F64
        })
    ));
}

#[test]
fn actor_update_changes_policy_without_updating_critics_or_targets() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let actor = linear_model(1, 2, 0.0, &device);
    let mut policy = ProbabilisticPolicyModel::new(actor, CategoricalDistribution);
    let mut policy_opt = sgd();
    let critics = vec![discrete_critic(&device, DType::F32)];
    let mut agent = SACAgent::<
        SACModelGroup<
            ProbabilisticPolicyModel<(
                LinearModel,
                CategoricalDistribution,
                (Tensor<2>, Tensor<2>, Tensor<2>),
            )>,
            DiscreteVectorHeadCritic<LinearModel>,
            Tensor<2>,
            Tensor<2, Int>,
            Tensor<2>,
            Tensor<3, Int>,
        >,
        _,
        _,
        Infallible,
    >::builder()
    .policy_learning_rate(0.1)
    .critic_learning_rates(vec![0.1])
    .entropy_configuration(SACEntropyConfiguration::fixed(0.5).unwrap())
    .action_space(Discrete::new(2).unwrap())
    .observation_space(BoxSpace::new(
        Tensor::zeros([1, 1], &device),
        Tensor::full([1, 1], 100.0, &device),
    ))
    .training_horizon(4)
    .build()
    .unwrap();
    let batch = categorical_batch(&device, DType::F32);
    let before = numbers(policy.module().weight.val());
    let q_before = numbers(
        critics[0]
            .online()
            .replay_values(&batch.observations, &batch.actions)
            .unwrap(),
    );
    let update = agent
        .optimize_actor(
            &mut policy,
            &mut policy_opt,
            &critics,
            None,
            &batch,
            &ScheduleProgress::new(None).unwrap(),
        )
        .unwrap();
    assert!(!update.loss.is_require_grad());
    assert_ne!(numbers(policy.module().weight.val()), before);
    assert_eq!(
        numbers(
            critics[0]
                .online()
                .replay_values(&batch.observations, &batch.actions)
                .unwrap()
        ),
        q_before
    );
    assert_eq!(
        numbers(
            critics[0]
                .target()
                .replay_values(&batch.observations, &batch.actions)
                .unwrap()
        ),
        q_before
    );
}

#[test]
fn vector_collection_preserves_terminal_targets_warmup_schedules_and_logging() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let environment_device = Device::flex();
    let device = environment_device.clone().autodiff();
    let mut environment = VectorizedGymWrapper::new(vec![
        EndingEnv {
            device: environment_device.clone(),
            terminated: false,
            terminal_width: 1,
        },
        EndingEnv {
            device: environment_device,
            terminated: true,
            terminal_width: 1,
        },
    ])
    .unwrap();
    let actor_progress = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let temperature_progress = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let record_rate = |record: &std::sync::Arc<std::sync::Mutex<Vec<f64>>>| {
        let record = record.clone();
        move |progress: f64| {
            record.lock().unwrap().push(progress);
            0.01 * (1.0 + progress)
        }
    };
    let mut log_alpha = Param::from_tensor(Tensor::zeros([1], &device));
    let mut alpha_opt = SgdConfig::new().init();
    let entropy = SACEntropyConfiguration::automatic_with_target_schedule(
        record_rate(&temperature_progress),
        |progress| 1.0 - progress,
    )
    .unwrap();
    let mut policy =
        ProbabilisticPolicyModel::new(linear_model(1, 2, 0.0, &device), CategoricalDistribution);
    let mut policy_opt = sgd();
    let mut critics = vec![
        discrete_critic(&device, DType::F32),
        discrete_critic(&device, DType::F32),
    ];
    let mut critic_opts = vec![sgd(), sgd()];
    let mut logger = RecordingLogger::default();
    let mut agent = SACAgent::builder()
        .policy_learning_rate(record_rate(&actor_progress))
        .critic_learning_rates(vec![0.1, 0.1])
        .entropy_configuration(entropy)
        .action_space(environment.action_space())
        .observation_space(environment.observation_space())
        .replay_device(Device::cpu())
        .replay_capacity(16)
        .batch_size(2)
        .training_start(2)
        .training_horizon(4)
        .aggregation_mode(ActionValueCriticAggregationMode::Mean)
        .entropy_change_penalty(0.5)
        .q_value_clip(0.5)
        .logger(&mut logger)
        .build()
        .unwrap();
    assert!(agent.replay.is_none());
    agent
        .learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut log_alpha)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut environment,
            0,
        )
        .unwrap();
    assert!(agent.replay.is_none());
    agent
        .learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut log_alpha)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut environment,
            2,
        )
        .unwrap();
    let batch = agent.replay.as_ref().unwrap().sample().unwrap();
    assert_eq!(batch.next_observations.device(), Device::cpu());
    assert_eq!(numbers(batch.next_observations), [10.0; 2]);
    assert_eq!(numbers(batch.collection_policy_entropies), [0.0; 2]);
    assert_eq!(numbers(batch.entropy_change_weights), [0.0; 2]);
    let saved = agent.schedule_progress();
    agent.set_schedule_progress(ScheduleProgress::new(None).unwrap());
    assert_eq!(agent.schedule_progress().elapsed_steps(), 0);
    agent.set_schedule_progress(saved);
    assert_eq!(agent.schedule_progress(), saved);
    agent
        .learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut log_alpha)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut environment,
            2,
        )
        .unwrap();
    assert_eq!(agent.replay.as_ref().unwrap().len(), 4);
    let mut different_environment = VectorizedGymWrapper::from(EndingEnv {
        device: Device::flex(),
        terminated: false,
        terminal_width: 1,
    });
    assert!(matches!(
        agent.learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut log_alpha)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut different_environment,
            1,
        ),
        Err(SACError::ReplayStorageError(SACReplayError::Storage(
            ReplayStorageError::EnvironmentCountMismatch {
                expected: 2,
                actual: 1,
            }
        )))
    ));
    assert_eq!(agent.optimization_steps, 3);
    assert_eq!(agent.schedule_progress.elapsed_steps(), 4);
    assert_eq!(*actor_progress.lock().unwrap(), [0.0, 0.5, 0.75, 1.0]);
    assert_eq!(*temperature_progress.lock().unwrap(), [0.0, 0.5, 0.75, 1.0]);
    assert_eq!(logger.updates, [2, 3, 4]);
    assert_eq!(logger.temperature_updates, 3);
    assert_eq!(logger.entropy_penalties, 3);
    assert_eq!(logger.collection_times, [2, 4]);
    assert_eq!(logger.episodes.len(), 4);
    assert!(
        logger
            .episodes
            .iter()
            .all(|episode| episode.episode_return == 2.0 && episode.episode_length == 1)
    );
    assert!(logger.episodes[0].truncated);
    assert!(logger.episodes[1].terminated);
}

#[test]
fn continuous_policy_uses_reparameterized_actions_and_detached_targets() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut policy = ProbabilisticPolicyModel::new(
        linear_model(1, 2, 0.0, &device),
        TransformedDistribution::<GaussianDistribution, TanhTransform>::default(),
    );
    let mut policy_opt = sgd();
    let critics = vec![OnlineTarget::new(ScalarStateActionCritic::new(
        linear_model(2, 1, 1.0, &device),
    ))];
    let bounds = BoxSpace::new(
        Tensor::full([1, 1], -1.0, &device),
        Tensor::ones([1, 1], &device),
    );
    let mut agent = SACAgent::<
        SACModelGroup<
            ProbabilisticPolicyModel<(
                LinearModel,
                TransformedDistribution<GaussianDistribution, TanhTransform>,
                (Tensor<2>, Tensor<2>, Tensor<2>),
            )>,
            ScalarStateActionCritic<LinearModel>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<3>,
        >,
        _,
        _,
        Infallible,
    >::builder()
    .policy_learning_rate(0.01)
    .critic_learning_rates(vec![0.01])
    .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
    .action_space(bounds)
    .observation_space(BoxSpace::new(
        Tensor::zeros([1, 1], &device),
        Tensor::full([1, 1], 100.0, &device),
    ))
    .samples(4)
    .training_horizon(4)
    .build()
    .unwrap();
    let batch = SACOptimizationBatch {
        observations: Tensor::ones([2, 1], &device),
        next_observations: Tensor::ones([2, 1], &device),
        actions: Tensor::zeros([2, 1], &device),
        rewards: Tensor::ones([2, 1], &device),
        terminated: Tensor::from_data([[false], [true]], &device),
        collection_policy_entropies: Tensor::zeros([2, 1], &device),
        entropy_change_weights: Tensor::zeros([2, 1], &device),
    };
    let before = numbers(policy.module().weight.val());
    let critic_before = numbers(
        ActionValueCriticNetwork::<_, 2, 3>::replay_values(
            critics[0].online(),
            &batch.observations,
            &batch.actions,
        )
        .unwrap(),
    );
    let targets = agent
        .compute_bellman_targets(&policy, &critics, None, &batch)
        .unwrap();
    assert!(!targets.is_require_grad());
    assert_eq!(numbers(targets)[1], 1.0);
    agent
        .optimize_actor(
            &mut policy,
            &mut policy_opt,
            &critics,
            None,
            &batch,
            &ScheduleProgress::new(None).unwrap(),
        )
        .unwrap();
    assert_ne!(numbers(policy.module().weight.val()), before);
    assert_eq!(
        numbers(
            ActionValueCriticNetwork::<_, 2, 3>::replay_values(
                critics[0].online(),
                &batch.observations,
                &batch.actions,
            )
            .unwrap()
        ),
        critic_before
    );
    let actions = agent
        .act_deterministic(&policy, &batch.observations)
        .unwrap();
    assert_eq!(actions.dims(), [2, 1]);
    assert!(!actions.is_require_grad());
}

#[test]
fn malformed_terminal_observations_return_errors_before_replay_insertion() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    for terminal_width in [0, 2] {
        let mut environment = VectorizedGymWrapper::from(EndingEnv {
            device: Device::flex(),
            terminated: false,
            terminal_width,
        });
        let mut policy = ProbabilisticPolicyModel::new(
            linear_model(1, 2, 0.0, &device),
            CategoricalDistribution,
        );
        let mut policy_opt = sgd();
        let mut critics = vec![discrete_critic(&device, DType::F32)];
        let mut critic_opts = vec![sgd()];
        let mut agent = SACAgent::builder()
            .policy_learning_rate(0.1)
            .critic_learning_rates(vec![0.1])
            .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
            .action_space(environment.action_space())
            .observation_space(environment.observation_space())
            .replay_capacity(8)
            .batch_size(1)
            .training_horizon(4)
            .build()
            .unwrap();
        assert!(matches!(
            agent.learn(
                SACModels::builder()
                    .policy(&mut policy)
                    .policy_optimizer(&mut policy_opt)
                    .critics(&mut critics)
                    .critic_optimizers(&mut critic_opts)
                    .build(),
                &mut environment,
                1,
            ),
            Err(SACError::Shape {
                field: "terminal observations",
                ..
            })
        ));
        assert!(agent.replay.is_none());
        assert_eq!(agent.optimization_steps, 0);
    }
}

#[test]
fn caller_collected_steps_reject_length_mismatches_and_recover() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let env_device = Device::flex();
    let device = env_device.clone().autodiff();
    let mut env = VectorizedGymWrapper::new(vec![
        EndingEnv {
            device: env_device.clone(),
            terminated: false,
            terminal_width: 1,
        },
        EndingEnv {
            device: env_device,
            terminated: true,
            terminal_width: 1,
        },
    ])
    .unwrap();
    let mut policy =
        ProbabilisticPolicyModel::new(linear_model(1, 2, 0.0, &device), CategoricalDistribution);
    let mut policy_opt = sgd();
    let mut critics = vec![discrete_critic(&device, DType::F32)];
    let mut critic_opts = vec![sgd()];
    let mut agent = SACAgent::<_, _, _, Infallible>::builder()
        .policy_learning_rate(0.01)
        .critic_learning_rates(vec![0.1])
        .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(16)
        .batch_size(2)
        .training_start(10)
        .training_horizon(20)
        .build()
        .unwrap();

    let observations = env.reset().unwrap();
    let actions = agent
        .act_for_training(&policy, &observations, &mut ())
        .unwrap();
    let mut bad_step = env.step(actions.clone()).unwrap();
    bad_step.terminated.pop();
    assert!(
        agent
            .learn_from_timesteps(
                SACModels::builder()
                    .policy(&mut policy)
                    .policy_optimizer(&mut policy_opt)
                    .critics(&mut critics)
                    .critic_optimizers(&mut critic_opts)
                    .build(),
                &observations,
                actions,
                bad_step,
            )
            .is_err()
    );

    let observations = env.reset().unwrap();
    let actions = agent
        .act_for_training(&policy, &observations, &mut ())
        .unwrap();
    let step = env.step(actions.clone()).unwrap();
    agent
        .learn_from_timesteps(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .build(),
            &observations,
            actions,
            step,
        )
        .unwrap();
    assert_eq!(agent.schedule_progress.elapsed_steps(), 2);
}

#[test]
fn act_for_training_uses_random_warmup_actions() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let policy = ProbabilisticPolicyModel::new(
        linear_model(1, 2, 0.0, &device),
        TransformedDistribution::<GaussianDistribution, TanhTransform>::default(),
    );
    let mut agent = SACAgent::<
        SACModelGroup<
            ProbabilisticPolicyModel<(
                LinearModel,
                TransformedDistribution<GaussianDistribution, TanhTransform>,
                (Tensor<2>, Tensor<2>, Tensor<2>),
            )>,
            ScalarStateActionCritic<LinearModel>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<3>,
        >,
        _,
        _,
        Infallible,
    >::builder()
    .policy_learning_rate(0.01)
    .critic_learning_rates(vec![0.01])
    .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
    .action_space(BoxSpace::new(
        Tensor::full([1, 1], -1.0, &device),
        Tensor::ones([1, 1], &device),
    ))
    .observation_space(BoxSpace::new(
        Tensor::zeros([1, 1], &device),
        Tensor::full([1, 1], 100.0, &device),
    ))
    .training_start(100)
    .training_horizon(4)
    .build()
    .unwrap();
    let observations = Tensor::zeros([2, 1], &device);

    device.seed(153);
    let actions = agent
        .act_for_training(&policy, &observations, &mut ())
        .unwrap();
    device.seed(153);
    let sampled_actions = agent
        .action_space
        .sample_batch(
            observations.dims()[0],
            &agent
                .replay_device_state
                .resolved()
                .unwrap()
                .optimization_device(),
        )
        .unwrap();
    let expected = <DType as Cast<2, Float>>::cast(sampled_actions, agent.dtype).without_autodiff();

    assert_eq!(actions.to_data(), expected.to_data());
}

#[test]
fn act_uses_policy_during_warmup() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let policy = ProbabilisticPolicyModel::new(
        linear_model(1, 2, 0.0, &device),
        TransformedDistribution::<GaussianDistribution, TanhTransform>::default(),
    );
    let mut agent = SACAgent::<
        SACModelGroup<
            ProbabilisticPolicyModel<(
                LinearModel,
                TransformedDistribution<GaussianDistribution, TanhTransform>,
                (Tensor<2>, Tensor<2>, Tensor<2>),
            )>,
            ScalarStateActionCritic<LinearModel>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<3>,
        >,
        _,
        _,
        Infallible,
    >::builder()
    .policy_learning_rate(0.01)
    .critic_learning_rates(vec![0.01])
    .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
    .action_space(BoxSpace::new(
        Tensor::full([1, 1], -1.0, &device),
        Tensor::ones([1, 1], &device),
    ))
    .observation_space(BoxSpace::new(
        Tensor::zeros([1, 1], &device),
        Tensor::full([1, 1], 100.0, &device),
    ))
    .training_start(100)
    .training_horizon(4)
    .build()
    .unwrap();
    let observations = Tensor::zeros([2, 1], &device);

    device.seed(153);
    let actions = agent.act(&policy, &observations, &mut ()).unwrap();
    device.seed(153);
    let expected = agent.stochastic_action(&policy, &observations).unwrap();

    assert_eq!(actions.to_data(), expected.to_data());
}

#[test]
fn caller_collection_entropy_weight_is_one_after_warmup() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let environment_device = Device::flex();
    let device = environment_device.clone().autodiff();
    let mut environment = VectorizedGymWrapper::new(vec![
        EndingEnv {
            device: environment_device.clone(),
            terminated: false,
            terminal_width: 1,
        },
        EndingEnv {
            device: environment_device,
            terminated: true,
            terminal_width: 1,
        },
    ])
    .unwrap();
    let mut policy =
        ProbabilisticPolicyModel::new(linear_model(1, 2, 0.0, &device), CategoricalDistribution);
    let mut policy_opt = sgd();
    let mut critics = vec![discrete_critic(&device, DType::F32)];
    let mut critic_opts = vec![sgd()];
    let mut agent = SACAgent::<_, _, _, VectorizedGymError<Infallible>>::builder()
        .policy_learning_rate(0.01)
        .critic_learning_rates(vec![0.1])
        .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
        .action_space(environment.action_space())
        .observation_space(environment.observation_space())
        .replay_capacity(8)
        .batch_size(2)
        .training_start(0)
        .training_horizon(4)
        .entropy_change_penalty(0.5)
        .build()
        .unwrap();

    let observations = environment.reset().unwrap();
    let actions = agent
        .act_for_training(&policy, &observations, &mut ())
        .unwrap();
    let step = environment.step(actions.clone()).unwrap();
    agent
        .learn_from_timesteps(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .build(),
            &observations,
            actions,
            step,
        )
        .unwrap();

    let stored = agent.replay.as_ref().unwrap().sample().unwrap();
    assert_eq!(numbers(stored.entropy_change_weights), [1.0; 2]);
}

#[test]
fn caller_collected_training_matches_learn() {
    struct Parameters(Vec<f32>);

    impl ModuleVisitor for Parameters {
        /// Visits rank-D Float parameter values while preserving their tensor shape.
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.0
                .extend(param.val().into_data().try_to_vec::<f32>().unwrap());
        }
    }

    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let env_device = Device::flex();
    let device = env_device.clone().autodiff();
    let build_env = || {
        VectorizedGymWrapper::new(vec![EndingEnv {
            device: env_device.clone(),
            terminated: true,
            terminal_width: 1,
        }])
        .unwrap()
    };
    let build_models = || {
        (
            ProbabilisticPolicyModel::new(
                linear_model(1, 2, 0.0, &device),
                CategoricalDistribution,
            ),
            sgd(),
            vec![discrete_critic(&device, DType::F32)],
            vec![sgd()],
        )
    };
    let build_agent = |action_space: Discrete, observation_space: BoxSpace<2>| {
        SACAgent::<_, _, _, VectorizedGymError<Infallible>>::builder()
            .policy_learning_rate(0.01)
            .critic_learning_rates(vec![0.1])
            .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
            .action_space(action_space)
            .observation_space(observation_space)
            .replay_capacity(2)
            .batch_size(2)
            .training_start(0)
            .training_horizon(8)
            .build()
            .unwrap()
    };

    device.seed(153);
    let mut learned_env = build_env();
    let (mut l_policy, mut l_popt, mut l_critics, mut l_copts) = build_models();
    let mut learned_agent =
        build_agent(learned_env.action_space(), learned_env.observation_space());
    learned_agent
        .learn(
            SACModels::builder()
                .policy(&mut l_policy)
                .policy_optimizer(&mut l_popt)
                .critics(&mut l_critics)
                .critic_optimizers(&mut l_copts)
                .build(),
            &mut learned_env,
            2,
        )
        .unwrap();
    assert_eq!(learned_agent.optimization_steps, 1);
    let mut learned_parameters = Parameters(Vec::new());
    l_policy.module().visit(&mut learned_parameters);
    for critic in &l_critics {
        critic.online().visit(&mut learned_parameters);
    }

    device.seed(153);
    let mut caller_env = build_env();
    let (mut c_policy, mut c_popt, mut c_critics, mut c_copts) = build_models();
    let mut caller_agent = build_agent(caller_env.action_space(), caller_env.observation_space());
    let mut observations = caller_env.reset().unwrap();
    for _ in 0..2 {
        let actions = caller_agent
            .act_for_training(&c_policy, &observations, &mut ())
            .unwrap();
        let step = caller_env.step(actions.clone()).unwrap();
        let next_observations = step.observations.clone();
        caller_agent
            .learn_from_timesteps(
                SACModels::builder()
                    .policy(&mut c_policy)
                    .policy_optimizer(&mut c_popt)
                    .critics(&mut c_critics)
                    .critic_optimizers(&mut c_copts)
                    .build(),
                &observations,
                actions,
                step,
            )
            .unwrap();
        observations = next_observations;
    }
    assert_eq!(caller_agent.optimization_steps, 1);

    let mut caller_parameters = Parameters(Vec::new());
    c_policy.module().visit(&mut caller_parameters);
    for critic in &c_critics {
        critic.online().visit(&mut caller_parameters);
    }
    assert_eq!(learned_parameters.0, caller_parameters.0);
}

#[test]
fn integer_and_boolean_observations_reach_user_models_without_casting() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut policy = ProbabilisticPolicyModel::new(
        IntegerModel {
            weight: Param::from_tensor(Tensor::zeros([1, 2], (&device, DType::F64))),
        },
        CategoricalDistribution,
    );
    let mut policy_opt = sgd();
    let critics = vec![OnlineTarget::new(DiscreteVectorHeadCritic::new(
        IntegerModel {
            weight: Param::from_tensor(Tensor::ones([1, 2], (&device, DType::F64))),
        },
    ))];
    let mut agent = SACAgent::<
        SACModelGroup<
            ProbabilisticPolicyModel<(
                IntegerModel,
                CategoricalDistribution,
                (Tensor<2, Int>, Tensor<2>, Tensor<2>),
            )>,
            DiscreteVectorHeadCritic<IntegerModel>,
            Tensor<2, Int>,
            Tensor<2, Int>,
            Tensor<2>,
            Tensor<3, Int>,
        >,
        _,
        _,
        Infallible,
    >::builder()
    .policy_learning_rate(0.01)
    .critic_learning_rates(vec![0.01])
    .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
    .action_space(Discrete::new(2).unwrap())
    .observation_space(Discrete::new(10).unwrap())
    .dtype(DType::F64)
    .training_horizon(4)
    .build()
    .unwrap();
    let observations = Tensor::<2, Int>::from_data([[1i64], [2]], (&device, DType::I64));
    assert_eq!(
        agent.act(&policy, &observations, &mut ()).unwrap().dims(),
        [2, 1]
    );
    let batch = SACOptimizationBatch {
        observations: observations.clone(),
        next_observations: observations,
        actions: Tensor::zeros([2, 1], &device),
        rewards: Tensor::ones([2, 1], (&device, DType::F64)),
        terminated: Tensor::from_data([[false], [false]], &device),
        collection_policy_entropies: Tensor::zeros([2, 1], (&device, DType::F64)),
        entropy_change_weights: Tensor::zeros([2, 1], (&device, DType::F64)),
    };
    agent
        .optimize_actor(
            &mut policy,
            &mut policy_opt,
            &critics,
            None,
            &batch,
            &ScheduleProgress::new(None).unwrap(),
        )
        .unwrap();
    assert_eq!(
        agent
            .compute_bellman_targets(&policy, &critics, None, &batch)
            .unwrap()
            .dtype(),
        DType::F64
    );

    let policy = ProbabilisticPolicyModel::new(
        BooleanModel {
            weight: Param::from_tensor(Tensor::zeros([1, 2], &device)),
        },
        CategoricalDistribution,
    );
    let mut agent = SACAgent::<
        SACModelGroup<
            ProbabilisticPolicyModel<(
                BooleanModel,
                CategoricalDistribution,
                (Tensor<2, Bool>, Tensor<2>, Tensor<2>),
            )>,
            DiscreteVectorHeadCritic<BooleanModel>,
            Tensor<2, Bool>,
            Tensor<2, Int>,
            Tensor<2>,
            Tensor<3, Int>,
        >,
        _,
        _,
        Infallible,
    >::builder()
    .policy_learning_rate(0.01)
    .critic_learning_rates(vec![0.01])
    .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
    .action_space(Discrete::new(2).unwrap())
    .observation_space(BooleanSpace)
    .training_horizon(4)
    .build()
    .unwrap();
    assert_eq!(
        agent
            .act(
                &policy,
                &Tensor::<2, Bool>::from_data([[true], [false]], &device),
                &mut (),
            )
            .unwrap()
            .dims(),
        [2, 1]
    );
}

#[test]
fn sac_trains_on_mixed_dtype_tuple_and_masked_observations() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    type MixedObs = (Tensor<4, Int>, Tensor<2, Int>, Tensor<2>);
    type MixedItem = (Tensor<3, Int>, Tensor<1, Int>, Tensor<1>);

    struct IntSpace<const R: usize> {
        shape: Vec<usize>,
    }

    impl<const R: usize> ObservationSpace for IntSpace<R>
    where
        Tensor<R, Int>: crate::observation_batch::ObservationBatch,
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
    type MaskedMixedItem =
        crate::observation_batch::LegalActionMaskedObservation<MixedItem, Tensor<1, Bool>>;
    type MaskedMixedSpace = crate::spaces::LegalActionMaskedObservationSpace<MixedSpace>;

    struct MixedDiscreteGym {
        device: Device,
        step_count: usize,
    }

    impl MixedDiscreteGym {
        fn obs(&self) -> MaskedMixedItem {
            let value = (self.step_count as i32) + 1;
            crate::observation_batch::LegalActionMaskedObservation::new(
                (
                    Tensor::full([1, 2, 2], value, (&self.device, DType::U8)),
                    Tensor::from_data([3i64], (&self.device, DType::I64)),
                    Tensor::from_data([0.5f32, -0.25], (&self.device, DType::F32)),
                ),
                Tensor::from_data([false, true, false], &self.device),
            )
        }
    }

    impl Gym for MixedDiscreteGym {
        type Error = Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = MaskedMixedSpace;

        /// Accepts discrete action `[1]` and returns a masked mixed-dtype tuple observation.
        fn step(
            &mut self,
            action: Tensor<1, Int>,
        ) -> Result<StepInfo<(), MaskedMixedItem>, Self::Error> {
            let chosen = action
                .into_data()
                .convert::<i64>()
                .try_to_vec::<i64>()
                .unwrap()[0];
            assert_eq!(chosen, 1, "masked SAC must only pick legal action 1");
            self.step_count += 1;
            let terminated = self.step_count.is_multiple_of(3);
            Ok(StepInfo {
                observation: self.obs(),
                reward: 1.0,
                terminated,
                truncated: false,
                info: (),
            })
        }

        fn reset(&mut self) -> Result<ResetInfo<(), MaskedMixedItem>, Self::Error> {
            self.step_count = 0;
            Ok(ResetInfo {
                observation: self.obs(),
                info: (),
            })
        }

        fn action_space(&self) -> Discrete {
            Discrete::new(3).unwrap()
        }

        fn observation_space(&self) -> MaskedMixedSpace {
            crate::spaces::LegalActionMaskedObservationSpace::new(
                (
                    IntSpace {
                        shape: vec![1, 2, 2],
                    },
                    IntSpace { shape: vec![1] },
                    BoxSpace::new_unbounded([1, 2], &self.device),
                ),
                3,
            )
        }
    }

    #[derive(Module, Debug)]
    struct MixedTupleHead {
        weight: Param<Tensor<2>>,
    }

    impl Forward<MixedObs> for MixedTupleHead {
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

    let mut env = VectorizedGymWrapper::new(vec![
        MixedDiscreteGym {
            device: device.clone(),
            step_count: 0,
        },
        MixedDiscreteGym {
            device: device.clone(),
            step_count: 0,
        },
    ])
    .unwrap();

    let mut policy = ProbabilisticPolicyModel::new(
        crate::models::MaskedLogits::new(MixedTupleHead {
            weight: Param::from_tensor(Tensor::zeros([7, 3], &device)),
        }),
        CategoricalDistribution,
    );
    let mut policy_opt = sgd();
    let mut critics = vec![OnlineTarget::new(DiscreteVectorHeadCritic::new(
        crate::models::MaskedLogits::new(MixedTupleHead {
            weight: Param::from_tensor(Tensor::ones([7, 3], &device)),
        }),
    ))];
    let mut critic_opts = vec![sgd()];

    let mut agent = SACAgent::builder()
        .policy_learning_rate(0.05)
        .critic_learning_rates(vec![0.05])
        .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(16)
        .batch_size(4)
        .training_start(4)
        .training_horizon(8)
        .build()
        .unwrap();

    agent
        .learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .build(),
            &mut env,
            8,
        )
        .unwrap();
    assert!(agent.optimization_steps > 0);
}

#[test]
fn masked_sac_samples_legal_warmup_uniformly_and_rejects_all_masked_rows() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    device.seed(42);

    // Strongly biased policy logits favoring action 1 over action 2 so uniform masked warmup
    // can be distinguished from policy sampling.
    let biased_policy = ProbabilisticPolicyModel::new(
        crate::models::MaskedLogits::new(LinearModel {
            weight: Param::from_tensor(Tensor::from_data([[0.0f32, 50.0, -50.0]], &device)),
        }),
        CategoricalDistribution,
    );
    let obs_space = crate::spaces::LegalActionMaskedObservationSpace::new(
        BoxSpace::new_unbounded([1, 1], &device),
        3,
    );
    let mut agent = SACAgent::<
        SACModelGroup<
            ProbabilisticPolicyModel<(
                crate::models::MaskedLogits<LinearModel>,
                CategoricalDistribution,
                (
                    crate::observation_batch::LegalActionMaskedObservation<
                        Tensor<2>,
                        Tensor<2, Bool>,
                    >,
                    Tensor<2>,
                    Tensor<2>,
                ),
            )>,
            DiscreteVectorHeadCritic<crate::models::MaskedLogits<LinearModel>>,
            crate::observation_batch::LegalActionMaskedObservation<Tensor<2>, Tensor<2, Bool>>,
            Tensor<2, Int>,
            Tensor<2>,
            Tensor<3, Int>,
        >,
        _,
        _,
        Infallible,
    >::builder()
    .policy_learning_rate(0.05)
    .critic_learning_rates(vec![0.05])
    .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
    .action_space(Discrete::new(3).unwrap())
    .observation_space(obs_space)
    .replay_capacity(16)
    .batch_size(4)
    .training_start(1_000)
    .training_horizon(100)
    .build()
    .unwrap();

    // Warmup must sample uniformly among legal actions {1, 2} (never 0, and both 1 and 2 appear).
    let mask_rows = [[false, true, true]; 32];
    let warmup_obs = crate::observation_batch::LegalActionMaskedObservation::new(
        Tensor::<2>::ones([32, 1], &device),
        Tensor::<2, Bool>::from_data(TensorData::new(mask_rows.concat(), [32, 3]), &device),
    );
    let warmup_actions = agent
        .act_for_training(&biased_policy, &warmup_obs, &mut ())
        .unwrap()
        .into_data()
        .try_to_vec::<u32>()
        .unwrap();
    assert!(warmup_actions.iter().all(|&a| a == 1 || a == 2));
    assert!(warmup_actions.contains(&1));
    assert!(warmup_actions.contains(&2));

    // All-masked rows must be rejected during warmup, stochastic `act`, and `act_deterministic`.
    let empty_mask_obs = crate::observation_batch::LegalActionMaskedObservation::new(
        Tensor::<2>::ones([2, 1], &device),
        Tensor::<2, Bool>::from_data([[true, false, false], [false, false, false]], &device),
    );
    assert!(matches!(
        agent.act_for_training(&biased_policy, &empty_mask_obs, &mut ()),
        Err(SACError::SpaceError(SpaceError::EmptyLegalActionMask {
            row: 1
        }))
    ));
    assert!(matches!(
        agent.act(&biased_policy, &empty_mask_obs, &mut ()),
        Err(SACError::SpaceError(SpaceError::EmptyLegalActionMask {
            row: 1
        }))
    ));
    assert!(matches!(
        agent.act_deterministic(&biased_policy, &empty_mask_obs),
        Err(SACError::SpaceError(SpaceError::EmptyLegalActionMask {
            row: 1
        }))
    ));
}

#[test]
fn masked_sac_updates_stay_finite_with_entropy_coefficient_above_one() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    device.seed(11);

    type MaskedItem =
        crate::observation_batch::LegalActionMaskedObservation<Tensor<1>, Tensor<1, Bool>>;
    type MaskedSpace = crate::spaces::LegalActionMaskedObservationSpace<BoxSpace<2>>;

    struct MaskedTwoLegalGym {
        device: Device,
        steps: usize,
    }

    impl Gym for MaskedTwoLegalGym {
        type Error = Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = MaskedSpace;

        fn reset(&mut self) -> Result<ResetInfo<(), MaskedItem>, Self::Error> {
            self.steps = 0;
            Ok(ResetInfo {
                observation: crate::observation_batch::LegalActionMaskedObservation::new(
                    Tensor::from_data([1.0f32], (&self.device, DType::F32)),
                    Tensor::from_data([false, true, true], &self.device),
                ),
                info: (),
            })
        }

        /// Accepts discrete action `[1]` and returns a masked observation `[1]` with mask `[3]`.
        fn step(
            &mut self,
            action: Tensor<1, Int>,
        ) -> Result<StepInfo<(), MaskedItem>, Self::Error> {
            let chosen = action
                .into_data()
                .convert::<i64>()
                .try_to_vec::<i64>()
                .unwrap()[0];
            assert!(
                chosen == 1 || chosen == 2,
                "masked SAC must only pick legal actions 1 or 2, got {chosen}"
            );
            self.steps += 1;
            Ok(StepInfo {
                observation: crate::observation_batch::LegalActionMaskedObservation::new(
                    Tensor::from_data([1.0f32], (&self.device, DType::F32)),
                    Tensor::from_data([false, true, true], &self.device),
                ),
                reward: if chosen == 2 { 2.0 } else { 0.5 },
                terminated: self.steps.is_multiple_of(4),
                truncated: false,
                info: (),
            })
        }

        fn action_space(&self) -> Discrete {
            Discrete::new(3).unwrap()
        }

        fn observation_space(&self) -> MaskedSpace {
            crate::spaces::LegalActionMaskedObservationSpace::new(
                BoxSpace::new_unbounded([1, 1], &self.device),
                3,
            )
        }
    }

    let mut env = VectorizedGymWrapper::new(vec![
        MaskedTwoLegalGym {
            device: device.clone().without_autodiff(),
            steps: 0,
        },
        MaskedTwoLegalGym {
            device: device.clone().without_autodiff(),
            steps: 0,
        },
    ])
    .unwrap();

    // Unequal initial legal logits and critic values ensure non-zero legal policy gradients.
    let mut policy = ProbabilisticPolicyModel::new(
        crate::models::MaskedLogits::new(LinearModel {
            weight: Param::from_tensor(Tensor::from_data([[0.25f32, 0.5, -0.5]], &device)),
        }),
        CategoricalDistribution,
    );
    let mut policy_opt = sgd();
    let mut critics = vec![OnlineTarget::new(DiscreteVectorHeadCritic::new(
        crate::models::MaskedLogits::new(LinearModel {
            weight: Param::from_tensor(Tensor::from_data([[0.0f32, 0.2, 1.5]], &device)),
        }),
    ))];
    let mut critic_opts = vec![sgd()];

    #[derive(Default)]
    struct FiniteCheckLogger {
        updates: usize,
        actor_losses: Vec<f64>,
        critic_losses: Vec<f64>,
        bellman_targets: Vec<f64>,
    }

    impl SACLogger for FiniteCheckLogger {
        fn log_collection(&mut self, _entry: &SACCollectionLogEntry<()>) {}

        fn log_update(&mut self, entry: &SACLogEntry) {
            self.updates += 1;
            self.actor_losses.push(
                entry
                    .actor_loss
                    .clone()
                    .cast(DType::F64)
                    .into_scalar::<f64>(),
            );
            for loss in &entry.critic_losses {
                self.critic_losses
                    .push(loss.clone().cast(DType::F64).into_scalar::<f64>());
            }
            self.bellman_targets.extend(
                entry
                    .bellman_targets
                    .clone()
                    .cast(DType::F64)
                    .into_data()
                    .try_to_vec::<f64>()
                    .unwrap(),
            );
        }
    }

    let mut logger = FiniteCheckLogger::default();
    let mut agent = SACAgent::builder()
        .policy_learning_rate(0.1)
        .critic_learning_rates(vec![0.05])
        .entropy_configuration(SACEntropyConfiguration::fixed(2.0).unwrap())
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(16)
        .batch_size(4)
        .training_start(4)
        .training_horizon(8)
        .logger(&mut logger)
        .build()
        .unwrap();

    agent
        .learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .build(),
            &mut env,
            8,
        )
        .unwrap();
    assert!(agent.optimization_steps > 0);

    // Evaluate policy with an all-true mask on input `[1.0]` to read updated weights directly.
    let probe = crate::observation_batch::LegalActionMaskedObservation::new(
        Tensor::<2>::ones([1, 1], &device),
        Tensor::<2, Bool>::from_data([[true, true, true]], &device),
    );
    let updated_weights = policy
        .module()
        .forward(probe)
        .unwrap()
        .cast(DType::F64)
        .into_data()
        .try_to_vec::<f64>()
        .unwrap();

    assert!(logger.updates > 0);
    assert!(
        logger.actor_losses.iter().all(|v| v.is_finite()),
        "actor losses must be finite, got {:?}",
        logger.actor_losses
    );
    assert!(
        logger.critic_losses.iter().all(|v| v.is_finite()),
        "critic losses must be finite, got {:?}",
        logger.critic_losses
    );
    assert!(
        logger.bellman_targets.iter().all(|v| v.is_finite()),
        "bellman targets must be finite, got {:?}",
        logger.bellman_targets
    );
    assert!(
        updated_weights.iter().all(|w| w.is_finite()),
        "policy weights must be finite, got {updated_weights:?}"
    );
    assert!(
        (updated_weights[0] - 0.25).abs() < 1e-6,
        "illegal action weight must receive zero gradient, got {updated_weights:?}"
    );
    assert!(
        (updated_weights[1] - 0.5).abs() > 1e-6 && (updated_weights[2] + 0.5).abs() > 1e-6,
        "legal action weights must receive gradients, got {updated_weights:?}"
    );
}

#[test]
fn masked_sac_default_target_entropy_uses_per_row_legal_action_counts() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    device.seed(23);

    let obs_space = crate::spaces::LegalActionMaskedObservationSpace::new(
        BoxSpace::new_unbounded([1, 1], &device),
        3,
    );
    let make_agent = |target_entropy: Option<f64>| {
        let entropy_config = match target_entropy {
            Some(target) => {
                SACEntropyConfiguration::automatic_with_target_schedule(0.5, target).unwrap()
            }
            None => SACEntropyConfiguration::automatic(0.5).unwrap(),
        };
        SACAgent::<
            SACModelGroup<
                ProbabilisticPolicyModel<(
                    crate::models::MaskedLogits<LinearModel>,
                    CategoricalDistribution,
                    (
                        crate::observation_batch::LegalActionMaskedObservation<
                            Tensor<2>,
                            Tensor<2, Bool>,
                        >,
                        Tensor<2>,
                        Tensor<2>,
                    ),
                )>,
                DiscreteVectorHeadCritic<crate::models::MaskedLogits<LinearModel>>,
                crate::observation_batch::LegalActionMaskedObservation<Tensor<2>, Tensor<2, Bool>>,
                Tensor<2, Int>,
                Tensor<2>,
                Tensor<3, Int>,
            >,
            _,
            _,
            Infallible,
        >::builder()
        .policy_learning_rate(0.05)
        .critic_learning_rates(vec![0.05])
        .entropy_configuration(entropy_config)
        .action_space(Discrete::new(3).unwrap())
        .observation_space(obs_space.clone())
        .replay_capacity(16)
        .batch_size(2)
        .training_start(2)
        .training_horizon(8)
        .build()
        .unwrap()
    };

    let policy = ProbabilisticPolicyModel::new(
        crate::models::MaskedLogits::new(LinearModel {
            weight: Param::from_tensor(Tensor::from_data([[0.0f32, 0.0, 0.0]], &device)),
        }),
        CategoricalDistribution,
    );

    // Case 1: every row has exactly one legal action -> default target entropy is 0, so alpha stays at 1.0.
    let mut single_legal_agent = make_agent(None);
    let mut single_log_alpha = Param::from_tensor(Tensor::zeros([1], &device)).train();
    let mut single_alpha_opt = SgdConfig::new().init();
    let single_obs = crate::observation_batch::LegalActionMaskedObservation::new(
        Tensor::<2>::ones([2, 1], &device),
        Tensor::<2, Bool>::from_data([[false, true, false], [false, true, false]], &device),
    );
    let zero_logs = Tensor::<3>::zeros([2, 3, 1], &device);
    let single_weights = Tensor::<3>::from_data([[[0.0f32], [1.0], [0.0]]; 2], &device);
    let progress = ScheduleProgress::new(Some(1)).unwrap();
    let update = single_legal_agent
        .optimize_temperature(
            &policy,
            Some(&mut single_log_alpha),
            Some(&mut single_alpha_opt),
            &single_obs,
            &zero_logs,
            &single_weights,
            &progress,
        )
        .unwrap();
    assert!(
        update.target_entropy.unwrap().abs() < 1e-6,
        "expected target entropy 0.0 for single legal action, got {:?}",
        update.target_entropy
    );
    let alpha_after = single_legal_agent
        .entropy_configuration
        .alpha_tensor(Some(&single_log_alpha), &zero_logs)
        .unwrap()
        .cast(DType::F64)
        .into_scalar::<f64>();
    assert!(
        (alpha_after - 1.0).abs() < 1e-6,
        "alpha should not rise when every state has 1 legal action, got {alpha_after}"
    );

    // Case 2: batch with different legal-action counts (1 legal vs 3 legal) averages per-row targets.
    let mut mixed_agent = make_agent(None);
    let mut mixed_log_alpha = Param::from_tensor(Tensor::zeros([1], &device)).train();
    let mut mixed_alpha_opt = SgdConfig::new().init();
    let mixed_obs = crate::observation_batch::LegalActionMaskedObservation::new(
        Tensor::<2>::ones([2, 1], &device),
        Tensor::<2, Bool>::from_data([[false, true, false], [true, true, true]], &device),
    );
    let mixed_update = mixed_agent
        .optimize_temperature(
            &policy,
            Some(&mut mixed_log_alpha),
            Some(&mut mixed_alpha_opt),
            &mixed_obs,
            &zero_logs,
            &single_weights,
            &progress,
        )
        .unwrap();
    let expected_mixed = 0.5 * (0.98 * 1.0_f64.ln() + 0.98 * 3.0_f64.ln());
    assert!(
        (mixed_update.target_entropy.unwrap() - expected_mixed).abs() < 1e-6,
        "expected mixed target entropy {expected_mixed}, got {:?}",
        mixed_update.target_entropy
    );

    // Case 3: explicit target entropy schedule still takes precedence over the masked default.
    let mut explicit_agent = make_agent(Some(0.42));
    let mut explicit_log_alpha = Param::from_tensor(Tensor::zeros([1], &device)).train();
    let mut explicit_alpha_opt = SgdConfig::new().init();
    let explicit_update = explicit_agent
        .optimize_temperature(
            &policy,
            Some(&mut explicit_log_alpha),
            Some(&mut explicit_alpha_opt),
            &mixed_obs,
            &zero_logs,
            &single_weights,
            &progress,
        )
        .unwrap();
    assert!((explicit_update.target_entropy.unwrap() - 0.42).abs() < 1e-6);
}

#[test]
fn sac_validates_borrowed_log_alpha_and_alpha_optimizer() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut env = VectorizedGymWrapper::from(EndingEnv {
        device: Device::flex(),
        terminated: false,
        terminal_width: 1,
    });
    let mut policy =
        ProbabilisticPolicyModel::new(linear_model(1, 2, 0.0, &device), CategoricalDistribution);
    let mut policy_opt = sgd();
    let mut critics = vec![discrete_critic(&device, DType::F32)];
    let mut critic_opts = vec![sgd()];

    let mut auto_agent = SACAgent::builder()
        .policy_learning_rate(0.1)
        .critic_learning_rates(vec![0.1])
        .entropy_configuration(SACEntropyConfiguration::automatic(0.1).unwrap())
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(16)
        .batch_size(2)
        .training_start(2)
        .build()
        .unwrap();

    // Missing log_alpha / alpha_optimizer under automatic entropy
    assert!(matches!(
        auto_agent.learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .build(),
            &mut env,
            1,
        ),
        Err(SACError::MissingAlphaModels)
    ));

    // Invalid log_alpha shape
    let mut bad_shape = Param::from_tensor(Tensor::zeros([2], &device));
    let mut alpha_opt = sgd();
    assert!(matches!(
        auto_agent.learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut bad_shape)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut env,
            1,
        ),
        Err(SACError::ConfigurationError(
            SACConfigurationError::InvalidLogAlphaShape
        ))
    ));

    // Invalid log_alpha dtype
    let mut bad_dtype = Param::from_tensor(Tensor::zeros([1], (&device, DType::F64)));
    assert!(matches!(
        auto_agent.learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut bad_dtype)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut env,
            1,
        ),
        Err(SACError::ConfigurationError(
            SACConfigurationError::LogAlphaDType {
                expected: DType::F32,
                actual: DType::F64,
            }
        ))
    ));

    // Non-finite log_alpha
    let mut nan_alpha = Param::from_tensor(Tensor::full([1], f64::NAN, &device));
    assert!(matches!(
        auto_agent.learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut nan_alpha)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut env,
            1,
        ),
        Err(SACError::ConfigurationError(
            SACConfigurationError::InvalidLogAlpha
        ))
    ));

    // Fixed entropy rejects unexpected log_alpha / alpha_optimizer
    let mut fixed_agent = SACAgent::builder()
        .policy_learning_rate(0.1)
        .critic_learning_rates(vec![0.1])
        .entropy_configuration(SACEntropyConfiguration::fixed(0.2).unwrap())
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(16)
        .batch_size(2)
        .training_start(2)
        .build()
        .unwrap();
    let mut ok_alpha = Param::from_tensor(Tensor::zeros([1], &device));
    assert!(matches!(
        fixed_agent.learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut ok_alpha)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut env,
            1,
        ),
        Err(SACError::UnexpectedAlphaModels)
    ));
}

#[test]
fn sac_rejects_mismatched_online_target_before_mutating_models() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut env = VectorizedGymWrapper::from(EndingEnv {
        device: Device::flex(),
        terminated: false,
        terminal_width: 1,
    });
    let mut policy =
        ProbabilisticPolicyModel::new(linear_model(1, 2, 0.2, &device), CategoricalDistribution);
    let mut policy_opt = sgd();
    let mut critics = vec![
        discrete_critic(&device, DType::F32),
        discrete_critic(&device, DType::F32),
    ];
    let mut critic_opts = vec![sgd(), sgd()];
    let mut log_alpha = Param::from_tensor(Tensor::zeros([1], &device));
    let mut alpha_opt = sgd();

    let mut agent = SACAgent::builder()
        .policy_learning_rate(0.1)
        .critic_learning_rates(vec![0.1, 0.1])
        .entropy_configuration(SACEntropyConfiguration::automatic(0.1).unwrap())
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(16)
        .batch_size(2)
        .training_start(2)
        .tau(0.05)
        .build()
        .unwrap();

    // Warm up replay so the next learn call runs an optimization step.
    agent
        .learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut log_alpha)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut env,
            2,
        )
        .unwrap();

    // Replace only the online critic with a fresh model (different ParamIds).
    *critics[0].online_mut() = discrete_critic(&device, DType::F32).into_parts().0;

    let obs_probe = Tensor::<2>::from_data([[0.5f32]], &device);
    let action_probe = Tensor::<2, Int>::zeros([1, 1], &device);
    let policy_before = policy
        .module()
        .valid()
        .forward(obs_probe.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let critic0_before = critics[0]
        .online()
        .replay_values(&obs_probe, &action_probe)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let critic1_before = critics[1]
        .online()
        .replay_values(&obs_probe, &action_probe)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let log_alpha_before = log_alpha.val().into_data().try_to_vec::<f32>().unwrap();

    let err = agent
        .learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_opt)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_opts)
                .log_alpha(&mut log_alpha)
                .alpha_optimizer(&mut alpha_opt)
                .build(),
            &mut env,
            2,
        )
        .unwrap_err();
    assert!(matches!(
        err,
        SACError::OnlineTargetError(OnlineTargetError::ParameterMismatch)
    ));

    let policy_after = policy
        .module()
        .valid()
        .forward(obs_probe.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let critic0_after = critics[0]
        .online()
        .replay_values(&obs_probe, &action_probe)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let critic1_after = critics[1]
        .online()
        .replay_values(&obs_probe, &action_probe)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let log_alpha_after = log_alpha.val().into_data().try_to_vec::<f32>().unwrap();

    assert_eq!(
        policy_before, policy_after,
        "policy was mutated before rejection"
    );
    assert_eq!(
        critic0_before, critic0_after,
        "critic[0] was mutated before rejection"
    );
    assert_eq!(
        critic1_before, critic1_after,
        "critic[1] was mutated before rejection"
    );
    assert_eq!(
        log_alpha_before, log_alpha_after,
        "log_alpha was mutated before rejection"
    );
}

#[test]
fn sac_log_alpha_param_saves_and_loads_as_burn_module() {
    let device = Device::flex().autodiff();
    let log_alpha = Param::from_tensor(Tensor::<1>::from_data([-1.25f32], (&device, DType::F32)));
    let path =
        std::env::temp_dir().join(format!("modurl_sac_log_alpha_{}.bpk", std::process::id()));
    log_alpha.save_file(&path).unwrap();

    let restored = Param::from_tensor(Tensor::<1>::zeros([1], (&device, DType::F32)))
        .try_load_file(&path)
        .unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(
        restored.val().into_data().try_to_vec::<f32>().unwrap(),
        vec![-1.25]
    );
}
