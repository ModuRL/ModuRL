use super::*;
use super::{ddqn::DDQNAgent, dqn::DQNAgent};
use crate::sampling::tests::RNG_LOCK;
use crate::{
    gym::{Gym, ResetInfo, StepInfo, VectorizedGymError, VectorizedGymWrapper},
    objectives::bellman_targets,
    spaces::{BoxSpace, Shape},
};
use burn::{
    module::Param,
    optim::SgdConfig,
    tensor::{Float, kind::Basic},
};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

struct TestTarget;

impl QLearningTarget for TestTarget {
    fn requires_online_next_q_values() -> bool {
        false
    }

    /// Builds Float targets [batch_size, 1] from rewards and Bool termination flags [batch_size, 1] and Q values [batch_size, action_count].
    fn target_q_values(
        rewards: &Tensor<2>,
        next_terminated: &Tensor<2, Bool>,
        _online: Option<&Tensor<2>>,
        target: &Tensor<2>,
        gamma: f64,
    ) -> Tensor<2> {
        bellman_targets(
            rewards.clone(),
            next_terminated.clone(),
            target.clone().max_dim(1),
            gamma,
        )
    }
}

#[derive(Module, Debug)]
pub(super) struct TestNetwork<K: Basic = Float> {
    pub(super) values: Param<Tensor<2>>,
    #[module(skip)]
    kind: PhantomData<K>,
}

impl<const R: usize, K: Basic> Forward<Tensor<R, K>> for TestNetwork<K> {
    type Output = Tensor<2>;
    type Error = Infallible;

    /// Returns Float Q values [batch_size, 2] for native rank-R observations [batch_size, ...observation_shape].
    fn forward(&self, input: Tensor<R, K>) -> Result<Tensor<2>, Self::Error> {
        Ok(self.values.val().expand([input.dims()[0], 2]))
    }
}

impl<const R: usize, K: Basic> QNetwork<Tensor<R, K>> for TestNetwork<K>
where
    Tensor<R, K>: ObservationBatch,
    TestNetwork<K>: Module,
{
}

pub(super) fn network<K: Basic>(device: &Device, dtype: DType) -> TestNetwork<K> {
    TestNetwork {
        values: Param::from_tensor(Tensor::from_data([[0.0f64, 1.0]], (device, dtype))),
        kind: PhantomData,
    }
}

struct EpisodeEnv {
    device: Device,
    steps: usize,
    truncate: bool,
}

impl Gym for EpisodeEnv {
    type Error = Infallible;
    type ActionSpace = Discrete;
    type ObservationSpace = BoxSpace<2>;

    /// Accepts an Int scalar action [1] and returns a Float observation [1] on the environment device.
    fn step(&mut self, _action: Tensor<1, Int>) -> Result<StepInfo, Self::Error> {
        self.steps += 1;
        Ok(StepInfo {
            observation: Tensor::from_data([self.steps as f32], &self.device),
            reward: 2.0,
            terminated: self.steps == 2 && !self.truncate,
            truncated: self.steps == 2 && self.truncate,
            info: (),
        })
    }

    /// Resets to Float observations [1] on the environment device.
    fn reset(&mut self) -> Result<ResetInfo, Self::Error> {
        self.steps = 0;
        Ok(ResetInfo {
            observation: Tensor::zeros([1], &self.device),
            info: (),
        })
    }

    fn action_space(&self) -> Self::ActionSpace {
        Discrete::new(2).unwrap()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        BoxSpace::new_unbounded([1, 1], &self.device)
    }
}

#[derive(Default)]
struct GymCallCounts {
    resets: AtomicUsize,
    steps: AtomicUsize,
}

struct CountingEpisodeEnv {
    device: Device,
    calls: Arc<GymCallCounts>,
}

impl Gym for CountingEpisodeEnv {
    type Error = Infallible;
    type ActionSpace = Discrete;
    type ObservationSpace = BoxSpace<2>;

    /// Accepts an Int scalar action [1] and returns a Float observation [1] on the environment device.
    fn step(&mut self, _action: Tensor<1, Int>) -> Result<StepInfo, Self::Error> {
        self.calls.steps.fetch_add(1, Ordering::Relaxed);
        Ok(StepInfo {
            observation: Tensor::zeros([1], &self.device),
            reward: 0.0,
            terminated: false,
            truncated: false,
            info: (),
        })
    }

    fn reset(&mut self) -> Result<ResetInfo, Self::Error> {
        self.calls.resets.fetch_add(1, Ordering::Relaxed);
        Ok(ResetInfo {
            observation: Tensor::zeros([1], &self.device),
            info: (),
        })
    }

    fn action_space(&self) -> Self::ActionSpace {
        Discrete::new(2).unwrap()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        BoxSpace::new_unbounded([1, 1], &self.device)
    }
}

fn counting_envs(
    count: usize,
    device: &Device,
    calls: Arc<GymCallCounts>,
) -> VectorizedGymWrapper<CountingEpisodeEnv> {
    VectorizedGymWrapper::new(
        (0..count)
            .map(|_| CountingEpisodeEnv {
                device: device.clone(),
                calls: calls.clone(),
            })
            .collect(),
    )
    .unwrap()
}

#[derive(Default)]
struct Logger {
    updates: Vec<usize>,
    learning_rates: Vec<f64>,
    rewards: Vec<Vec<f32>>,
    episodes: Vec<QEpisodeLogEntry>,
}

impl QLearningLogger for Logger {
    fn log_update(&mut self, entry: &QLogEntry) {
        assert_eq!(entry.loss.dims(), [1]);
        assert_eq!(entry.q_values.dims()[1], 1);
        assert_eq!(entry.q_values.dims(), entry.replay_rewards.dims());
        assert_eq!(entry.loss.dtype(), entry.q_values.dtype());
        assert_eq!(entry.update_index, self.updates.len());
        self.updates.push(entry.collection_timestep);
        self.learning_rates.push(entry.learning_rate);
    }

    fn log_collection(&mut self, entry: &QCollectionLogEntry) {
        self.rewards.push(
            entry
                .collection_rewards
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
        );
        self.episodes.extend(
            entry
                .completed_episodes
                .iter()
                .map(|entry| QEpisodeLogEntry {
                    environment_index: entry.environment_index,
                    episode_return: entry.episode_return,
                    episode_length: entry.episode_length,
                    terminated: entry.terminated,
                    truncated: entry.truncated,
                    collection_timestep: entry.collection_timestep,
                }),
        );
    }
}

fn float_agent(
    device: &Device,
) -> QLearningAgent<TestNetwork, BoxSpace<2>, VectorizedGymError<Infallible>, TestTarget> {
    QLearningAgent::builder()
        .action_space(Discrete::new(2).unwrap())
        .observation_space(BoxSpace::new_unbounded([1, 1], device))
        .learning_rate(Arc::new(0.01))
        .epsilon_schedule(LinearSchedule::new(1.0, 0.0))
        .replay_capacity(8)
        .batch_size(1)
        .training_start(3)
        .update_frequency(2)
        .target_update_interval(4)
        .training_horizon(10)
        .build()
        .unwrap()
}

#[test]
fn epsilon_greedy_preserves_layout_kind_and_seeded_randomness() {
    #[derive(Module, Debug)]
    struct IdentityQNetwork;

    impl Forward<Tensor<2>> for IdentityQNetwork {
        type Output = Tensor<2>;
        type Error = Infallible;

        /// Returns rank-2 Float observations `[batch_size, action_count]` directly as Q-values.
        fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>, Self::Error> {
            Ok(input)
        }
    }

    impl QNetwork<Tensor<2>> for IdentityQNetwork {}

    #[derive(Module, Debug)]
    struct PanicForwardQNetwork;

    impl Forward<Tensor<3, Bool>> for PanicForwardQNetwork {
        type Output = Tensor<2>;
        type Error = Infallible;

        /// Panics if called on rank-3 Bool observations `[batch_size, 1, 1]`.
        fn forward(&self, _input: Tensor<3, Bool>) -> Result<Tensor<2>, Self::Error> {
            panic!("full exploration must not evaluate the model")
        }
    }

    impl QNetwork<Tensor<3, Bool>> for PanicForwardQNetwork {}

    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex();
    let observations = Tensor::<2>::from_data(
        [[0.0f32, 2.0, 1.0], [3.0, 1.0, 2.0], [0.0, 1.0, 4.0]],
        &device,
    );
    let greedy = epsilon_greedy_actions(
        &observations,
        0.0,
        &Discrete::new(3).unwrap(),
        &mut StdRng::seed_from_u64(1),
        &IdentityQNetwork,
    )
    .unwrap();
    assert_eq!(greedy.dims(), [3, 1]);
    assert_eq!(greedy.dtype(), DType::U32);
    assert_eq!(greedy.into_data().try_to_vec::<u32>().unwrap(), [1, 0, 2]);
    let input =
        Tensor::<3, Bool>::from_data(TensorData::new(vec![true; 128], [128, 1, 1]), &device);
    let sample = || {
        device.seed(2);
        epsilon_greedy_actions(
            &input,
            1.0,
            &Discrete::new(3).unwrap(),
            &mut StdRng::seed_from_u64(2),
            &PanicForwardQNetwork,
        )
        .unwrap()
    };
    assert_eq!(sample().dims(), [128, 1]);
    let first = sample().into_data().try_to_vec::<u32>().unwrap();
    assert_eq!(first, sample().into_data().try_to_vec::<u32>().unwrap());
    assert!(first.into_iter().all(|action| action < 3));
}

#[test]
fn mixed_exploration_forwards_only_greedy_native_observations() {
    #[derive(Module, Debug)]
    struct CountingIntQNetwork {
        #[module(skip)]
        forwarded: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Forward<Tensor<2, Int>> for CountingIntQNetwork {
        type Output = Tensor<2>;
        type Error = Infallible;

        /// Maps rank-2 Int observations `[batch_size, 1]` to Float Q-values `[batch_size, 2]`.
        fn forward(&self, input: Tensor<2, Int>) -> Result<Tensor<2>, Self::Error> {
            assert_eq!(input.dtype(), DType::I64);
            self.forwarded
                .store(input.dims()[0], std::sync::atomic::Ordering::Relaxed);
            let input = input.float();
            Ok(Tensor::cat(vec![input.clone(), input.neg()], 1))
        }
    }

    impl QNetwork<Tensor<2, Int>> for CountingIntQNetwork {}

    let device = Device::flex();
    let observations = Tensor::<2, Int>::from_data(
        TensorData::new((0i64..128).collect(), [128, 1]),
        (&device, DType::I64),
    );
    let forwarded = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let model = CountingIntQNetwork {
        forwarded: forwarded.clone(),
    };
    let actions = epsilon_greedy_actions(
        &observations,
        0.5,
        &Discrete::new(2).unwrap(),
        &mut StdRng::seed_from_u64(3),
        &model,
    )
    .unwrap();
    let forwarded = forwarded.load(std::sync::atomic::Ordering::Relaxed);
    assert!(forwarded > 0 && forwarded < 128);
    assert_eq!(actions.dims(), [128, 1]);
    assert!(
        actions
            .into_data()
            .try_to_vec::<u32>()
            .unwrap()
            .into_iter()
            .all(|action| action < 2)
    );
}

#[test]
fn selected_action_q_values_retains_shape_precision_and_gradient_flow() {
    let device = Device::flex().autodiff();
    let q_values =
        Tensor::<2>::from_data([[1.0f64, 5.0, 2.0], [7.0, 3.0, 4.0]], (&device, DType::F64))
            .require_grad();
    let actions = Tensor::<2, Int>::from_data([[1u32], [2]], (&device, DType::U32));
    let selected = selected_action_q_values(&q_values, &actions);
    assert_eq!(selected.dims(), [2, 1]);
    assert_eq!(selected.dtype(), DType::F64);
    assert_eq!(
        selected.clone().into_data().try_to_vec::<f64>().unwrap(),
        [5.0, 4.0]
    );
    let gradients = selected.sum().backward();
    assert_eq!(
        q_values
            .grad(&gradients)
            .unwrap()
            .into_data()
            .try_to_vec::<f64>()
            .unwrap(),
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );
}

/// Creates Float replay rows [batch_size, 1] with scalar rewards and Bool flags [batch_size, 1].
fn replay_insert(values: &[f64], device: &Device) -> QLearningInsert<Tensor<2>> {
    let count = values.len();
    QLearningInsert {
        observations: Tensor::from_data(
            TensorData::new(values.to_vec(), [count, 1]),
            (device, DType::F64),
        ),
        next_observations: Tensor::from_data(
            TensorData::new(
                values.iter().map(|value| value + 10.0).collect::<Vec<_>>(),
                [count, 1],
            ),
            (device, DType::F64),
        ),
        actions: Tensor::zeros([count, 1], (device, DType::U32)),
        rewards: Tensor::ones([count, 1], device),
        next_terminated: Tensor::from_data(TensorData::new(vec![false; count], [count, 1]), device),
        next_truncated: Tensor::from_data(TensorData::new(vec![false; count], [count, 1]), device),
    }
}

#[test]
fn replay_matches_observation_dtype_and_does_not_alias_gathered_observations() {
    let device = Device::flex();
    let mut storage =
        QLearningReplayStorage::<Tensor<2>>::new(4, Shape::Leaf(vec![1]), device.clone());
    storage
        .insert(0, replay_insert(&[1.0, 2.0], &device))
        .unwrap();
    let before = storage.gather(&[0]).unwrap();
    storage
        .insert(2, replay_insert(&[3.0, 4.0], &device))
        .unwrap();
    storage
        .insert(0, replay_insert(&[5.0, 6.0], &device))
        .unwrap();
    assert_eq!(
        before.observations.into_data().try_to_vec::<f64>().unwrap(),
        [1.0]
    );
    let batch = storage.gather(&[0, 1, 2, 3]).unwrap();
    assert_eq!(
        batch.observations.into_data().try_to_vec::<f64>().unwrap(),
        [5.0, 6.0, 15.0, 16.0]
    );
    assert_eq!(batch.actions.dims(), [4, 1]);
    assert_eq!(batch.next_terminated.dims(), [4, 1]);
    assert_eq!(batch.rewards.dims(), [4, 1]);
    let mut invalid = replay_insert(&[1.0, 2.0], &device);
    invalid.next_truncated = Tensor::zeros([2, 2], &device);
    assert!(matches!(
        storage.insert(0, invalid),
        Err(QLearningReplayError::Storage(
            ReplayStorageError::ShapeMismatch { .. }
        ))
    ));
}

#[test]
fn replay_preserves_native_integer_and_boolean_observations() {
    let device = Device::flex();
    let mut integer =
        QLearningReplayStorage::<Tensor<2, Int>>::new(4, Shape::Leaf(vec![1]), device.clone());
    let values = [u64::MAX - 1, u64::MAX - 2];
    integer
        .insert(
            0,
            QLearningInsert {
                observations: Tensor::from_data(
                    TensorData::new(values.to_vec(), [2, 1]),
                    (&device, DType::U64),
                ),
                next_observations: Tensor::from_data(
                    TensorData::new(values.to_vec(), [2, 1]),
                    (&device, DType::U64),
                ),
                actions: Tensor::zeros([2, 1], (&device, DType::U32)),
                rewards: Tensor::zeros([2, 1], &device),
                next_terminated: Tensor::from_data([[false], [true]], &device),
                next_truncated: Tensor::from_data([[false], [false]], &device),
            },
        )
        .unwrap();
    let batch = integer.gather(&[0, 1]).unwrap();
    assert_eq!(batch.observations.dtype(), DType::U64);
    assert_eq!(
        batch.observations.into_data().try_to_vec::<u64>().unwrap(),
        values
    );
    let mut boolean =
        QLearningReplayStorage::<Tensor<2, Bool>>::new(4, Shape::Leaf(vec![1]), device.clone());
    boolean
        .insert(
            0,
            QLearningInsert {
                observations: Tensor::from_data([[false], [true]], &device),
                next_observations: Tensor::from_data([[true], [false]], &device),
                actions: Tensor::zeros([2, 1], (&device, DType::U32)),
                rewards: Tensor::zeros([2, 1], &device),
                next_terminated: Tensor::from_data([[false], [false]], &device),
                next_truncated: Tensor::from_data([[true], [false]], &device),
            },
        )
        .unwrap();
    let batch = boolean.gather(&[0, 1]).unwrap();
    assert_eq!(
        batch
            .observations
            .try_into_data_as::<bool>()
            .unwrap()
            .try_to_vec::<bool>()
            .unwrap(),
        [false, true]
    );
    assert_eq!(
        batch
            .next_observations
            .try_into_data_as::<bool>()
            .unwrap()
            .try_to_vec::<bool>()
            .unwrap(),
        [true, false]
    );
}

#[derive(Clone)]
pub(super) struct ObservationFixture<const R: usize, K> {
    pub(super) _kind: PhantomData<K>,
}

impl<const R: usize, K: Basic> ObservationSpace for ObservationFixture<R, K>
where
    Tensor<R, K>: crate::observation_batch::ObservationBatch,
{
    type Batch = Tensor<R, K>;

    /// Checks native rank-R observations [batch_size, 1, ...] against size-one item axes.
    fn contains(&self, observations: &Tensor<R, K>) -> bool {
        observations.dims()[1..].iter().all(|size| *size == 1)
    }

    fn shape(&self) -> Shape {
        Shape::Leaf(vec![1; R - 1])
    }
}

#[test]
fn native_high_rank_boolean_model_trains_with_matching_replay() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut q_net = crate::agents::online_target::OnlineTarget::new(network(&device, DType::F64));
    let mut optimizer = SgdConfig::new().init();
    let mut agent = QLearningAgent::<_, _, Infallible, TestTarget>::builder()
        .action_space(Discrete::new(2).unwrap())
        .observation_space(ObservationFixture::<3, Bool> { _kind: PhantomData })
        .learning_rate(Arc::new(0.01))
        .epsilon_schedule(LinearSchedule::new(0.0, 0.0))
        .replay_capacity(8)
        .batch_size(2)
        .training_horizon(10)
        .build()
        .unwrap();
    let observations = Tensor::<3, Bool>::from_data([[[true]], [[false]]], &device);
    let actions = agent.act(q_net.online(), &observations).unwrap();
    assert_eq!(actions.dims(), [2, 1]);
    assert_eq!(actions.into_data().try_to_vec::<u32>().unwrap(), [1, 1]);
    agent
        .ensure_replay(&device)
        .add(QLearningInsert {
            observations: observations.clone(),
            next_observations: observations,
            actions: Tensor::ones([2, 1], (&device, DType::U32)),
            rewards: Tensor::full([2, 1], 2.0, (&device, DType::F64)),
            next_terminated: Tensor::from_data([[false], [false]], &device),
            next_truncated: Tensor::from_data([[false], [false]], &device),
        })
        .unwrap();
    let before = q_net.online().values.val().into_data();
    let batch = agent
        .ensure_replay(&device)
        .storage_mut()
        .gather(&[0, 1])
        .unwrap();
    assert_eq!(batch.observations.dims(), [2, 1, 1]);
    assert_eq!(
        batch
            .observations
            .try_into_data_as::<bool>()
            .unwrap()
            .try_to_vec::<bool>()
            .unwrap(),
        [true, false]
    );
    let mut models = QModels::builder()
        .network(&mut q_net)
        .optimizer(&mut optimizer)
        .build();
    agent
        .optimize(&mut models, &device, 2, &mut Logger::default())
        .unwrap();
    assert_ne!(q_net.online().values.val().into_data(), before);
    assert_eq!(q_net.target().values.val().into_data(), before);
    assert!(!q_net.target().values.val().is_require_grad());
}

#[test]
fn matching_replay_rejects_dtype_changes_without_overwriting_existing_rows() {
    let device = Device::flex();
    let mut storage =
        QLearningReplayStorage::<Tensor<2>>::new(4, Shape::Leaf(vec![1]), device.clone());
    storage
        .insert(0, replay_insert(&[1.0, 2.0], &device))
        .unwrap();
    let mut changed = replay_insert(&[3.0, 4.0], &device);
    changed.observations = changed.observations.cast(DType::F32);
    changed.next_observations = changed.next_observations.cast(DType::F32);
    assert!(matches!(
        storage.insert(0, changed),
        Err(QLearningReplayError::Storage(
            ReplayStorageError::DTypeMismatch {
                field: "observations",
                expected: DType::F64,
                actual: DType::F32,
            }
        ))
    ));
    let retained = storage.gather(&[0, 1]).unwrap();
    assert_eq!(retained.observations.dtype(), DType::F64);
    assert_eq!(
        retained
            .observations
            .into_data()
            .try_to_vec::<f64>()
            .unwrap(),
        [1.0, 2.0]
    );
}

#[test]
fn replay_preserves_reward_precision_and_rejects_reward_dtype_changes() {
    let device = Device::flex();
    let mut storage =
        QLearningReplayStorage::<Tensor<2>>::new(4, Shape::Leaf(vec![1]), device.clone());
    let mut first = replay_insert(&[1.0, 2.0], &device);
    let reward = 1.0 + f64::EPSILON;
    first.rewards = Tensor::from_data([[reward], [2.0]], (&device, DType::F64));
    storage.insert(0, first).unwrap();

    let mut changed = replay_insert(&[3.0, 4.0], &device);
    changed.rewards = changed.rewards.cast(DType::F32);
    assert!(matches!(
        storage.insert(0, changed),
        Err(QLearningReplayError::Storage(
            ReplayStorageError::DTypeMismatch {
                field: "rewards",
                expected: DType::F64,
                actual: DType::F32,
            }
        ))
    ));
    let retained = storage.gather(&[0, 1]).unwrap();
    assert_eq!(retained.rewards.dtype(), DType::F64);
    assert_eq!(
        retained.rewards.into_data().try_to_vec::<f64>().unwrap(),
        [reward, 2.0]
    );
    assert_eq!(
        retained
            .observations
            .into_data()
            .try_to_vec::<f64>()
            .unwrap(),
        [1.0, 2.0]
    );
}

#[test]
fn optimize_rejects_q_reward_dtype_mismatch() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex();
    let autodiff_device = device.clone().autodiff();
    let mut q_net =
        crate::agents::online_target::OnlineTarget::new(network(&autodiff_device, DType::F64));
    let mut optimizer = SgdConfig::new().init();
    let mut agent = float_agent(&device);
    let mut transitions = replay_insert(&[1.0, 2.0], &device);
    transitions.rewards = transitions.rewards.cast(DType::F32);
    agent.ensure_replay(&device).add(transitions).unwrap();

    let mut models = QModels::builder()
        .network(&mut q_net)
        .optimizer(&mut optimizer)
        .build();
    assert!(matches!(
        agent.optimize(&mut models, &autodiff_device, 2, &mut Logger::default()),
        Err(QAgentError::QRewardDTypeMismatch {
            q_values: DType::F64,
            reward: DType::F32,
        })
    ));
    assert_eq!(agent.optimization_steps, 0);
}

#[test]
fn caller_collected_steps_reject_length_mismatches_and_advance_epsilon() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex();
    let autodiff_device = device.clone().autodiff();
    let mut q_net =
        crate::agents::online_target::OnlineTarget::new(network(&autodiff_device, DType::F32));
    let mut optimizer = SgdConfig::new().init();
    let mut agent = float_agent(&device);
    let mut env = counting_envs(2, &device, Arc::new(GymCallCounts::default()));
    let epsilon_before = agent.current_epsilon;

    let observations = env.reset().unwrap();
    let actions = agent.act(q_net.online(), &observations).unwrap();
    let mut bad_step = env.step(actions.clone()).unwrap();
    bad_step.terminated.pop();
    assert!(
        agent
            .learn_from_timesteps(
                QModels::builder()
                    .network(&mut q_net)
                    .optimizer(&mut optimizer)
                    .build(),
                &observations,
                actions.clone(),
                bad_step,
                &mut Logger::default(),
            )
            .is_err()
    );

    let observations = env.reset().unwrap();
    let actions = agent.act(q_net.online(), &observations).unwrap();
    let step = env.step(actions.clone()).unwrap();
    agent
        .learn_from_timesteps(
            QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build(),
            &observations,
            actions,
            step,
            &mut Logger::default(),
        )
        .unwrap();
    assert!(agent.current_epsilon < epsilon_before);
}

#[test]
fn learn_preserves_schedule_replay_alignment_target_snapshots_and_episode_metrics() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex();
    let autodiff_device = device.clone().autodiff();
    let mut q_net =
        crate::agents::online_target::OnlineTarget::new(network(&autodiff_device, DType::F32));
    let mut optimizer = SgdConfig::new().init();
    let mut env = VectorizedGymWrapper::new(vec![
        EpisodeEnv {
            device: device.clone(),
            steps: 0,
            truncate: false,
        },
        EpisodeEnv {
            device: device.clone(),
            steps: 0,
            truncate: true,
        },
    ])
    .unwrap();
    let mut agent = float_agent(&device);
    agent.learning_rate = Arc::new(|progress: f64| {
        if progress < 0.4 {
            0.01
        } else if progress < 0.6 {
            0.02
        } else {
            0.03
        }
    });
    assert!(!q_net.target().values.val().is_require_grad());
    let initial_target = q_net.target().values.val().into_data();
    let mut logger = Logger::default();
    agent
        .learn(
            QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build(),
            &mut env,
            4,
            &mut logger,
        )
        .unwrap();
    assert_eq!(agent.schedule_progress.elapsed_steps(), 4);
    assert_eq!(agent.current_epsilon, 0.6);
    assert_eq!(logger.updates, [4]);
    assert_eq!(logger.learning_rates, [0.02]);
    assert_eq!(logger.rewards, [vec![2.0, 2.0], vec![2.0, 2.0]]);
    assert_eq!(logger.episodes.len(), 2);
    assert_eq!(
        (
            logger.episodes[0].episode_return,
            logger.episodes[0].episode_length,
            logger.episodes[0].collection_timestep
        ),
        (4.0, 2, 3)
    );
    assert!(logger.episodes[0].terminated);
    assert!(logger.episodes[1].truncated);
    assert!(!logger.episodes[1].terminated);
    assert_ne!(q_net.online().values.val().into_data(), initial_target);
    assert_eq!(
        q_net.online().values.val().into_data(),
        q_net.target().values.val().into_data()
    );
    let batch = agent
        .experience_replay
        .as_mut()
        .unwrap()
        .storage_mut()
        .gather(&[2, 3])
        .unwrap();
    assert_eq!(
        batch
            .next_observations
            .into_data()
            .try_to_vec::<f32>()
            .unwrap(),
        [2.0, 2.0]
    );
    assert_eq!(
        batch
            .next_terminated
            .try_into_data_as::<bool>()
            .unwrap()
            .try_to_vec::<bool>()
            .unwrap(),
        [true, false]
    );
    agent
        .learn(
            QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build(),
            &mut env,
            2,
            &mut logger,
        )
        .unwrap();
    assert_eq!(agent.schedule_progress.elapsed_steps(), 6);
    assert_eq!(logger.updates, [4, 6]);
    assert_eq!(logger.learning_rates, [0.02, 0.03]);
    assert_ne!(
        q_net.online().values.val().into_data(),
        q_net.target().values.val().into_data()
    );
    assert_eq!(agent.get_action_space().get_possible_values(), 2);
    assert_eq!(
        agent.get_observation_space().shape().as_leaf().unwrap(),
        [1]
    );
    let len = agent.experience_replay.as_ref().unwrap().len();
    let mut incompatible = VectorizedGymWrapper::from(EpisodeEnv {
        device,
        steps: 0,
        truncate: false,
    });
    assert!(matches!(
        agent.learn(
            QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build(),
            &mut incompatible,
            1,
            &mut logger,
        ),
        Err(QAgentError::ReplayStorageError(
            QLearningReplayError::Storage(ReplayStorageError::EnvironmentCountMismatch {
                expected: 2,
                actual: 1
            })
        ))
    ));
    assert_eq!(agent.experience_replay.as_ref().unwrap().len(), len);
}

#[test]
fn learn_rejects_invalid_replay_alignment_before_reset_or_step() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex();
    let autodiff_device = device.clone().autodiff();
    let mut q_net =
        crate::agents::online_target::OnlineTarget::new(network(&autodiff_device, DType::F32));
    let mut optimizer = SgdConfig::new().init();
    let calls = Arc::new(GymCallCounts::default());
    let mut env = counting_envs(3, &device, calls.clone());
    let mut agent = float_agent(&device);

    assert!(matches!(
        agent.learn(
            QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build(),
            &mut env,
            1,
            &mut Logger::default(),
        ),
        Err(QAgentError::ReplayStorageError(
            QLearningReplayError::Storage(ReplayStorageError::InvalidReplayAlignment {
                capacity: 8,
                environment_count: 3
            })
        ))
    ));
    assert_eq!(calls.resets.load(Ordering::Relaxed), 0);
    assert_eq!(calls.steps.load(Ordering::Relaxed), 0);
}

#[test]
fn learn_reuses_matching_count_and_rejects_a_new_count_before_reset() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex();
    let autodiff_device = device.clone().autodiff();
    let mut q_net =
        crate::agents::online_target::OnlineTarget::new(network(&autodiff_device, DType::F32));
    let mut optimizer = SgdConfig::new().init();
    let calls = Arc::new(GymCallCounts::default());
    let mut env = counting_envs(2, &device, calls.clone());
    let mut agent = float_agent(&device);
    let mut logger = Logger::default();

    agent
        .learn(
            QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build(),
            &mut env,
            1,
            &mut logger,
        )
        .unwrap();
    agent
        .learn(
            QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build(),
            &mut env,
            1,
            &mut logger,
        )
        .unwrap();
    assert_eq!(calls.resets.load(Ordering::Relaxed), 4);
    assert_eq!(calls.steps.load(Ordering::Relaxed), 4);

    let changed_calls = Arc::new(GymCallCounts::default());
    let mut changed_env = counting_envs(4, &device, changed_calls.clone());
    assert!(matches!(
        agent.learn(
            QModels::builder()
                .network(&mut q_net)
                .optimizer(&mut optimizer)
                .build(),
            &mut changed_env,
            1,
            &mut logger,
        ),
        Err(QAgentError::ReplayStorageError(
            QLearningReplayError::Storage(ReplayStorageError::EnvironmentCountMismatch {
                expected: 2,
                actual: 4
            })
        ))
    ));
    assert_eq!(changed_calls.resets.load(Ordering::Relaxed), 0);
    assert_eq!(changed_calls.steps.load(Ordering::Relaxed), 0);
}

#[test]
fn builder_rejects_invalid_learning_rates() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let build = |rate| {
        QLearningAgent::<TestNetwork, _, Infallible, TestTarget>::builder()
            .action_space(Discrete::new(2).unwrap())
            .observation_space(BoxSpace::new_unbounded([1, 1], &device))
            .learning_rate(Arc::new(rate))
            .training_horizon(10)
            .build()
    };
    assert!(matches!(
        build(f64::NAN),
        Err(QLearningConfigurationError::InvalidLearningRate)
    ));
}

#[test]
fn public_builders_return_configuration_errors() {
    let _guard = crate::sampling::tests::RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    macro_rules! check_builder {
        ($agent:ident) => {
            for (batch_size, rate, expected) in [
                (0, 0.01, QLearningConfigurationError::ZeroBatchSize),
                (
                    32,
                    f64::NAN,
                    QLearningConfigurationError::InvalidLearningRate,
                ),
            ] {
                let result: Result<_, QLearningConfigurationError> =
                    $agent::<TestNetwork, _, Infallible>::builder()
                        .action_space(Discrete::new(2).unwrap())
                        .observation_space(BoxSpace::new_unbounded([1, 1], &device))
                        .learning_rate(rate)
                        .batch_size(batch_size)
                        .build();
                assert_eq!(result.err().unwrap().to_string(), expected.to_string());
            }
        };
    }
    check_builder!(DQNAgent);
    check_builder!(DDQNAgent);
}

#[test]
fn checkpoint_round_trip_preserves_trained_q_predictions() {
    use crate::agents::Agent;

    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    macro_rules! check_checkpoint {
        ($agent:ident) => {{
            let build = || {
                $agent::<TestNetwork, _, VectorizedGymError<Infallible>>::builder()
                    .action_space(Discrete::new(2).unwrap())
                    .observation_space(BoxSpace::new_unbounded([1, 1], &device))
                    .learning_rate(0.01)
                    .epsilon_schedule(0.0)
                    .batch_size(2)
                    .training_start(1)
                    .update_frequency(1)
                    .build()
                    .unwrap()
            };
            let mut q_net =
                crate::agents::online_target::OnlineTarget::new(network(&device, DType::F32));
            let mut optimizer = SgdConfig::new().init();
            let mut agent = build();
            let input = Tensor::<2>::zeros([2, 1], &device);
            let initial = q_net.online().forward(input.clone()).unwrap().into_data();
            let mut env = VectorizedGymWrapper::new(vec![EpisodeEnv {
                device: device.clone().without_autodiff(),
                steps: 0,
                truncate: false,
            }])
            .unwrap();
            agent
                .learn(
                    QModels::builder()
                        .network(&mut q_net)
                        .optimizer(&mut optimizer)
                        .build(),
                    &mut env,
                    4,
                )
                .unwrap();
            let expected = q_net.online().forward(input.clone()).unwrap().into_data();
            assert_ne!(initial, expected);
            let expected_actions = agent
                .act_for_training(q_net.online(), &input, &mut ())
                .unwrap()
                .into_data();
            let path = std::env::temp_dir().join(format!(
                "modurl-{}-{}.bpk",
                stringify!($agent),
                std::process::id()
            ));
            q_net.save_file(&path).unwrap();
            let loaded_q = crate::agents::online_target::OnlineTarget::new(network::<Float>(
                &device,
                DType::F32,
            ))
            .try_load_file(&path)
            .unwrap();
            let mut loaded = build();
            assert_eq!(
                loaded_q
                    .online()
                    .forward(input.clone())
                    .unwrap()
                    .into_data(),
                expected
            );
            assert_eq!(
                loaded
                    .act_for_training(loaded_q.online(), &input, &mut ())
                    .unwrap()
                    .into_data(),
                expected_actions
            );
            std::fs::remove_file(&path).unwrap();
        }};
    }
    check_checkpoint!(DQNAgent);
    check_checkpoint!(DDQNAgent);
}

#[test]
fn accepts_valid_configuration() {
    assert!(matches!(
        QLearningConfigurationValidator::validate_configuration()
            .replay_capacity(1_000)
            .batch_size(32)
            .gamma(0.99)
            .initial_epsilon(1.0)
            .final_epsilon(0.1)
            .update_frequency(4)
            .target_update_interval(1_000)
            .training_horizon(10_000)
            .call(),
        Ok(())
    ));
}

#[test]
fn rejects_invalid_configuration_values() {
    assert!(matches!(
        QLearningConfigurationValidator::validate_configuration()
            .replay_capacity(0)
            .batch_size(32)
            .gamma(0.99)
            .initial_epsilon(1.0)
            .final_epsilon(0.1)
            .update_frequency(4)
            .target_update_interval(1_000)
            .training_horizon(10_000)
            .call(),
        Err(QLearningConfigurationError::ZeroReplayCapacity)
    ));
    assert!(matches!(
        QLearningConfigurationValidator::validate_configuration()
            .replay_capacity(1_000)
            .batch_size(0)
            .gamma(0.99)
            .initial_epsilon(1.0)
            .final_epsilon(0.1)
            .update_frequency(4)
            .target_update_interval(1_000)
            .training_horizon(10_000)
            .call(),
        Err(QLearningConfigurationError::ZeroBatchSize)
    ));
    assert!(matches!(
        QLearningConfigurationValidator::validate_configuration()
            .replay_capacity(1_000)
            .batch_size(32)
            .gamma(0.99)
            .initial_epsilon(1.0)
            .final_epsilon(0.1)
            .update_frequency(4)
            .target_update_interval(0)
            .training_horizon(10_000)
            .call(),
        Err(QLearningConfigurationError::ZeroTargetUpdateInterval)
    ));
    assert!(matches!(
        QLearningConfigurationValidator::validate_configuration()
            .replay_capacity(1_000)
            .batch_size(32)
            .gamma(0.99)
            .initial_epsilon(1.0)
            .final_epsilon(0.1)
            .update_frequency(0)
            .target_update_interval(1_000)
            .training_horizon(10_000)
            .call(),
        Err(QLearningConfigurationError::ZeroUpdateFrequency)
    ));
    assert!(matches!(
        QLearningConfigurationValidator::validate_configuration()
            .replay_capacity(31)
            .batch_size(32)
            .gamma(0.99)
            .initial_epsilon(1.0)
            .final_epsilon(0.1)
            .update_frequency(4)
            .target_update_interval(1_000)
            .training_horizon(10_000)
            .call(),
        Err(QLearningConfigurationError::ReplayCapacityBelowBatchSize)
    ));
    assert!(matches!(
        QLearningConfigurationValidator::validate_configuration()
            .replay_capacity(1_000)
            .batch_size(32)
            .gamma(1.01)
            .initial_epsilon(1.0)
            .final_epsilon(0.1)
            .update_frequency(4)
            .target_update_interval(1_000)
            .training_horizon(10_000)
            .call(),
        Err(QLearningConfigurationError::InvalidGamma)
    ));
    assert!(matches!(
        QLearningConfigurationValidator::validate_configuration()
            .replay_capacity(1_000)
            .batch_size(32)
            .gamma(0.99)
            .initial_epsilon(1.0)
            .final_epsilon(0.1)
            .update_frequency(4)
            .target_update_interval(1_000)
            .training_horizon(0)
            .call(),
        Err(QLearningConfigurationError::ZeroTrainingHorizon)
    ));
    assert!(matches!(
        validate_epsilon(1.01),
        Err(QLearningConfigurationError::InvalidEpsilon)
    ));
}

#[test]
fn dqn_and_ddqn_train_on_mixed_dtype_tuple_observations() {
    use crate::agents::Agent;
    use crate::parameter_schedule::ConstantSchedule;
    use burn::nn::{Linear, LinearConfig};

    #[derive(Clone)]
    struct IntBoxSpace<const R: usize> {
        shape: [usize; R],
    }

    impl<const R: usize> ObservationSpace for IntBoxSpace<R>
    where
        Tensor<R, Int>: ObservationBatch,
    {
        type Batch = Tensor<R, Int>;

        /// Validates integer batch `[batch_size, ...item_shape]` against the declared item axes.
        fn contains(&self, values: &Tensor<R, Int>) -> bool {
            values.dims()[1..] == self.shape[1..]
        }

        fn shape(&self) -> Shape {
            Shape::Leaf(self.shape[1..].to_vec())
        }
    }

    type TupleObsBatch = (Tensor<4, Int>, Tensor<2, Int>, Tensor<2>);
    type TupleObsSpace = (IntBoxSpace<4>, IntBoxSpace<2>, BoxSpace<2>);

    struct TupleQEnv {
        device: Device,
        steps: usize,
        truncate: bool,
    }

    impl TupleQEnv {
        fn make_obs(&self, tick: usize) -> (Tensor<3, Int>, Tensor<1, Int>, Tensor<1>) {
            let image =
                Tensor::<3, Int>::full([1, 2, 2], (tick % 200) as i64, (&self.device, DType::U8));
            let lives =
                Tensor::<1, Int>::from_data([3i64 - (tick % 3) as i64], (&self.device, DType::I64));
            let velocity = Tensor::<1>::from_data([tick as f32 * 0.25], (&self.device, DType::F32));
            (image, lives, velocity)
        }
    }

    impl Gym for TupleQEnv {
        type Error = Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = TupleObsSpace;

        /// Accepts an Int scalar action `[1]` and returns a mixed-dtype tuple observation.
        fn step(
            &mut self,
            _action: Tensor<1, Int>,
        ) -> Result<StepInfo<(), (Tensor<3, Int>, Tensor<1, Int>, Tensor<1>)>, Self::Error>
        {
            self.steps += 1;
            let done = self.steps == 3;
            Ok(StepInfo {
                observation: self.make_obs(self.steps),
                reward: 1.5,
                terminated: done && !self.truncate,
                truncated: done && self.truncate,
                info: (),
            })
        }

        fn reset(
            &mut self,
        ) -> Result<ResetInfo<(), (Tensor<3, Int>, Tensor<1, Int>, Tensor<1>)>, Self::Error>
        {
            self.steps = 0;
            Ok(ResetInfo {
                observation: self.make_obs(0),
                info: (),
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(2).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            (
                IntBoxSpace {
                    shape: [1, 1, 2, 2],
                },
                IntBoxSpace { shape: [1, 1] },
                BoxSpace::new_unbounded([1, 1], &self.device),
            )
        }
    }

    #[derive(Module, Debug)]
    struct TupleQNetwork {
        head: Linear,
    }

    impl Forward<TupleObsBatch> for TupleQNetwork {
        type Output = Tensor<2>;
        type Error = Infallible;

        fn forward(
            &self,
            (image, lives, velocity): TupleObsBatch,
        ) -> Result<Tensor<2>, Self::Error> {
            assert_eq!(image.dtype(), DType::U8);
            assert_eq!(lives.dtype(), DType::I64);
            assert_eq!(velocity.dtype(), DType::F32);
            let batch_size = image.dims()[0];
            let image_flat = image.float().reshape([batch_size, 4]) / 255.0;
            let lives_float = lives.float();
            let features = Tensor::cat(vec![image_flat, lives_float, velocity], 1);
            Ok(self.head.forward(features))
        }
    }

    impl QNetwork<TupleObsBatch> for TupleQNetwork {}

    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let env_device = device.clone().without_autodiff();
    let make_env = || {
        VectorizedGymWrapper::new(vec![
            TupleQEnv {
                device: env_device.clone(),
                steps: 0,
                truncate: false,
            },
            TupleQEnv {
                device: env_device.clone(),
                steps: 0,
                truncate: true,
            },
        ])
        .unwrap()
    };

    // DQN end-to-end training on mixed-dtype tuple observations with replay + truncation.
    let mut env = make_env();
    let mut dqn_net = crate::agents::online_target::OnlineTarget::new(TupleQNetwork {
        head: LinearConfig::new(6, 2).init(&device),
    });
    let mut dqn_opt = SgdConfig::new().init();
    let mut dqn = DQNAgent::builder()
        .action_space(Discrete::new(2).unwrap())
        .observation_space(env.observation_space())
        .learning_rate(0.05)
        .epsilon_schedule(ConstantSchedule::new(0.25))
        .replay_capacity(8)
        .batch_size(4)
        .training_start(4)
        .update_frequency(2)
        .target_update_interval(4)
        .training_horizon(10)
        .build()
        .unwrap();
    let before_dqn = dqn_net.online().head.weight.val().into_data();
    dqn.learn(
        QModels::builder()
            .network(&mut dqn_net)
            .optimizer(&mut dqn_opt)
            .build(),
        &mut env,
        10,
    )
    .unwrap();
    let after_dqn = dqn_net.online().head.weight.val().into_data();
    assert_ne!(before_dqn, after_dqn);

    // DDQN end-to-end training on mixed-dtype tuple observations with replay + truncation.
    let mut env = make_env();
    let mut ddqn_net = crate::agents::online_target::OnlineTarget::new(TupleQNetwork {
        head: LinearConfig::new(6, 2).init(&device),
    });
    let mut ddqn_opt = SgdConfig::new().init();
    let mut ddqn = DDQNAgent::builder()
        .action_space(Discrete::new(2).unwrap())
        .observation_space(env.observation_space())
        .learning_rate(0.05)
        .epsilon_schedule(ConstantSchedule::new(0.25))
        .replay_capacity(8)
        .batch_size(4)
        .training_start(4)
        .update_frequency(2)
        .target_update_interval(4)
        .training_horizon(10)
        .build()
        .unwrap();
    let before_ddqn = ddqn_net.online().head.weight.val().into_data();
    ddqn.learn(
        QModels::builder()
            .network(&mut ddqn_net)
            .optimizer(&mut ddqn_opt)
            .build(),
        &mut env,
        10,
    )
    .unwrap();
    let after_ddqn = ddqn_net.online().head.weight.val().into_data();
    assert_ne!(before_ddqn, after_ddqn);
}

#[test]
fn tuple_replay_reports_shape_tree_mismatch() {
    use crate::spaces::Shape;

    let device = Device::flex();

    // Tuple shape mismatch reports field + actual Shape trees instead of empty vectors.
    let expected_shape = Shape::Tuple(vec![Shape::Leaf(vec![2]), Shape::Leaf(vec![1])]);
    let mut storage = QLearningReplayStorage::<(Tensor<2>, Tensor<2>)>::new(
        4,
        expected_shape.clone(),
        device.clone(),
    );
    let wrong_obs = (
        Tensor::<2>::zeros([2, 3], &device),
        Tensor::<2>::zeros([2, 1], &device),
    );
    let valid_next = (
        Tensor::<2>::zeros([2, 2], &device),
        Tensor::<2>::zeros([2, 1], &device),
    );
    let insert = QLearningInsert {
        observations: wrong_obs,
        next_observations: valid_next,
        actions: Tensor::zeros([2, 1], (&device, DType::U32)),
        rewards: Tensor::zeros([2, 1], &device),
        next_terminated: Tensor::from_data([[false], [false]], &device),
        next_truncated: Tensor::from_data([[false], [false]], &device),
    };
    let expected_actual = Shape::Tuple(vec![Shape::Leaf(vec![3]), Shape::Leaf(vec![1])]);
    assert!(matches!(
        storage.insert(0, insert),
        Err(QLearningReplayError::Storage(
            ReplayStorageError::ShapeTreeMismatch {
                field: "observations",
                expected,
                actual,
            }
        )) if expected == expected_shape && actual == expected_actual
    ));
}

#[test]
fn dqn_and_ddqn_enforce_legal_action_mask_on_tuple_observations_without_flags() {
    use crate::{
        agents::Agent,
        models::MaskedLogits,
        observation_batch::LegalActionMaskedObservation,
        parameter_schedule::ConstantSchedule,
        spaces::{BoxSpace, LegalActionMaskedObservationSpace},
    };
    use burn::nn::{Linear, LinearConfig};

    type MaskedTupleBatch = (Tensor<2, Int>, Tensor<2>);
    type MaskedTupleItem =
        LegalActionMaskedObservation<(Tensor<1, Int>, Tensor<1>), Tensor<1, Bool>>;

    struct TupleLegalGym {
        device: Device,
        steps: usize,
    }

    impl TupleLegalGym {
        fn current_legal(&self) -> Vec<usize> {
            if self.steps.is_multiple_of(2) {
                vec![1]
            } else {
                vec![0, 2]
            }
        }

        fn current_mask(&self) -> Tensor<1, Bool> {
            let mut mask = [false; 3];
            for action in self.current_legal() {
                mask[action] = true;
            }
            Tensor::from_data(mask, &self.device)
        }
    }

    impl Gym for TupleLegalGym {
        type Error = Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = LegalActionMaskedObservationSpace<(Discrete, BoxSpace<2>)>;

        fn reset(&mut self) -> Result<ResetInfo<(), MaskedTupleItem>, Self::Error> {
            self.steps = 0;
            Ok(ResetInfo {
                observation: LegalActionMaskedObservation::new(
                    (
                        Tensor::from_data([0i64], (&self.device, DType::I64)),
                        Tensor::from_data([1.0f32, -1.0], (&self.device, DType::F32)),
                    ),
                    self.current_mask(),
                ),
                info: (),
            })
        }

        /// Steps with a scalar Int action `[1]` and returns a masked tuple observation with item shapes `(([1], [2]), [3])`.
        fn step(
            &mut self,
            action: Tensor<1, Int>,
        ) -> Result<StepInfo<(), MaskedTupleItem>, Self::Error> {
            let chosen = action.into_scalar::<u32>() as usize;
            let legal = self.current_legal();
            assert!(
                legal.contains(&chosen),
                "illegal action {chosen} taken when legal actions were {legal:?}"
            );
            self.steps += 1;
            Ok(StepInfo {
                observation: LegalActionMaskedObservation::new(
                    (
                        Tensor::from_data([(self.steps % 3) as i64], (&self.device, DType::I64)),
                        Tensor::from_data([self.steps as f32, 0.5], (&self.device, DType::F32)),
                    ),
                    self.current_mask(),
                ),
                reward: 1.0,
                terminated: self.steps >= 3,
                truncated: false,
                info: (),
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(3).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            LegalActionMaskedObservationSpace::new(
                (
                    Discrete::new(3).unwrap(),
                    BoxSpace::new_unbounded([1, 2], &self.device),
                ),
                3,
            )
        }
    }

    #[derive(Module, Debug)]
    struct InnerTupleNet {
        head: Linear,
    }

    impl Forward<MaskedTupleBatch> for InnerTupleNet {
        type Output = Tensor<2>;
        type Error = Infallible;

        fn forward(&self, (state, vec_obs): MaskedTupleBatch) -> Result<Tensor<2>, Self::Error> {
            assert_eq!(state.dtype(), DType::I64);
            assert_eq!(vec_obs.dtype(), DType::F32);
            let features = Tensor::cat(vec![state.float(), vec_obs], 1);
            Ok(self.head.forward(features))
        }
    }

    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let env_device = device.clone().without_autodiff();
    let make_env = || {
        VectorizedGymWrapper::new(vec![
            TupleLegalGym {
                device: env_device.clone(),
                steps: 0,
            },
            TupleLegalGym {
                device: env_device.clone(),
                steps: 0,
            },
        ])
        .unwrap()
    };

    for epsilon in [0.0, 0.5, 1.0] {
        let mut env = make_env();
        let mut dqn_net =
            crate::agents::online_target::OnlineTarget::new(MaskedLogits::new(InnerTupleNet {
                head: LinearConfig::new(3, 3).init(&device),
            }));
        let mut dqn_opt = SgdConfig::new().init();
        let mut dqn = DQNAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .learning_rate(0.05)
            .epsilon_schedule(ConstantSchedule::new(epsilon))
            .replay_capacity(8)
            .batch_size(4)
            .training_start(4)
            .update_frequency(2)
            .target_update_interval(4)
            .training_horizon(12)
            .build()
            .unwrap();
        dqn.learn(
            QModels::builder()
                .network(&mut dqn_net)
                .optimizer(&mut dqn_opt)
                .build(),
            &mut env,
            12,
        )
        .unwrap();

        let mut env = make_env();
        let mut ddqn_net =
            crate::agents::online_target::OnlineTarget::new(MaskedLogits::new(InnerTupleNet {
                head: LinearConfig::new(3, 3).init(&device),
            }));
        let mut ddqn_opt = SgdConfig::new().init();
        let mut ddqn = DDQNAgent::builder()
            .action_space(env.action_space())
            .observation_space(env.observation_space())
            .learning_rate(0.05)
            .epsilon_schedule(ConstantSchedule::new(epsilon))
            .replay_capacity(8)
            .batch_size(4)
            .training_start(4)
            .update_frequency(2)
            .target_update_interval(4)
            .training_horizon(12)
            .build()
            .unwrap();
        ddqn.learn(
            QModels::builder()
                .network(&mut ddqn_net)
                .optimizer(&mut ddqn_opt)
                .build(),
            &mut env,
            12,
        )
        .unwrap();
    }
}
