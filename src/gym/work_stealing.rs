use super::{
    Gym, MultiGym, MultiGymStepInfo, ObservationItem, PerfectStateGym, PerfectStateMultiGym,
    VectorizedGymError,
};
use crate::observation_batch::ObservationBatch;
use crate::spaces::{ActionSpace, ObservationSpace};
use crate::tensor_rank::{NextRank, PrevRank};
use burn::tensor::{DType, Slice, Tensor, TensorData, kind::Basic};
use rayon::prelude::*;
use std::marker::PhantomData;

/// Steps independent `Send` environments on a persistent work-stealing thread pool while preserving environment order.
/// Scalars use `[1]` individually and `[num_envs, 1]` when batched.
/// Ended environments reset immediately. Saved terminal observations remain available for transition targets.
/// Reset after an error because other environments may already have advanced.
pub struct WorkStealingVectorizedGymWrapper<G, I = (), const BA: usize = 2> {
    envs: Vec<G>,
    pool: rayon::ThreadPool,
    _info: PhantomData<fn() -> I>,
}

impl<G, I, const BA: usize> WorkStealingVectorizedGymWrapper<G, I, BA>
where
    G: Gym<I, BA> + Send,
{
    /// Builds a persistent work-stealing pool sized to available parallelism, capped at `envs.len()`.
    pub fn new(envs: Vec<G>) -> Result<Self, VectorizedGymError<G::Error>> {
        if envs.is_empty() {
            return Err(VectorizedGymError::Empty);
        }
        let default_threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(envs.len());
        Self::with_num_threads(envs, default_threads)
    }

    /// Builds a persistent work-stealing pool with `num_threads` worker threads.
    pub fn with_num_threads(
        envs: Vec<G>,
        num_threads: usize,
    ) -> Result<Self, VectorizedGymError<G::Error>> {
        if envs.is_empty() {
            return Err(VectorizedGymError::Empty);
        }
        if num_threads == 0 {
            return Err(VectorizedGymError::InvalidThreadCount);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()?;
        Ok(Self {
            envs,
            pool,
            _info: PhantomData,
        })
    }

    pub fn envs(&self) -> &[G] {
        &self.envs
    }

    pub fn envs_mut(&mut self) -> &mut [G] {
        &mut self.envs
    }

    pub fn into_envs(self) -> Vec<G> {
        self.envs
    }

    pub fn num_threads(&self) -> usize {
        self.pool.current_num_threads()
    }
}

impl<G, I, const A: usize, const BA: usize, AK: Basic> MultiGym<I, BA>
    for WorkStealingVectorizedGymWrapper<G, I, BA>
where
    G: Gym<I, BA> + Send,
    I: Send,
    G::Error: Send,
    G::ActionSpace: ActionSpace<BA, Kind = AK, Item = Tensor<A, AK>>,
    ObservationItem<G::ObservationSpace>: Send,
    Tensor<BA, AK>: PrevRank<Prev = Tensor<A, AK>>,
    Tensor<A, AK>: NextRank<Next = Tensor<BA, AK>> + Send,
{
    type Error = VectorizedGymError<G::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Removes the batch axis from rank-`BA` actions `[num_envs, ...action_shape]` and steps environments concurrently across the work-stealing pool.
    /// Stacks unbatched observations into [`ObservationSpace::Batch`] and produces F32 rewards `[num_envs, 1]` on the observation device.
    /// Requires `BA = A + 1`, including scalar values.
    /// Rejects an action-row count mismatch before any environment advances.
    fn step(
        &mut self,
        action: Tensor<BA, AK>,
    ) -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, Self::Error>
    {
        let count = self.envs.len();
        let action_count = action.dims()[0];
        if action_count != count {
            return Err(VectorizedGymError::InvalidActionBatch {
                expected: count,
                actual: action_count,
            });
        }

        let actions: Vec<Tensor<A, AK>> = (0..count)
            .map(|index| {
                action
                    .clone()
                    .slice([Slice::from(index..index + 1)])
                    .squeeze_dim::<A>(0)
            })
            .collect();

        let results: Vec<Result<_, G::Error>> = self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .zip(actions.into_par_iter())
                .map(|(env, action)| {
                    let mut step = env.step(action)?;
                    let ended = step.terminated || step.truncated;
                    let terminal_observation = ended.then(|| step.observation.clone());
                    if ended {
                        step.observation = env.reset()?.observation;
                    }
                    Ok((step, terminal_observation))
                })
                .collect()
        });

        let mut observations = Vec::with_capacity(count);
        let mut rewards = Vec::with_capacity(count);
        let mut infos = Vec::with_capacity(count);
        let mut terminated = Vec::with_capacity(count);
        let mut truncated = Vec::with_capacity(count);
        let mut terminal_observations = Vec::with_capacity(count);
        for result in results {
            let (step, terminal_observation) = result.map_err(VectorizedGymError::Single)?;
            observations.push(step.observation);
            rewards.push(step.reward);
            infos.push(step.info);
            terminated.push(step.terminated);
            truncated.push(step.truncated);
            terminal_observations.push(terminal_observation);
        }

        let observations: <G::ObservationSpace as ObservationSpace>::Batch =
            ObservationBatch::stack(observations)?;
        let reward_device = observations.device();
        let rewards = Tensor::from_data(
            TensorData::new(rewards, [count, 1]),
            (&reward_device, DType::F32),
        );
        Ok(MultiGymStepInfo {
            observations,
            rewards,
            infos,
            terminated,
            truncated,
            terminal_observations,
        })
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.envs[0].action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.envs[0].observation_space()
    }

    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Resets environments concurrently across the work-stealing pool and stacks observations into [`ObservationSpace::Batch`].
    /// Observation kind, dtype, device, and item dimensions must match across environments. Gradients are preserved.
    fn reset(&mut self) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        let results: Vec<Result<_, G::Error>> = self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .map(|env| Ok(env.reset()?.observation))
                .collect()
        });
        let observations: Vec<_> = results
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .map_err(VectorizedGymError::Single)?;
        Ok(ObservationBatch::stack(observations)?)
    }
}

/// A slot saved after an episode ended holds the auto-reset state, because ended environments reset inside `step`.
impl<G, I, const A: usize, const BA: usize, AK: Basic> PerfectStateMultiGym<I, BA>
    for WorkStealingVectorizedGymWrapper<G, I, BA>
where
    G: PerfectStateGym<I, BA> + Send,
    I: Send,
    G::Error: Send,
    G::ActionSpace: ActionSpace<BA, Kind = AK, Item = Tensor<A, AK>>,
    ObservationItem<G::ObservationSpace>: Send,
    Tensor<BA, AK>: PrevRank<Prev = Tensor<A, AK>>,
    Tensor<A, AK>: NextRank<Next = Tensor<BA, AK>> + Send,
{
    type State = G::State;

    fn save_state(&self, slot: usize) -> Result<Self::State, Self::Error> {
        let num_envs = self.envs.len();
        let env = self
            .envs
            .get(slot)
            .ok_or(VectorizedGymError::InvalidSlot { slot, num_envs })?;
        env.save_state().map_err(VectorizedGymError::Single)
    }

    fn set_state(&mut self, slot: usize, state: &Self::State) -> Result<(), Self::Error> {
        let num_envs = self.envs.len();
        let env = self
            .envs
            .get_mut(slot)
            .ok_or(VectorizedGymError::InvalidSlot { slot, num_envs })?;
        env.set_state(state).map_err(VectorizedGymError::Single)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ResetInfo, StepInfo, test_support::*};
    use super::*;
    use crate::spaces::{BoxSpace, Discrete};
    use burn::tensor::{DType, Device, Int};
    use std::sync::{Arc, Barrier};

    #[test]
    fn rejects_empty_envs_and_zero_threads() {
        assert!(matches!(
            WorkStealingVectorizedGymWrapper::<CounterEnv, TestInfo>::new(vec![]),
            Err(VectorizedGymError::Empty)
        ));
        assert!(matches!(
            WorkStealingVectorizedGymWrapper::<CounterEnv, TestInfo>::with_num_threads(vec![], 2),
            Err(VectorizedGymError::Empty)
        ));
        assert!(matches!(
            WorkStealingVectorizedGymWrapper::with_num_threads(vec![CounterEnv::new(0)], 0),
            Err(VectorizedGymError::InvalidThreadCount)
        ));
    }

    #[test]
    fn steps_and_resets_preserve_order_and_terminal_observations() {
        let device = Device::flex();
        let envs: Vec<_> = (0..8).map(CounterEnv::new).collect();
        let mut wrapper = WorkStealingVectorizedGymWrapper::with_num_threads(envs, 2).unwrap();
        assert_eq!(wrapper.num_envs(), 8);
        assert_eq!(wrapper.num_threads(), 2);

        let reset = wrapper.reset().unwrap();
        assert_eq!(reset.dims(), [8, 2]);
        assert_eq!(reset.dtype(), DType::F64);
        assert_eq!(
            reset.into_data().try_to_vec::<f64>().unwrap(),
            vec![
                0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 6.0, 0.0, 7.0, 0.0
            ]
        );

        let actions = Tensor::<2, Int>::from_data(
            [[1], [2], [3], [4], [5], [6], [7], [8]],
            (&device, DType::I32),
        );
        let step1 = wrapper.step(actions.clone()).unwrap();
        assert_eq!(step1.observations.dims(), [8, 2]);
        assert_eq!(step1.rewards.dims(), [8, 1]);
        assert_eq!(
            step1.rewards.into_data().try_to_vec::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
        assert!(step1.terminated.iter().all(|&flag| !flag));
        assert!(step1.truncated.iter().all(|&flag| !flag));
        assert!(step1.terminal_observations.iter().all(Option::is_none));
        for (id, info) in step1.infos.iter().enumerate() {
            assert_eq!(
                *info,
                TestInfo {
                    id,
                    step: 1,
                    action: (id + 1) as i32,
                }
            );
        }

        let step2 = wrapper.step(actions).unwrap();
        for id in 0..8 {
            assert_eq!(step2.terminated[id], id % 2 == 0);
            assert_eq!(step2.truncated[id], id % 2 == 1);
            let terminal = step2.terminal_observations[id]
                .as_ref()
                .unwrap()
                .clone()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap();
            assert_eq!(terminal, vec![id as f64, 2.0]);
        }
        // Auto-reset puts step 0 observations in `step2.observations`, while transition targets use terminal observations.
        assert_eq!(
            step2
                .observations
                .clone()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![
                0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0, 5.0, 0.0, 6.0, 0.0, 7.0, 0.0
            ]
        );
        assert_eq!(
            step2
                .transition_next_observations()
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![
                0.0, 2.0, 1.0, 2.0, 2.0, 2.0, 3.0, 2.0, 4.0, 2.0, 5.0, 2.0, 6.0, 2.0, 7.0, 2.0
            ]
        );
    }

    #[test]
    fn invalid_action_batch_does_not_advance_environments() {
        let device = Device::flex();
        let mut wrapper = WorkStealingVectorizedGymWrapper::with_num_threads(
            vec![CounterEnv::new(0), CounterEnv::new(1)],
            2,
        )
        .unwrap();

        for actual in [1, 3] {
            assert!(matches!(
                wrapper.step(Tensor::<2, Int>::zeros([actual, 1], &device)),
                Err(VectorizedGymError::InvalidActionBatch {
                    expected: 2,
                    actual: count,
                }) if count == actual
            ));
        }

        let step = wrapper
            .step(Tensor::<2, Int>::zeros([2, 1], &device))
            .unwrap();
        assert!(step.infos.iter().all(|info| info.step == 1));
    }

    #[test]
    fn batch_and_single_errors_are_recoverable() {
        let device = Device::flex();
        for observation in mismatched_observations() {
            let mut wrapper = WorkStealingVectorizedGymWrapper::with_num_threads(
                vec![
                    ObservationEnv {
                        observation: Tensor::zeros([2], &device),
                    },
                    ObservationEnv { observation },
                ],
                2,
            )
            .unwrap();
            assert!(matches!(
                wrapper.reset(),
                Err(VectorizedGymError::ObservationBatch(_))
            ));
            assert!(matches!(
                wrapper.step(Tensor::<2, Int>::zeros([2, 1], &device)),
                Err(VectorizedGymError::ObservationBatch(_))
            ));
        }

        let mut env1 = CounterEnv::new(1);
        env1.fail_next = true;
        let mut wrapper =
            WorkStealingVectorizedGymWrapper::with_num_threads(vec![CounterEnv::new(0), env1], 2)
                .unwrap();
        assert!(matches!(
            wrapper.step(Tensor::<2, Int>::zeros([2, 1], &device)),
            Err(VectorizedGymError::Single(TestError::Forced))
        ));
        wrapper.reset().unwrap();
        let recovered = wrapper
            .step(Tensor::<2, Int>::zeros([2, 1], &device))
            .unwrap();
        assert!(recovered.infos.iter().all(|info| info.step == 1));
    }

    struct BarrierEnv {
        barrier: Arc<Barrier>,
    }

    impl Gym<(), 2> for BarrierEnv {
        type Error = std::convert::Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = BoxSpace<2>;

        /// Accepts scalar Int action `[1]` and returns a `[1]` observation after synchronizing at the barrier.
        fn step(&mut self, _action: Tensor<1, Int>) -> Result<StepInfo<()>, Self::Error> {
            self.barrier.wait();
            Ok(StepInfo {
                observation: Tensor::zeros([1], &Device::flex()),
                reward: 0.0,
                terminated: false,
                truncated: false,
                info: (),
            })
        }

        fn reset(&mut self) -> Result<ResetInfo<()>, Self::Error> {
            self.barrier.wait();
            Ok(ResetInfo {
                observation: Tensor::zeros([1], &Device::flex()),
                info: (),
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(2).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            BoxSpace::new_unbounded([1, 1], &Device::flex())
        }
    }

    #[test]
    fn steps_and_resets_execute_concurrently_on_worker_pool() {
        let barrier = Arc::new(Barrier::new(2));
        let mut wrapper = WorkStealingVectorizedGymWrapper::with_num_threads(
            vec![
                BarrierEnv {
                    barrier: Arc::clone(&barrier),
                },
                BarrierEnv { barrier },
            ],
            2,
        )
        .unwrap();

        wrapper.reset().unwrap();
        wrapper
            .step(Tensor::<2, Int>::zeros([2, 1], &Device::flex()))
            .unwrap();
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct StatefulEnv {
        value: i32,
    }

    impl Gym<(), 2> for StatefulEnv {
        type Error = std::convert::Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = BoxSpace<2>;

        /// Accepts scalar Int action `[1]` and returns the updated state as a `[1]` observation.
        fn step(&mut self, action: Tensor<1, Int>) -> Result<StepInfo<()>, Self::Error> {
            self.value += action.into_scalar::<i32>();
            Ok(StepInfo {
                observation: Tensor::from_data([self.value as f32], &Device::flex()),
                reward: self.value as f32,
                terminated: false,
                truncated: false,
                info: (),
            })
        }

        fn reset(&mut self) -> Result<ResetInfo<()>, Self::Error> {
            self.value = 0;
            Ok(ResetInfo {
                observation: Tensor::from_data([0.0f32], &Device::flex()),
                info: (),
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(10).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            BoxSpace::new_unbounded([1, 1], &Device::flex())
        }
    }

    impl PerfectStateGym<(), 2> for StatefulEnv {
        type State = i32;

        fn save_state(&self) -> Result<Self::State, Self::Error> {
            Ok(self.value)
        }

        fn set_state(&mut self, state: &Self::State) -> Result<(), Self::Error> {
            self.value = *state;
            Ok(())
        }
    }

    #[test]
    fn perfect_state_save_restore_and_accessors() {
        let device = Device::flex();
        let mut wrapper = WorkStealingVectorizedGymWrapper::new(vec![
            StatefulEnv { value: 10 },
            StatefulEnv { value: 20 },
        ])
        .unwrap();
        assert_eq!(wrapper.envs().len(), 2);
        wrapper.envs_mut()[0].value = 11;

        let saved = wrapper.save_state(0).unwrap();
        assert_eq!(saved, 11);
        assert!(matches!(
            wrapper.save_state(2),
            Err(VectorizedGymError::InvalidSlot {
                slot: 2,
                num_envs: 2
            })
        ));
        assert!(matches!(
            wrapper.set_state(2, &0),
            Err(VectorizedGymError::InvalidSlot {
                slot: 2,
                num_envs: 2
            })
        ));

        wrapper
            .step(Tensor::<2, Int>::from_data(
                [[5], [7]],
                (&device, DType::I32),
            ))
            .unwrap();
        assert_eq!(wrapper.save_state(0).unwrap(), 16);
        assert_eq!(wrapper.save_state(1).unwrap(), 27);

        wrapper.set_state(0, &saved).unwrap();
        assert_eq!(wrapper.save_state(0).unwrap(), 11);
        assert_eq!(wrapper.save_state(1).unwrap(), 27);

        let envs = wrapper.into_envs();
        assert_eq!(
            envs,
            vec![StatefulEnv { value: 11 }, StatefulEnv { value: 27 }]
        );
    }
}
