use super::{
    Gym, LegalActionsGym, LegalActionsMultiGym, MultiGym, MultiGymStepInfo, PerfectStateGym,
    PerfectStateMultiGym,
};
use crate::observation_batch::{ObservationBatch, ObservationBatchError};
use crate::spaces::{ActionSpace, ObservationSpace};
use crate::tensor_rank::{NextRank, PrevRank};
use burn::tensor::{DType, Int, Slice, Tensor, TensorData, kind::Basic};
use std::marker::PhantomData;

#[derive(Debug, thiserror::Error)]
pub enum VectorizedGymError<E> {
    #[error("observation batching failed: {0}")]
    ObservationBatch(#[from] ObservationBatchError),
    #[error("at least one environment is required")]
    Empty,
    #[error("slot {slot} is out of range for {num_envs} environments")]
    InvalidSlot { slot: usize, num_envs: usize },
    #[error("invalid action batch: expected {expected} rows, got {actual}")]
    InvalidActionBatch { expected: usize, actual: usize },
    #[error("single environment failed: {0}")]
    Single(#[source] E),
    #[cfg(feature = "multithreading")]
    #[error("environment worker {environment_index} did not return the expected response")]
    WorkerDisconnected { environment_index: usize },
}

/// Batches independent Gym values by adding an observation batch axis and removing the action batch axis for each environment.
/// Scalars use `[1]` individually and `[num_envs, 1]` when batched.
/// Ended environments reset immediately. Saved terminal observations remain available for transition targets.
/// Reset after an error because some environments may already have advanced.
pub struct VectorizedGymWrapper<G, I = (), const BA: usize = 2> {
    envs: Vec<G>,
    _info: PhantomData<fn() -> I>,
}

impl<G, I, const BA: usize> VectorizedGymWrapper<G, I, BA>
where
    G: Gym<I, BA>,
{
    pub fn new(envs: Vec<G>) -> Result<Self, VectorizedGymError<G::Error>> {
        if envs.is_empty() {
            return Err(VectorizedGymError::Empty);
        }
        Ok(Self {
            envs,
            _info: PhantomData,
        })
    }

    pub fn envs(&self) -> &[G] {
        &self.envs
    }

    pub fn envs_mut(&mut self) -> &mut [G] {
        &mut self.envs
    }
}

impl<G, I, const BA: usize> From<G> for VectorizedGymWrapper<G, I, BA>
where
    G: Gym<I, BA>,
{
    fn from(env: G) -> Self {
        Self {
            envs: vec![env],
            _info: PhantomData,
        }
    }
}

impl<G, I, const BA: usize> TryFrom<Vec<G>> for VectorizedGymWrapper<G, I, BA>
where
    G: Gym<I, BA>,
{
    type Error = VectorizedGymError<G::Error>;

    fn try_from(envs: Vec<G>) -> Result<Self, Self::Error> {
        Self::new(envs)
    }
}

impl<G, I, const A: usize, const BA: usize, AK: Basic> MultiGym<I, BA>
    for VectorizedGymWrapper<G, I, BA>
where
    G: Gym<I, BA>,
    G::ActionSpace: ActionSpace<BA, Kind = AK, Item = Tensor<A, AK>>,
    Tensor<BA, AK>: PrevRank<Prev = Tensor<A, AK>>,
    Tensor<A, AK>: NextRank<Next = Tensor<BA, AK>>,
{
    type Error = VectorizedGymError<G::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Removes the batch axis from rank-`BA` actions `[num_envs, ...action_shape]` before each Gym step, producing rank `A`.
    /// Stacks unbatched observations into [`ObservationSpace::Batch`] and produces F32 rewards `[num_envs, 1]` on the observation device.
    /// Requires `BA = A + 1`, including scalar values.
    /// Inputs must meet each environment's dtype and device contract. Flags and metadata stay on the host.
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
        let mut observations = Vec::with_capacity(count);
        let mut rewards = Vec::with_capacity(count);
        let mut infos = Vec::with_capacity(count);
        let mut terminated = Vec::with_capacity(count);
        let mut truncated = Vec::with_capacity(count);
        let mut terminal_observations = Vec::with_capacity(count);
        for (index, env) in self.envs.iter_mut().enumerate() {
            let actions = action.clone().slice([Slice::from(index..index + 1)]);
            let actions = actions.squeeze_dim::<A>(0);
            let mut step = env.step(actions).map_err(VectorizedGymError::Single)?;
            let ended = step.terminated || step.truncated;
            terminal_observations.push(ended.then(|| step.observation.clone()));
            if ended {
                // Save the transition's terminal observation before replacing it with the reset observation.
                step.observation = env.reset().map_err(VectorizedGymError::Single)?.observation;
            }
            observations.push(step.observation);
            rewards.push(step.reward);
            infos.push(step.info);
            terminated.push(step.terminated);
            truncated.push(step.truncated);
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

    /// Stacks unbatched reset observations into [`ObservationSpace::Batch`].
    /// Observation kind, dtype, device, and item dimensions must match across environments. Gradients are preserved.
    fn reset(&mut self) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        let mut observations = Vec::with_capacity(self.envs.len());
        for env in &mut self.envs {
            observations.push(env.reset().map_err(VectorizedGymError::Single)?.observation);
        }
        Ok(ObservationBatch::stack(observations)?)
    }
}

/// A slot saved after an episode ended holds the auto-reset state, because ended environments reset inside `step`.
impl<G, I, const A: usize, const BA: usize, AK: Basic> PerfectStateMultiGym<I, BA>
    for VectorizedGymWrapper<G, I, BA>
where
    G: PerfectStateGym<I, BA>,
    G::ActionSpace: ActionSpace<BA, Kind = AK, Item = Tensor<A, AK>>,
    Tensor<BA, AK>: PrevRank<Prev = Tensor<A, AK>>,
    Tensor<A, AK>: NextRank<Next = Tensor<BA, AK>>,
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

/// A slot that ended an episode reports the auto-reset state's legal actions.
impl<G, I, const A: usize> LegalActionsMultiGym<I> for VectorizedGymWrapper<G, I, 2>
where
    G: LegalActionsGym<I>,
    G::ActionSpace: ActionSpace<2, Kind = Int, Item = Tensor<A, Int>>,
    Tensor<2, Int>: PrevRank<Prev = Tensor<A, Int>>,
    Tensor<A, Int>: NextRank<Next = Tensor<2, Int>>,
{
    fn legal_actions(&self, slot: usize) -> Result<Vec<usize>, Self::Error> {
        let num_envs = self.envs.len();
        let env = self
            .envs
            .get(slot)
            .ok_or(VectorizedGymError::InvalidSlot { slot, num_envs })?;
        env.legal_actions().map_err(VectorizedGymError::Single)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ResetInfo, StepInfo, test_support::*};
    use super::*;
    use crate::spaces::{BoxSpace, Discrete};
    use crate::wrappers::state_test_support::{StateTestGym, assert_slot_round_trip};
    use burn::tensor::{Device, Int};

    #[test]
    fn vectorized_batch_errors_are_recoverable_on_reset_and_step() {
        for observation in mismatched_observations() {
            let mut env = VectorizedGymWrapper::new(vec![
                ObservationEnv {
                    observation: Tensor::zeros([2], &Device::flex()),
                },
                ObservationEnv { observation },
            ])
            .unwrap();
            assert!(matches!(
                env.reset(),
                Err(VectorizedGymError::ObservationBatch(_))
            ));
            assert!(matches!(
                env.step(Tensor::<2, Int>::zeros([2, 1], &Device::flex())),
                Err(VectorizedGymError::ObservationBatch(_))
            ));
        }
    }

    #[test]
    fn vectorized_slots_restore_independently() {
        assert_slot_round_trip::<_, (), 2>(
            || {
                VectorizedGymWrapper::new(vec![
                    StateTestGym::new(11),
                    StateTestGym::new(22),
                    StateTestGym::new(33),
                ])
                .unwrap()
            },
            Tensor::<2, Int>::zeros([3, 1], &Device::flex()),
            1,
            1,
            4,
        );
    }

    #[test]
    fn vectorized_invalid_state_slots_leave_environments_unchanged() {
        let make = || {
            VectorizedGymWrapper::new(vec![
                StateTestGym::new(11),
                StateTestGym::new(22),
                StateTestGym::new(33),
            ])
            .unwrap()
        };
        let mut env = make();
        let mut twin = make();
        env.reset().unwrap();
        twin.reset().unwrap();
        let state = env.save_state(0).unwrap();

        assert!(matches!(
            env.save_state(3),
            Err(VectorizedGymError::InvalidSlot {
                slot: 3,
                num_envs: 3
            })
        ));
        assert!(matches!(
            env.set_state(3, &state),
            Err(VectorizedGymError::InvalidSlot {
                slot: 3,
                num_envs: 3
            })
        ));

        let actions = Tensor::<2, Int>::zeros([3, 1], &Device::flex());
        let actual = env.step(actions.clone()).unwrap();
        let expected = twin.step(actions).unwrap();
        assert_eq!(
            actual.observations.into_data(),
            expected.observations.into_data()
        );
        assert_eq!(actual.rewards.into_data(), expected.rewards.into_data());
        assert_eq!(actual.terminated, expected.terminated);
        assert_eq!(actual.truncated, expected.truncated);
    }

    #[test]
    fn vectorized_legal_actions_report_each_slot_state() {
        let mut env =
            VectorizedGymWrapper::new(vec![StateTestGym::new(11), StateTestGym::new(22)]).unwrap();
        env.step(Tensor::<2, Int>::zeros([2, 1], &Device::flex()))
            .unwrap();

        assert_eq!(env.legal_actions(0).unwrap(), vec![1]);
        assert_eq!(env.legal_actions(1).unwrap(), vec![1]);
        assert!(matches!(
            env.legal_actions(2),
            Err(VectorizedGymError::InvalidSlot {
                slot: 2,
                num_envs: 2
            })
        ));
    }

    #[test]
    fn invalid_action_batches_do_not_advance_environments() {
        let mut env =
            VectorizedGymWrapper::new(vec![CounterEnv::new(0), CounterEnv::new(1)]).unwrap();
        for action_count in [1, 3] {
            let actions = Tensor::<2, Int>::zeros([action_count, 1], &Device::flex());
            assert!(matches!(
                env.step(actions),
                Err(VectorizedGymError::InvalidActionBatch {
                    expected: 2,
                    actual,
                }) if actual == action_count
            ));
            assert!(env.envs().iter().all(|env| env.step == 0));
        }
        let step = env
            .step(Tensor::<2, Int>::zeros([2, 1], &Device::flex()))
            .unwrap();
        assert!(step.infos.iter().all(|info| info.step == 1));
    }

    #[test]
    fn vectorized_gym_rejects_short_action_batches_before_stepping() {
        let mut env =
            VectorizedGymWrapper::new(vec![CounterEnv::new(0), CounterEnv::new(1)]).unwrap();
        let actions = Tensor::<2, Int>::zeros([1, 1], &Device::flex());

        assert!(matches!(
            env.step(actions),
            Err(VectorizedGymError::InvalidActionBatch {
                expected: 2,
                actual: 1,
            })
        ));
        assert!(env.envs().iter().all(|env| env.step == 0));
    }

    #[test]
    fn vectorization_restores_unbatched_observations_and_preserves_metadata() {
        let mut env =
            VectorizedGymWrapper::new(vec![CounterEnv::new(0), CounterEnv::new(1)]).unwrap();
        assert_eq!(env.num_envs(), 2);
        assert_eq!(env.envs().len(), 2);
        assert_eq!(
            env.reset()
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![0.0, 0.0, 1.0, 0.0]
        );
        let actions = Tensor::<2, Int>::from_data([[3], [4]], &Device::flex());
        let first = env.step(actions.clone()).unwrap();
        assert_eq!(first.observations.dims(), [2, 2]);
        assert_eq!(first.observations.dtype(), DType::F64);
        assert_eq!(first.rewards.dtype(), DType::F32);
        assert_eq!(
            first.rewards.into_data().try_to_vec::<f32>().unwrap(),
            vec![3.0, 4.0]
        );
        assert_eq!(
            first.infos,
            vec![
                TestInfo {
                    id: 0,
                    step: 1,
                    action: 3
                },
                TestInfo {
                    id: 1,
                    step: 1,
                    action: 4
                }
            ]
        );
        assert!(first.terminal_observations.iter().all(Option::is_none));
        assert_eq!(first.terminated, [false, false]);
        assert_eq!(first.truncated, [false, false]);
        let ended = env.step(actions).unwrap();
        assert_eq!(ended.terminated, vec![true, false]);
        assert_eq!(ended.truncated, vec![false, true]);
        assert_eq!(
            ended
                .observations
                .clone()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![0.0, 0.0, 1.0, 0.0]
        );
        assert!(
            ended
                .terminal_observations
                .iter()
                .flatten()
                .all(|observation| observation.dims() == [2])
        );
        assert_eq!(
            ended
                .transition_next_observations()
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![0.0, 2.0, 1.0, 2.0]
        );
        assert_eq!(
            ended.observations.into_data().try_to_vec::<f64>().unwrap(),
            vec![0.0, 0.0, 1.0, 0.0]
        );
        assert!(env.envs_mut().iter().all(|env| env.step == 0));
    }

    #[test]
    fn single_environment_preserves_reset_metadata_and_from_conversion() {
        let mut single = CounterEnv::new(7);
        assert_eq!(single.reset().unwrap().observation.dims(), [2]);
        assert_eq!(
            single
                .step(Tensor::from_data([3i32], &Device::flex()))
                .unwrap()
                .observation
                .dims(),
            [2]
        );
        assert_eq!(
            single.reset().unwrap().info,
            TestInfo {
                id: 7,
                step: 0,
                action: 0
            }
        );
        let mut env = VectorizedGymWrapper::from(single);
        assert_eq!(env.reset().unwrap().dims(), [1, 2]);
    }

    struct IntegerEnv;

    impl Gym<(), 2> for IntegerEnv {
        type Error = TestError;
        type ActionSpace = Discrete;
        type ObservationSpace = Discrete;

        /// Returns U64 observations `[1]` from Int actions `[1]` on the fixture CPU device.
        fn step(
            &mut self,
            action: Tensor<1, Int>,
        ) -> Result<StepInfo<(), Tensor<1, Int>>, Self::Error> {
            Ok(StepInfo {
                observation: action.cast(DType::U64),
                reward: 1.0,
                terminated: false,
                truncated: false,
                info: (),
            })
        }

        /// Returns U64 reset observations `[1]`.
        fn reset(&mut self) -> Result<ResetInfo<(), Tensor<1, Int>>, Self::Error> {
            Ok(ResetInfo {
                observation: Tensor::zeros([1], (&Device::flex(), DType::U64)),
                info: (),
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(10).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            Discrete::new(10).unwrap()
        }
    }

    #[test]
    fn integer_observations_keep_their_kind_and_dtype() {
        let mut env = VectorizedGymWrapper::new(vec![IntegerEnv, IntegerEnv]).unwrap();
        assert_eq!(env.reset().unwrap().dims(), [2, 1]);
        let step = env
            .step(Tensor::from_data([[3i32], [4]], &Device::flex()))
            .unwrap();
        assert_eq!(step.observations.dtype(), DType::U64);
        assert_eq!(
            step.observations.into_data().try_to_vec::<u64>().unwrap(),
            vec![3, 4]
        );
        assert_eq!(step.rewards.dtype(), DType::F32);
    }

    struct ImageEnv;

    impl Gym<(), 2> for ImageEnv {
        type Error = TestError;
        type ActionSpace = Discrete;
        type ObservationSpace = BoxSpace<4>;

        /// Accepts scalar Int actions `[1]` and returns unbatched F64 image observations `[1, 2, 2]`.
        fn step(
            &mut self,
            _action: Tensor<1, Int>,
        ) -> Result<StepInfo<(), Tensor<3>>, Self::Error> {
            Ok(StepInfo {
                observation: Tensor::ones([1, 2, 2], (&Device::flex(), DType::F64)),
                reward: 1.0,
                terminated: true,
                truncated: false,
                info: (),
            })
        }

        /// Returns unbatched F64 image observations `[1, 2, 2]`.
        fn reset(&mut self) -> Result<ResetInfo<(), Tensor<3>>, Self::Error> {
            Ok(ResetInfo {
                observation: Tensor::zeros([1, 2, 2], (&Device::flex(), DType::F64)),
                info: (),
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(2).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            BoxSpace::new_unbounded([1, 1, 2, 2], &Device::flex())
        }
    }

    #[test]
    fn vectorization_adds_image_batch_axis_and_keeps_terminals_unbatched() {
        let mut env = VectorizedGymWrapper::new(vec![ImageEnv, ImageEnv]).unwrap();
        assert_eq!(env.reset().unwrap().dims(), [2, 1, 2, 2]);
        let step = env
            .step(Tensor::zeros([2, 1], (&Device::flex(), DType::I32)))
            .unwrap();
        assert_eq!(step.observations.dims(), [2, 1, 2, 2]);
        assert_eq!(step.observations.dtype(), DType::F64);
        assert!(
            step.terminal_observations
                .iter()
                .flatten()
                .all(|observation| observation.dims() == [1, 2, 2])
        );
        let targets = step.transition_next_observations().unwrap();
        assert_eq!(targets.dims(), [2, 1, 2, 2]);
        assert_eq!(
            targets.into_data().try_to_vec::<f64>().unwrap(),
            vec![1.0; 8]
        );
    }

    #[test]
    fn vectorization_removes_action_batch_axis_and_stacks_vector_observations() {
        let device = Device::flex();
        let mut env = VectorizedGymWrapper::new(vec![ContinuousEnv, ContinuousEnv]).unwrap();
        assert_eq!(env.reset().unwrap().dims(), [2, 2]);
        let step = env
            .step(Tensor::from_data(
                [[1.0f64, 2.0], [3.0, 4.0]],
                (&device, DType::F64),
            ))
            .unwrap();
        assert_eq!(step.observations.dims(), [2, 2]);
        assert_eq!(step.observations.dtype(), DType::F64);
        assert!(
            step.terminal_observations
                .iter()
                .flatten()
                .all(|observation| observation.dims() == [2])
        );
        assert_eq!(
            step.transition_next_observations()
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn constructor_rejects_empty_environment_list() {
        assert!(matches!(
            VectorizedGymWrapper::<CounterEnv, TestInfo>::new(vec![]),
            Err(VectorizedGymError::Empty)
        ));
    }

    #[test]
    fn scalar_batches_preserve_item_axes_terminals_and_gradients() {
        let device = Device::flex().autodiff();
        let actions =
            Tensor::<2>::from_data([[2.0f64], [3.0]], (&device, DType::F64)).require_grad();
        let mut env = VectorizedGymWrapper::new(vec![ScalarEnv, ScalarEnv]).unwrap();
        assert_eq!(env.reset().unwrap().dims(), [2, 1]);
        let step = env.step(actions.clone()).unwrap();
        assert_eq!(step.observations.dims(), [2, 1]);
        assert_eq!(step.rewards.dims(), [2, 1]);
        assert_eq!(step.terminated, [true, true]);
        assert_eq!(step.truncated, [false, false]);
        assert!(
            step.terminal_observations
                .iter()
                .flatten()
                .all(|observation| observation.dims() == [1])
        );
        let targets = step.transition_next_observations().unwrap();
        assert_eq!(targets.dims(), [2, 1]);
        assert_eq!(targets.dtype(), DType::F64);
        assert_eq!(
            targets.clone().into_data().try_to_vec::<f64>().unwrap(),
            [2.0, 3.0]
        );
        let gradients = targets.sum().backward();
        assert_eq!(
            actions
                .grad(&gradients)
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            [1.0, 1.0]
        );
    }

    #[test]
    fn scalar_frame_stacks_keep_frame_and_item_axes_when_batched() {
        use crate::wrappers::FrameStackGym;

        let device = Device::flex();
        let make_env = || {
            FrameStackGym::<_>::new(ScalarEnv, 3, BoxSpace::new_unbounded([1, 3, 1], &device))
                .unwrap()
        };
        let mut env = VectorizedGymWrapper::new(vec![make_env(), make_env()]).unwrap();
        assert_eq!(env.reset().unwrap().dims(), [2, 3, 1]);
        let step = env
            .step(Tensor::from_data([[2.0f64], [3.0]], (&device, DType::F64)))
            .unwrap();
        assert_eq!(step.observations.dims(), [2, 3, 1]);
        assert!(
            step.terminal_observations
                .iter()
                .flatten()
                .all(|observation| observation.dims() == [3, 1])
        );
        assert_eq!(
            step.transition_next_observations()
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            [0.0, 0.0, 2.0, 0.0, 0.0, 3.0]
        );
    }

    #[test]
    #[allow(deprecated)]
    fn vectorized_rewards_follow_observation_device_when_action_device_differs() {
        use std::convert::Infallible;

        struct SplitDeviceEnv;

        impl Gym for SplitDeviceEnv {
            type Error = Infallible;
            type ActionSpace = BoxSpace<2>;
            type ObservationSpace = BoxSpace<2>;

            /// Accepts actions shaped `[1]` on Flex and returns observations shaped `[2]` on NdArray.
            fn step(&mut self, _: Tensor<1>) -> Result<StepInfo, Infallible> {
                Ok(StepInfo {
                    observation: Tensor::zeros([2], &Device::ndarray()),
                    reward: 1.5,
                    terminated: false,
                    truncated: false,
                    info: (),
                })
            }

            fn action_space(&self) -> BoxSpace<2> {
                BoxSpace::new_unbounded([1, 1], &Device::flex())
            }

            fn observation_space(&self) -> BoxSpace<2> {
                BoxSpace::new_unbounded([1, 2], &Device::ndarray())
            }

            fn reset(&mut self) -> Result<ResetInfo, Infallible> {
                Ok(ResetInfo {
                    observation: Tensor::zeros([2], &Device::ndarray()),
                    info: (),
                })
            }
        }

        let mut env = VectorizedGymWrapper::new(vec![SplitDeviceEnv, SplitDeviceEnv]).unwrap();
        let step = env.step(Tensor::zeros([2, 1], &Device::flex())).unwrap();
        assert_eq!(step.observations.device(), Device::ndarray());
        assert_eq!(step.rewards.device(), Device::ndarray());
    }
}
