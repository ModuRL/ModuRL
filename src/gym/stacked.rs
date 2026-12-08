use super::{
    LegalActionsMultiGym, MultiGym, MultiGymStepInfo, PerfectStateMultiGym, batch_metadata,
    batch_offsets, combine_steps,
};
use crate::observation_batch::{ObservationBatch, ObservationBatchError};
use crate::spaces::{ActionSpace, ObservationSpace, Shape};
use crate::tensor_rank::TensorBatchTypes;
use burn::tensor::Slice;
use std::marker::PhantomData;

#[derive(Debug, thiserror::Error)]
pub enum StackedMultiGymError<E> {
    #[error("observation batching failed: {0}")]
    ObservationBatch(#[from] ObservationBatchError),
    #[error("at least one inner gym is required")]
    Empty,
    #[error("inner gym {gym_index} reported no batch slots")]
    EmptyInner { gym_index: usize },
    #[error("inner gym {gym_index} has observation shape {actual:?}, expected {expected:?}")]
    IncompatibleObservationShape {
        gym_index: usize,
        expected: Shape,
        actual: Shape,
    },
    #[error("inner gym {gym_index} has action shape {actual:?}, expected {expected:?}")]
    IncompatibleActionShape {
        gym_index: usize,
        expected: Shape,
        actual: Shape,
    },
    /// An inner gym changed its number of batch slots after construction.
    #[error("inner gym {gym_index} changed batch size from {expected} to {actual}")]
    ChangedBatchSize {
        gym_index: usize,
        expected: usize,
        actual: usize,
    },
    #[error("invalid action batch: expected {expected} rows, got {actual}")]
    InvalidActionBatch { expected: usize, actual: usize },
    #[error("slot {slot} is out of range for {num_envs} environments")]
    InvalidSlot { slot: usize, num_envs: usize },
    /// An inner gym returned a tensor or vector that violates the [`MultiGym`] contract.
    #[error(
        "inner gym {gym_index} returned invalid {field} shape {actual:?}, expected {expected:?}"
    )]
    InvalidOutputShape {
        gym_index: usize,
        field: &'static str,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("inner gym {gym_index} failed: {error}")]
    Inner {
        gym_index: usize,
        #[source]
        error: E,
    },
    #[cfg(feature = "multithreading")]
    #[error("gym worker {gym_index} did not return the expected response")]
    WorkerDisconnected { gym_index: usize },
}

/// Flattens homogeneous MultiGym batches while preserving the order within each group.
/// Actions `[total_size, ...action_shape]` split into contiguous groups; observation batches concatenate on the same axis.
/// Inner gyms retain their auto-reset behavior. Reset the stack after an error because earlier groups may have advanced.
pub struct StackedMultiGym<G, I = (), const A: usize = 2> {
    gyms: Vec<G>,
    group_offsets: Vec<usize>,
    observation_shape: Shape,
    _info: PhantomData<fn() -> I>,
}

impl<G, I, const A: usize> StackedMultiGym<G, I, A>
where
    G: MultiGym<I, A>,
{
    /// Connects nonempty groups with matching observation and action item shapes.
    pub fn new(gyms: Vec<G>) -> Result<Self, StackedMultiGymError<G::Error>> {
        const {
            assert!(A >= 2, "batched actions require batch and item axes");
        }
        let Some(first) = gyms.first() else {
            return Err(StackedMultiGymError::Empty);
        };
        let groups = gyms.iter().map(batch_metadata).collect::<Vec<_>>();
        let observation_shape = first.observation_space().shape();
        let action_shape = first.action_space().shape();
        let group_offsets = batch_offsets(&groups, &observation_shape, &action_shape)?;
        Ok(Self {
            gyms,
            group_offsets,
            observation_shape,
            _info: PhantomData,
        })
    }

    pub fn group_offsets(&self) -> &[usize] {
        &self.group_offsets
    }

    /// Returns the inner gyms in flattened batch order.
    pub fn gyms(&self) -> &[G] {
        &self.gyms
    }

    pub fn num_groups(&self) -> usize {
        self.gyms.len()
    }

    /// Maps a flattened slot to its inner gym index and that gym's local slot.
    fn locate_slot(&self, slot: usize) -> Result<(usize, usize), StackedMultiGymError<G::Error>> {
        self.validate_batch_sizes()?;
        let num_envs = self.group_offsets[self.group_offsets.len() - 1];
        if slot >= num_envs {
            return Err(StackedMultiGymError::InvalidSlot { slot, num_envs });
        }
        let gym_index = self.group_offsets.partition_point(|&offset| offset <= slot) - 1;
        Ok((gym_index, slot - self.group_offsets[gym_index]))
    }

    fn validate_batch_sizes(&self) -> Result<(), StackedMultiGymError<G::Error>> {
        for (gym_index, gym) in self.gyms.iter().enumerate() {
            let expected = super::group_size(&self.group_offsets, gym_index);
            let actual = gym.num_envs();
            if actual != expected {
                return Err(StackedMultiGymError::ChangedBatchSize {
                    gym_index,
                    expected,
                    actual,
                });
            }
        }
        Ok(())
    }
}

impl<G, I, const A: usize> TryFrom<Vec<G>> for StackedMultiGym<G, I, A>
where
    G: MultiGym<I, A>,
{
    type Error = StackedMultiGymError<G::Error>;

    fn try_from(gyms: Vec<G>) -> Result<Self, Self::Error> {
        Self::new(gyms)
    }
}

impl<G, I, const A: usize> MultiGym<I, A> for StackedMultiGym<G, I, A>
where
    G: MultiGym<I, A>,
{
    type Error = StackedMultiGymError<G::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Splits rank-`A` actions `[total_size, ...action_shape]` across groups without removing the batch axis.
    /// Concatenates group observation batches and rewards `[group_size, 1]` in group order.
    /// Validates the action batch, observation batch sizes, and metadata lengths before concatenating. Dtype and device follow the inner gyms' contracts.
    fn step(
        &mut self,
        action: <G::ActionSpace as TensorBatchTypes>::Batch,
    ) -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, Self::Error>
    {
        self.validate_batch_sizes()?;
        let expected = self.num_envs();
        let actual = action.dims()[0];
        if actual != expected {
            return Err(StackedMultiGymError::InvalidActionBatch { expected, actual });
        }

        let mut steps = Vec::with_capacity(self.gyms.len());
        for (gym_index, gym) in self.gyms.iter_mut().enumerate() {
            let range = self.group_offsets[gym_index]..self.group_offsets[gym_index + 1];
            let actions = action.clone().slice([Slice::from(range)]);
            steps.push(
                gym.step(actions)
                    .map_err(|error| StackedMultiGymError::Inner { gym_index, error })?,
            );
        }
        combine_steps(steps, &self.group_offsets, &self.observation_shape)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.gyms[0].action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.gyms[0].observation_space()
    }

    fn num_envs(&self) -> usize {
        self.group_offsets[self.group_offsets.len() - 1]
    }

    /// Validates each reset observation batch size before concatenating across groups.
    /// Observation kind, dtype, and device follow the inner gyms. Gradient paths are preserved.
    fn reset(&mut self) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        self.validate_batch_sizes()?;
        let mut observations = Vec::with_capacity(self.gyms.len());
        for (gym_index, gym) in self.gyms.iter_mut().enumerate() {
            let observation = gym
                .reset()
                .map_err(|error| StackedMultiGymError::Inner { gym_index, error })?;
            super::validate_group_observation_shape(
                gym_index,
                "reset observations",
                &observation,
                super::group_size(&self.group_offsets, gym_index),
                &self.observation_shape,
            )?;
            observations.push(observation);
        }
        Ok(ObservationBatch::cat(observations)?)
    }
}

impl<G, I, const A: usize> PerfectStateMultiGym<I, A> for StackedMultiGym<G, I, A>
where
    G: PerfectStateMultiGym<I, A>,
{
    type State = G::State;

    fn save_state(&self, slot: usize) -> Result<Self::State, Self::Error> {
        let (gym_index, local_slot) = self.locate_slot(slot)?;
        self.gyms[gym_index]
            .save_state(local_slot)
            .map_err(|error| StackedMultiGymError::Inner { gym_index, error })
    }

    fn set_state(&mut self, slot: usize, state: &Self::State) -> Result<(), Self::Error> {
        let (gym_index, local_slot) = self.locate_slot(slot)?;
        self.gyms[gym_index]
            .set_state(local_slot, state)
            .map_err(|error| StackedMultiGymError::Inner { gym_index, error })
    }
}

impl<G, I> LegalActionsMultiGym<I> for StackedMultiGym<G, I, 2>
where
    G: LegalActionsMultiGym<I>,
{
    fn legal_actions(&self, slot: usize) -> Result<Vec<usize>, Self::Error> {
        let (gym_index, local_slot) = self.locate_slot(slot)?;
        self.gyms[gym_index]
            .legal_actions(local_slot)
            .map_err(|error| StackedMultiGymError::Inner { gym_index, error })
    }
}

#[cfg(test)]
mod tests {
    use super::super::VectorizedGymWrapper;
    use super::super::test_support::*;
    use super::*;
    use crate::wrappers::OutputMapMultiGymWrapper;
    use crate::wrappers::state_test_support::{StateTestGym, assert_slot_round_trip};
    use burn::tensor::{DType, Device, Int, Tensor};
    use std::convert::Infallible;

    #[test]
    fn stacked_batch_dtype_and_device_errors_are_recoverable() {
        for observation in mismatched_observations().into_iter().skip(1) {
            let groups = vec![Tensor::zeros([2], &Device::flex()), observation]
                .into_iter()
                .map(|observation| VectorizedGymWrapper::from(ObservationEnv { observation }))
                .collect();
            let mut env = StackedMultiGym::new(groups).unwrap();
            assert!(matches!(
                env.reset(),
                Err(StackedMultiGymError::ObservationBatch(_))
            ));
            assert!(matches!(
                env.step(Tensor::<2, Int>::zeros([2, 1], &Device::flex())),
                Err(StackedMultiGymError::ObservationBatch(_))
            ));
        }
    }

    #[test]
    fn stacked_slots_restore_independently_across_groups() {
        assert_slot_round_trip::<_, (), 2>(
            || {
                StackedMultiGym::new(vec![
                    VectorizedGymWrapper::new(vec![StateTestGym::new(11)]).unwrap(),
                    VectorizedGymWrapper::new(vec![StateTestGym::new(22), StateTestGym::new(33)])
                        .unwrap(),
                ])
                .unwrap()
            },
            Tensor::<2, Int>::zeros([3, 1], &Device::flex()),
            2,
            1,
            4,
        );
    }

    #[test]
    fn stacked_state_rejects_out_of_range_slot() {
        let env = StackedMultiGym::new(vec![
            VectorizedGymWrapper::new(vec![StateTestGym::new(11)]).unwrap(),
            VectorizedGymWrapper::new(vec![StateTestGym::new(22), StateTestGym::new(33)]).unwrap(),
        ])
        .unwrap();

        assert!(matches!(
            env.save_state(3),
            Err(StackedMultiGymError::InvalidSlot {
                slot: 3,
                num_envs: 3
            })
        ));
    }

    #[test]
    fn stacked_legal_actions_route_global_slots_to_inner_groups() {
        let mut stepped_group = VectorizedGymWrapper::new(vec![StateTestGym::new(11)]).unwrap();
        stepped_group
            .step(Tensor::<2, Int>::zeros([1, 1], &Device::flex()))
            .unwrap();
        let unstepped_group =
            VectorizedGymWrapper::new(vec![StateTestGym::new(22), StateTestGym::new(33)]).unwrap();
        let env = StackedMultiGym::new(vec![stepped_group, unstepped_group]).unwrap();

        assert_eq!(env.legal_actions(0).unwrap(), vec![1]);
        assert_eq!(env.legal_actions(1).unwrap(), vec![0, 1]);
        assert_eq!(env.legal_actions(2).unwrap(), vec![0, 1]);
        assert!(matches!(
            env.legal_actions(3),
            Err(StackedMultiGymError::InvalidSlot {
                slot: 3,
                num_envs: 3
            })
        ));
    }

    #[test]
    fn output_mapping_preserves_stacked_scalar_f64_terminals() {
        let device = Device::flex();
        let stack = StackedMultiGym::new(vec![
            VectorizedGymWrapper::from(ScalarEnv),
            VectorizedGymWrapper::from(ScalarEnv),
        ])
        .unwrap();
        let mut gym = OutputMapMultiGymWrapper::new(
            stack,
            |observations: Tensor<2>| Ok::<_, Infallible>(observations + 1.0),
            |mut step: MultiGymStepInfo| {
                step.observations = step.observations + 1.0;
                Ok::<_, Infallible>(step)
            },
        );
        let observations = gym.reset().unwrap();
        assert_eq!(observations.dims(), [2, 1]);
        assert_eq!(observations.dtype(), DType::F64);
        assert_eq!(observations.device(), device);
        let step = gym
            .step(Tensor::from_data(
                [[10.0f64], [20.0]],
                (&device, DType::F64),
            ))
            .unwrap();
        assert_eq!(step.observations.dims(), [2, 1]);
        assert_eq!(step.observations.dtype(), DType::F64);
        assert_eq!(step.observations.device(), device);
        assert_eq!(
            step.observations.into_data().try_to_vec::<f64>().unwrap(),
            [1.0, 1.0]
        );
        assert_eq!(step.rewards.dims(), [2, 1]);
        assert_eq!(step.terminated, [true, true]);
        assert_eq!(step.truncated, [false, false]);
        for (terminal, expected) in step.terminal_observations.into_iter().zip([10.0, 20.0]) {
            let terminal = terminal.unwrap();
            assert_eq!(terminal.dims(), [1]);
            assert_eq!(terminal.dtype(), DType::F64);
            assert_eq!(terminal.device(), device);
            assert_eq!(terminal.into_scalar::<f64>(), expected);
        }
    }

    #[test]
    fn stacked_batches_route_actions_and_preserve_slot_order() {
        let mut env =
            StackedMultiGym::new(vec![GroupEnv::new(10, 2), GroupEnv::new(20, 3)]).unwrap();
        assert_eq!(env.group_offsets(), &[0, 2, 5]);
        assert_eq!(env.num_groups(), 2);
        assert_eq!(env.num_envs(), 5);
        assert_eq!(env.reset().unwrap().dims(), [5, 3]);
        let actions = Tensor::from_data([[0.0], [1.0], [2.0], [3.0], [4.0]], &Device::flex());
        let step = env.step(actions).unwrap();
        assert_eq!(
            step.observations
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            vec![
                10.0, 0.0, 0.0, 10.0, 1.0, 1.0, 20.0, 0.0, 2.0, 20.0, 1.0, 3.0, 20.0, 2.0, 4.0
            ]
        );
        assert_eq!(
            step.rewards
                .clone()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            vec![0.0, 1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(step.terminated, vec![false, true, false, false, true]);
        assert_eq!(
            step.infos[2],
            SlotInfo {
                group: 20,
                slot: 0,
                action: 2.0
            }
        );
        assert_eq!(
            step.transition_next_observations()
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            vec![
                10.0, 0.0, 0.0, 10.0, 1.0, -1.0, 20.0, 0.0, 2.0, 20.0, 1.0, 3.0, 20.0, 2.0, -4.0
            ]
        );
    }

    #[test]
    fn invalid_action_batches_do_not_step_stacked_groups() {
        let mut failing = GroupEnv::new(20, 3);
        failing.fail_next = true;
        let mut env = StackedMultiGym::new(vec![GroupEnv::new(10, 2), failing]).unwrap();

        for actual in [4, 6] {
            assert!(matches!(
                env.step(Tensor::zeros([actual, 1], &Device::flex())),
                Err(StackedMultiGymError::InvalidActionBatch {
                    expected: 5,
                    actual: count,
                }) if count == actual
            ));
        }
        assert!(matches!(
            env.step(Tensor::zeros([5, 1], &Device::flex())),
            Err(StackedMultiGymError::Inner {
                gym_index: 1,
                error: TestError::Forced,
            })
        ));
    }

    #[test]
    fn constructors_report_empty_groups_and_incompatible_spaces() {
        assert!(matches!(
            StackedMultiGym::<GroupEnv, SlotInfo, 2>::new(vec![]),
            Err(StackedMultiGymError::Empty)
        ));
        assert!(matches!(
            StackedMultiGym::new(vec![GroupEnv::new(0, 0)]),
            Err(StackedMultiGymError::EmptyInner { gym_index: 0 })
        ));
        let mut wrong_observation = GroupEnv::new(1, 1);
        wrong_observation.observation_width = 2;
        assert!(matches!(
            StackedMultiGym::new(vec![GroupEnv::new(0, 1), wrong_observation]),
            Err(StackedMultiGymError::IncompatibleObservationShape { gym_index: 1, .. })
        ));
        let mut wrong_action = GroupEnv::new(1, 1);
        wrong_action.action_width = 2;
        assert!(matches!(
            StackedMultiGym::new(vec![GroupEnv::new(0, 1), wrong_action]),
            Err(StackedMultiGymError::IncompatibleActionShape { gym_index: 1, .. })
        ));
    }

    #[test]
    fn stacked_multi_gym_rejects_invalid_action_batches_before_stepping() {
        let mut env = StackedMultiGym::new(vec![GroupEnv::new(0, 2)]).unwrap();
        assert!(matches!(
            env.step(Tensor::zeros([3, 1], &Device::flex())),
            Err(StackedMultiGymError::InvalidActionBatch {
                expected: 2,
                actual: 3,
            })
        ));
    }

    #[test]
    fn stacked_multi_gym_validates_step_shapes_and_metadata() {
        let mut wrong_observations = GroupEnv::new(0, 2);
        wrong_observations.malformed_output = Some(MalformedGroupOutput::StepObservations);
        let mut env = StackedMultiGym::new(vec![wrong_observations]).unwrap();
        assert!(matches!(
            env.step(Tensor::zeros([2, 1], &Device::flex())),
            Err(StackedMultiGymError::InvalidOutputShape {
                gym_index: 0,
                field: "observations",
                expected,
                actual,
            }) if expected == vec![2, 3] && actual == vec![1, 3]
        ));

        let mut wrong_infos = GroupEnv::new(0, 2);
        wrong_infos.malformed_output = Some(MalformedGroupOutput::StepInfos);
        let mut env = StackedMultiGym::new(vec![wrong_infos]).unwrap();
        assert!(matches!(
            env.step(Tensor::zeros([2, 1], &Device::flex())),
            Err(StackedMultiGymError::InvalidOutputShape {
                gym_index: 0,
                field: "infos",
                expected,
                actual,
            }) if expected == vec![2] && actual == vec![1]
        ));
    }

    #[test]
    fn stacked_multi_gym_validates_reset_shapes() {
        let mut malformed = GroupEnv::new(0, 2);
        malformed.malformed_output = Some(MalformedGroupOutput::ResetObservations);
        let mut env = StackedMultiGym::new(vec![malformed]).unwrap();
        assert!(matches!(
            env.reset(),
            Err(StackedMultiGymError::InvalidOutputShape {
                gym_index: 0,
                field: "reset observations",
                expected,
                actual,
            }) if expected == vec![2, 3] && actual == vec![1, 3]
        ));
    }

    #[test]
    fn stacked_multi_gym_rejects_uniform_wrong_item_shape_across_groups() {
        use crate::spaces::BoxSpace;

        struct WrongItemShapeGroup;

        impl MultiGym for WrongItemShapeGroup {
            type Error = Infallible;
            type ActionSpace = BoxSpace<2>;
            type ObservationSpace = BoxSpace<2>;

            /// Accepts actions shaped `[1, 1]` and returns wrong-shape observations `[1, 3]`.
            fn step(&mut self, _: Tensor<2>) -> Result<MultiGymStepInfo, Infallible> {
                Ok(MultiGymStepInfo {
                    observations: Tensor::zeros([1, 3], &Device::flex()),
                    rewards: Tensor::zeros([1, 1], &Device::flex()),
                    infos: vec![()],
                    terminated: vec![false],
                    truncated: vec![false],
                    terminal_observations: vec![None],
                })
            }

            fn action_space(&self) -> BoxSpace<2> {
                BoxSpace::new_unbounded([1, 1], &Device::flex())
            }

            fn observation_space(&self) -> BoxSpace<2> {
                BoxSpace::new_unbounded([1, 2], &Device::flex())
            }

            fn num_envs(&self) -> usize {
                1
            }

            fn reset(&mut self) -> Result<Tensor<2>, Infallible> {
                Ok(Tensor::zeros([1, 3], &Device::flex()))
            }
        }

        let mut env = StackedMultiGym::new(vec![WrongItemShapeGroup, WrongItemShapeGroup]).unwrap();
        assert!(matches!(
            env.reset(),
            Err(StackedMultiGymError::InvalidOutputShape {
                gym_index: 0,
                field: "reset observations",
                expected,
                actual,
            }) if expected == vec![1, 2] && actual == vec![1, 3]
        ));
        assert!(matches!(
            env.step(Tensor::zeros([2, 1], &Device::flex())),
            Err(StackedMultiGymError::InvalidOutputShape {
                gym_index: 0,
                field: "observations",
                expected,
                actual,
            }) if expected == vec![1, 2] && actual == vec![1, 3]
        ));
    }

    #[test]
    fn stacked_multi_gym_detects_changed_inner_batch_size() {
        let mut env = StackedMultiGym::new(vec![GroupEnv::new(0, 2)]).unwrap();
        env.gyms[0].count = 1;
        for result in [
            env.step(Tensor::zeros([2, 1], &Device::flex())).map(|_| ()),
            env.reset().map(|_| ()),
        ] {
            assert!(matches!(
                result,
                Err(StackedMultiGymError::ChangedBatchSize {
                    gym_index: 0,
                    expected: 2,
                    actual: 1,
                })
            ));
        }
    }

    #[test]
    fn errors_identify_the_failing_environment_group() {
        let mut failed = GroupEnv::new(1, 1);
        failed.fail_next = true;
        let mut env = StackedMultiGym::new(vec![GroupEnv::new(0, 1), failed]).unwrap();
        assert!(matches!(
            env.step(Tensor::zeros([2, 1], &Device::flex())),
            Err(StackedMultiGymError::Inner {
                gym_index: 1,
                error: TestError::Forced
            })
        ));
    }
}
