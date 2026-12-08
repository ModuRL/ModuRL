use crate::observation_batch::{ObservationBatch, ObservationBatchError};
use crate::spaces::{ActionSpace, Discrete, ObservationSpace, Shape};
use crate::tensor_rank::TensorBatchTypes;
use burn::tensor::Tensor;

mod stacked;
#[cfg(test)]
mod test_support;
#[cfg(feature = "multithreading")]
mod threaded;
mod vectorized;

pub use stacked::{StackedMultiGym, StackedMultiGymError};
#[cfg(feature = "multithreading")]
pub use threaded::{MultithreadedStackedMultiGym, MultithreadedVectorizedGymWrapper};
pub use vectorized::{VectorizedGymError, VectorizedGymWrapper};

/// Unbatched observation item type for an [`ObservationSpace`].
pub type ObservationItem<S> = <<S as ObservationSpace>::Batch as ObservationBatch>::Item;

/// A single reinforcement-learning environment with unbatched observations and actions.
/// Rank `A` describes action batches, and `PrevRank` determines each single action tensor type.
/// Observations use [`ObservationBatch::Item`] from [`Self::ObservationSpace`].
/// `I` is reset and transition metadata; environments without metadata use `()`.
pub trait Gym<I = (), const A: usize = 2> {
    type Error;

    type ActionSpace: ActionSpace<A>;
    type ObservationSpace: ObservationSpace;

    /// Steps with unbatched `action_shape`, one rank below `A`; scalar actions use `[1]`.
    /// Returns an unbatched observation, a scalar reward, and host flags.
    /// The environment defines supported dtypes and devices; CPU environments require CPU actions.
    fn step(
        &mut self,
        action: <Self::ActionSpace as TensorBatchTypes>::Item,
    ) -> Result<StepInfo<I, ObservationItem<Self::ObservationSpace>>, Self::Error>;

    /// Resets to an unbatched observation matching the observation space.
    /// The environment defines observation kind, dtype, and device.
    fn reset(
        &mut self,
    ) -> Result<ResetInfo<I, ObservationItem<Self::ObservationSpace>>, Self::Error>;

    fn action_space(&self) -> Self::ActionSpace;

    fn observation_space(&self) -> Self::ObservationSpace;
}

/// A gym whose whole state can be saved and restored.
/// After `set_state(&s)`, stepping with the same actions reproduces the transitions
/// that followed the `save_state()` that returned `s`, RNG included.
pub trait PerfectStateGym<I = (), const A: usize = 2>: Gym<I, A> {
    type State: Clone;

    /// Saves all mutable environment state, including its random-number generator.
    fn save_state(&self) -> Result<Self::State, Self::Error>;

    /// Restores all mutable environment state saved earlier.
    fn set_state(&mut self, state: &Self::State) -> Result<(), Self::Error>;
}

/// An ordered batch of environment slots with native tensors.
/// Slots may be independent environments or coupled players in one world.
/// Implementations keep batch order and size fixed. Auto-reset implementations retain terminal observations.
/// `A` is the action batch rank; observation batches and terminal items come from [`Self::ObservationSpace`].
pub trait MultiGym<I = (), const A: usize = 2> {
    type Error;

    type ActionSpace: ActionSpace<A>;
    type ObservationSpace: ObservationSpace;

    /// Steps with `[num_envs, ...action_shape]` of rank `A` in the action space's kind.
    /// Returns batched observations and rewards `[num_envs, 1]`.
    /// Callers must follow the environment's dtype and device requirements.
    fn step(
        &mut self,
        action: <Self::ActionSpace as TensorBatchTypes>::Batch,
    ) -> Result<MultiGymStepInfo<I, <Self::ObservationSpace as ObservationSpace>::Batch>, Self::Error>;

    fn action_space(&self) -> Self::ActionSpace;

    fn observation_space(&self) -> Self::ObservationSpace;

    fn num_envs(&self) -> usize;

    /// Resets all slots and returns an observation batch for all `num_envs` slots.
    /// The environment defines observation dtype and device. Reset before the first step.
    fn reset(&mut self)
    -> Result<<Self::ObservationSpace as ObservationSpace>::Batch, Self::Error>;
}

/// A batch whose slots can each be saved and restored independently.
/// After `set_state(slot, &s)`, stepping with the same actions reproduces that slot's transitions
/// that followed the `save_state(slot)` that returned `s`, RNG included. Other slots are unaffected.
pub trait PerfectStateMultiGym<I = (), const A: usize = 2>: MultiGym<I, A> {
    type State: Clone;

    /// Saves all mutable state of one slot, including its random-number generator.
    fn save_state(&self, slot: usize) -> Result<Self::State, Self::Error>;

    /// Restores one slot's state saved earlier; other slots keep their current state.
    fn set_state(&mut self, slot: usize, state: &Self::State) -> Result<(), Self::Error>;
}

/// A discrete-action gym that reports which actions are legal in its current state.
pub trait LegalActionsGym<I = ()>: Gym<I, 2, ActionSpace = Discrete> {
    /// Returns legal action indices in ascending order, each below the action count.
    fn legal_actions(&self) -> Result<Vec<usize>, Self::Error>;
}

/// A discrete-action batch whose slots each report the legal actions of their current state.
pub trait LegalActionsMultiGym<I = ()>: MultiGym<I, 2, ActionSpace = Discrete> {
    /// Returns one slot's legal action indices in ascending order, each below the action count.
    fn legal_actions(&self, slot: usize) -> Result<Vec<usize>, Self::Error>;
}

/// An unbatched observation `T` and environment metadata; scalar tensor observations use `Tensor<1>` with shape `[1]`.
/// Layout, dtype, and device follow the environment's observation space.
#[derive(Debug, Clone)]
pub struct ResetInfo<I = (), T = Tensor<1>> {
    pub observation: T,
    pub info: I,
}

/// One transition with an unbatched observation `T`; scalar tensor observations have shape `[1]`.
/// Reward and termination/truncation flags are host values. Layout, dtype, and device follow the environment.
#[derive(Debug, Clone)]
pub struct StepInfo<I = (), T = Tensor<1>> {
    pub observation: T,
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub info: I,
}

/// Batched transition results in environment-slot order.
/// `B` is the batched observation type and `B::Item` is the unbatched terminal observation type.
/// Rewards are Float `[num_envs, 1]`. Terminal observations share the observation dtype and device.
/// Host metadata and flags contain one entry per slot; `terminated` and `truncated` remain separate.
#[derive(Debug, Clone)]
pub struct MultiGymStepInfo<I = (), B: ObservationBatch = Tensor<2>> {
    pub observations: B,
    pub rewards: Tensor<2>,
    pub infos: Vec<I>,
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
    pub terminal_observations: Vec<Option<B::Item>>,
}

impl<I, B: ObservationBatch> MultiGymStepInfo<I, B> {
    /// Returns `[num_envs, ...observation_shape]` for transition targets.
    /// Replaces reset observations with saved terminal observations, preserving kind, dtype, device, and gradient paths.
    /// Adds the batch axis to unbatched terminal observations; scalar terminals `[1]` become rows `[1, 1]`.
    pub fn transition_next_observations(&self) -> Result<B, ObservationBatchError> {
        let batch_size = self.observations.batch_size();
        if self.terminal_observations.len() != batch_size {
            return Err(ObservationBatchError::BatchSizeMismatch {
                expected: batch_size,
                actual: self.terminal_observations.len(),
            });
        }
        let replacements = self
            .terminal_observations
            .iter()
            .enumerate()
            .filter_map(|(index, observation)| observation.as_ref().map(|obs| (index, obs.clone())))
            .collect();
        self.observations.clone().replace_rows(replacements)
    }
}

struct GymBatchMetadata {
    num_envs: usize,
    observation_shape: Shape,
    action_shape: Shape,
}

/// Collects slot count and item shapes so stacked gyms can check group compatibility and assign batch rows.
fn batch_metadata<G, I, const A: usize>(gym: &G) -> GymBatchMetadata
where
    G: MultiGym<I, A>,
{
    GymBatchMetadata {
        num_envs: gym.num_envs(),
        observation_shape: gym.observation_space().shape(),
        action_shape: gym.action_space().shape(),
    }
}

/// Checks nonempty groups and matching item shapes, then returns cumulative row boundaries for splitting actions and combining observations.
fn batch_offsets<E>(
    groups: &[GymBatchMetadata],
    observation_shape: &Shape,
    action_shape: &Shape,
) -> Result<Vec<usize>, StackedMultiGymError<E>> {
    if groups.is_empty() {
        return Err(StackedMultiGymError::Empty);
    }
    let mut offsets = Vec::with_capacity(groups.len() + 1);
    offsets.push(0);
    let mut total = 0;
    for (gym_index, group) in groups.iter().enumerate() {
        if group.num_envs == 0 {
            return Err(StackedMultiGymError::EmptyInner { gym_index });
        }
        if group.observation_shape != *observation_shape {
            return Err(StackedMultiGymError::IncompatibleObservationShape {
                gym_index,
                expected: observation_shape.clone(),
                actual: group.observation_shape.clone(),
            });
        }
        if group.action_shape != *action_shape {
            return Err(StackedMultiGymError::IncompatibleActionShape {
                gym_index,
                expected: action_shape.clone(),
                actual: group.action_shape.clone(),
            });
        }
        total += group.num_envs;
        offsets.push(total);
    }
    Ok(offsets)
}

fn group_size(group_offsets: &[usize], gym_index: usize) -> usize {
    group_offsets[gym_index + 1] - group_offsets[gym_index]
}

fn validate_group_observation_shape<B: ObservationBatch, E>(
    gym_index: usize,
    field: &'static str,
    observation: &B,
    group_size: usize,
    expected_item_shape: &Shape,
) -> Result<(), StackedMultiGymError<E>> {
    let actual_item_shape = observation.item_shape();
    let actual_batch_size = observation.batch_size();
    match (expected_item_shape, &actual_item_shape) {
        (Shape::Leaf(expected_axes), Shape::Leaf(actual_axes)) => {
            let mut expected = Vec::with_capacity(expected_axes.len() + 1);
            expected.push(group_size);
            expected.extend_from_slice(expected_axes);
            let mut actual = Vec::with_capacity(actual_axes.len() + 1);
            actual.push(actual_batch_size);
            actual.extend_from_slice(actual_axes);
            validate_output_shape(gym_index, field, &actual, expected)
        }
        _ => {
            validate_output_shape(gym_index, field, &[actual_batch_size], vec![group_size])?;
            if actual_item_shape != *expected_item_shape {
                return Err(StackedMultiGymError::IncompatibleObservationShape {
                    gym_index,
                    expected: expected_item_shape.clone(),
                    actual: actual_item_shape,
                });
            }
            Ok(())
        }
    }
}

/// Validates group output shapes and metadata lengths, then concatenates observations and rewards in group order.
/// Output tensor kinds, dtypes, devices, and gradients are preserved.
fn combine_steps<I, B: ObservationBatch, E>(
    steps: Vec<MultiGymStepInfo<I, B>>,
    group_offsets: &[usize],
    observation_shape: &Shape,
) -> Result<MultiGymStepInfo<I, B>, StackedMultiGymError<E>> {
    for (gym_index, step) in steps.iter().enumerate() {
        let group_size = group_size(group_offsets, gym_index);
        validate_group_observation_shape(
            gym_index,
            "observations",
            &step.observations,
            group_size,
            observation_shape,
        )?;
        validate_output_shape(
            gym_index,
            "rewards",
            &step.rewards.dims(),
            vec![group_size, 1],
        )?;
        validate_output_shape(gym_index, "infos", &[step.infos.len()], vec![group_size])?;
        validate_output_shape(
            gym_index,
            "terminated",
            &[step.terminated.len()],
            vec![group_size],
        )?;
        validate_output_shape(
            gym_index,
            "truncated",
            &[step.truncated.len()],
            vec![group_size],
        )?;
        validate_output_shape(
            gym_index,
            "terminal observations",
            &[step.terminal_observations.len()],
            vec![group_size],
        )?;
    }
    Ok(combine_step_outputs(steps)?)
}

/// Concatenates observation batches and rewards `[group_size, 1]` from validated groups.
fn combine_step_outputs<I, B: ObservationBatch>(
    steps: Vec<MultiGymStepInfo<I, B>>,
) -> Result<MultiGymStepInfo<I, B>, ObservationBatchError> {
    let count = steps.iter().map(|step| step.infos.len()).sum();
    let mut observations = Vec::with_capacity(steps.len());
    let mut rewards = Vec::with_capacity(steps.len());
    let mut infos = Vec::with_capacity(count);
    let mut terminated = Vec::with_capacity(count);
    let mut truncated = Vec::with_capacity(count);
    let mut terminal_observations = Vec::with_capacity(count);
    for step in steps {
        observations.push(step.observations);
        rewards.push(step.rewards);
        infos.extend(step.infos);
        terminated.extend(step.terminated);
        truncated.extend(step.truncated);
        terminal_observations.extend(step.terminal_observations);
    }
    Ok(MultiGymStepInfo {
        observations: ObservationBatch::cat(observations)?,
        rewards: Tensor::cat(rewards, 0),
        infos,
        terminated,
        truncated,
        terminal_observations,
    })
}

fn validate_output_shape<E>(
    gym_index: usize,
    field: &'static str,
    actual: &[usize],
    expected: Vec<usize>,
) -> Result<(), StackedMultiGymError<E>> {
    if actual != expected {
        return Err(StackedMultiGymError::InvalidOutputShape {
            gym_index,
            field,
            expected,
            actual: actual.to_vec(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Bool, DType, Device, Int};

    #[test]
    fn scalar_terminal_observations_use_one_element_tensors() {
        let device = Device::flex();
        let step = MultiGymStepInfo::<(), Tensor<2, Int>> {
            observations: Tensor::from_data([[8u64], [9]], (&device, DType::U64)),
            rewards: Tensor::zeros([2, 1], &device),
            infos: vec![(); 2],
            terminated: vec![true, false],
            truncated: vec![false; 2],
            terminal_observations: vec![
                Some(Tensor::from_data([3u64], (&device, DType::U64))),
                None,
            ],
        };
        let targets = step.transition_next_observations().unwrap();
        assert_eq!(targets.dims(), [2, 1]);
        assert_eq!(targets.dtype(), DType::U64);
        assert_eq!(targets.into_data().try_to_vec::<u64>().unwrap(), vec![3, 9]);
    }

    #[test]
    fn boolean_scalar_terminals_replace_complete_batch_rows() {
        let device = Device::flex();
        let step = MultiGymStepInfo::<(), Tensor<2, Bool>> {
            observations: Tensor::from_data([[true], [true]], &device),
            rewards: Tensor::zeros([2, 1], &device),
            infos: vec![(); 2],
            terminated: vec![true, false],
            truncated: vec![false; 2],
            terminal_observations: vec![Some(Tensor::from_data([false], &device)), None],
        };
        let observations = step.transition_next_observations().unwrap();
        assert_eq!(observations.dims(), [2, 1]);
        assert_eq!(
            observations.into_data().try_to_vec::<bool>().unwrap(),
            [false, true]
        );
    }

    #[test]
    fn boolean_terminal_observations_replace_true_reset_values() {
        let step = MultiGymStepInfo::<(), Tensor<2, Bool>> {
            observations: Tensor::from_data([[true, true], [true, false]], &Device::flex()),
            rewards: Tensor::zeros([2, 1], &Device::flex()),
            infos: vec![(); 2],
            terminated: vec![true, false],
            truncated: vec![false; 2],
            terminal_observations: vec![
                Some(Tensor::from_data([false, false], &Device::flex())),
                None,
            ],
        };
        assert_eq!(
            step.transition_next_observations()
                .unwrap()
                .into_data()
                .iter::<bool>()
                .collect::<Vec<_>>(),
            vec![false, false, true, false]
        );
    }

    #[test]
    fn transition_next_observations_rejects_mismatched_terminal_slot_count() {
        let device = Device::flex();
        for terminal_observations in [
            vec![Some(Tensor::from_data([1.0f32], &device))],
            vec![Some(Tensor::from_data([1.0f32], &device)), None, None],
            vec![None, None, Some(Tensor::from_data([1.0f32], &device))],
        ] {
            let expected_len = terminal_observations.len();
            let step = MultiGymStepInfo::<(), Tensor<2>> {
                observations: Tensor::zeros([2, 1], &device),
                rewards: Tensor::zeros([2, 1], &device),
                infos: vec![(); 2],
                terminated: vec![false; 2],
                truncated: vec![false; 2],
                terminal_observations,
            };
            assert!(matches!(
                step.transition_next_observations(),
                Err(ObservationBatchError::BatchSizeMismatch {
                    expected: 2,
                    actual
                }) if actual == expected_len
            ));
        }
    }

    #[derive(Clone)]
    struct TupleTestGym {
        step_count: u8,
        offset: f32,
        device: Device,
    }

    impl TupleTestGym {
        fn new(offset: f32, device: Device) -> Self {
            Self {
                step_count: 0,
                offset,
                device,
            }
        }

        fn make_obs(&self, count: u8) -> (Tensor<1>, Tensor<1, Int>) {
            (
                Tensor::from_data([self.offset, f32::from(count)], (&self.device, DType::F32)),
                Tensor::from_data([count], (&self.device, DType::U8)),
            )
        }
    }

    impl Gym<(), 2> for TupleTestGym {
        type Error = std::convert::Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = (crate::spaces::BoxSpace<2>, Discrete);

        /// Steps with scalar action `[1]` and returns a tuple observation `([2], [1])`.
        fn step(
            &mut self,
            _action: Tensor<1, Int>,
        ) -> Result<StepInfo<(), ObservationItem<Self::ObservationSpace>>, Self::Error> {
            self.step_count += 1;
            let terminated = self.step_count >= 2;
            Ok(StepInfo {
                observation: self.make_obs(self.step_count),
                reward: 1.0,
                terminated,
                truncated: false,
                info: (),
            })
        }

        fn reset(
            &mut self,
        ) -> Result<ResetInfo<(), ObservationItem<Self::ObservationSpace>>, Self::Error> {
            self.step_count = 0;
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
                crate::spaces::BoxSpace::new_with_universal_bounds(
                    [1, 2],
                    -100.0,
                    100.0,
                    &self.device,
                ),
                Discrete::new(10).unwrap(),
            )
        }
    }

    #[test]
    #[allow(deprecated)]
    fn tuple_observations_flow_through_vectorized_stacked_and_device_wrappers() {
        let env_device = Device::flex();
        let agent_device = Device::ndarray();

        let vec_gym_a = VectorizedGymWrapper::new(vec![
            TupleTestGym::new(10.0, env_device.clone()),
            TupleTestGym::new(20.0, env_device.clone()),
        ])
        .unwrap();
        let vec_gym_b = VectorizedGymWrapper::new(vec![
            TupleTestGym::new(30.0, env_device.clone()),
            TupleTestGym::new(40.0, env_device.clone()),
        ])
        .unwrap();
        let stacked = StackedMultiGym::new(vec![vec_gym_a, vec_gym_b]).unwrap();
        let mut device_gym = crate::wrappers::DeviceMultiGymWrapper::new(
            stacked,
            env_device.clone(),
            agent_device.clone(),
        );

        let obs_space = device_gym.observation_space();
        assert_eq!(
            obs_space.shape(),
            Shape::Tuple(vec![Shape::Leaf(vec![2]), Shape::Leaf(vec![1])])
        );

        let reset_obs = device_gym.reset().unwrap();
        assert!(obs_space.contains(&reset_obs));
        assert_eq!(reset_obs.device(), agent_device);
        assert_eq!(reset_obs.1.dtype(), DType::U8);
        assert_eq!(reset_obs.1.try_to_vec_as::<u8>().unwrap(), vec![0, 0, 0, 0]);

        let actions = Tensor::<2, Int>::zeros([4, 1], &agent_device);
        let step1 = device_gym.step(actions.clone()).unwrap();
        assert!(obs_space.contains(&step1.observations));
        assert_eq!(
            step1.observations.1.try_to_vec_as::<u8>().unwrap(),
            vec![1, 1, 1, 1]
        );

        // Step 2 terminates and auto-resets: observations are reset (0), terminals are 2.
        let step2 = device_gym.step(actions).unwrap();
        assert!(step2.terminated.iter().all(|&done| done));
        assert_eq!(step2.observations.device(), agent_device);
        assert_eq!(step2.observations.1.dtype(), DType::U8);
        assert_eq!(
            step2.observations.1.try_to_vec_as::<u8>().unwrap(),
            vec![0, 0, 0, 0]
        );
        let transition_obs = step2.transition_next_observations().unwrap();
        assert!(obs_space.contains(&transition_obs));
        assert_eq!(transition_obs.device(), agent_device);
        assert_eq!(transition_obs.1.dtype(), DType::U8);
        assert_eq!(
            transition_obs.0.try_to_vec_as::<f32>().unwrap(),
            vec![10.0, 2.0, 20.0, 2.0, 30.0, 2.0, 40.0, 2.0]
        );
        assert_eq!(
            transition_obs.1.try_to_vec_as::<u8>().unwrap(),
            vec![2, 2, 2, 2]
        );
    }

    #[cfg(feature = "multithreading")]
    #[test]
    fn tuple_observations_flow_through_threaded_wrappers() {
        let device = Device::flex();
        let obs_space = (
            crate::spaces::BoxSpace::new_with_universal_bounds([1, 2], -100.0, 100.0, &device),
            Discrete::new(10).unwrap(),
        );
        let action_space = Discrete::new(2).unwrap();

        let d1 = device.clone();
        let d2 = device.clone();
        let mut threaded_vec = MultithreadedVectorizedGymWrapper::new(
            vec![
                Box::new(move || TupleTestGym::new(1.0, d1)) as Box<dyn FnOnce() -> _ + Send>,
                Box::new(move || TupleTestGym::new(2.0, d2)),
            ],
            obs_space.clone(),
            action_space.clone(),
        )
        .unwrap();
        let reset_obs = threaded_vec.reset().unwrap();
        assert_eq!(reset_obs.batch_size(), 2);
        assert_eq!(reset_obs.1.dtype(), DType::U8);
        let actions = Tensor::<2, Int>::zeros([2, 1], &device);
        let _ = threaded_vec.step(actions.clone()).unwrap();
        let step2 = threaded_vec.step(actions).unwrap();
        let transition_obs = step2.transition_next_observations().unwrap();
        assert_eq!(transition_obs.1.try_to_vec_as::<u8>().unwrap(), vec![2, 2]);

        let d3 = device.clone();
        let d4 = device.clone();
        let mut threaded_stacked = MultithreadedStackedMultiGym::new(
            vec![
                Box::new(move || {
                    VectorizedGymWrapper::new(vec![TupleTestGym::new(5.0, d3)]).unwrap()
                }) as Box<dyn FnOnce() -> _ + Send>,
                Box::new(move || {
                    VectorizedGymWrapper::new(vec![TupleTestGym::new(6.0, d4)]).unwrap()
                }),
            ],
            obs_space,
            action_space,
        )
        .unwrap();
        let _ = threaded_stacked.reset().unwrap();
        let stacked_actions = Tensor::<2, Int>::zeros([2, 1], &device);
        let _ = threaded_stacked.step(stacked_actions.clone()).unwrap();
        let stacked_step2 = threaded_stacked.step(stacked_actions).unwrap();
        let stacked_transition = stacked_step2.transition_next_observations().unwrap();
        assert_eq!(
            stacked_transition.0.try_to_vec_as::<f32>().unwrap(),
            vec![5.0, 2.0, 6.0, 2.0]
        );
        assert_eq!(
            stacked_transition.1.try_to_vec_as::<u8>().unwrap(),
            vec![2, 2]
        );
    }
}
