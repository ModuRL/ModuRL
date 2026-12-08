use crate::observation_batch::{ObservationBatch, ObservationBatchError};
use crate::spaces::{ActionSpace, Discrete, ObservationSpace, Shape};
use crate::tensor_rank::{PrevRank, TensorBatchTypes};
use burn::tensor::{
    DType, IndexingUpdateOp, Int, Slice, Tensor, TensorData,
    kind::{Autodiff, Kind},
};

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

impl<I, const O: usize, const U: usize, K: Autodiff> MultiGymStepInfo<I, Tensor<O, K>>
where
    Tensor<O, K>: PrevRank<Prev = Tensor<U, K>>,
{
    /// Returns `[num_envs, ...observation_shape]` of rank `O` for transition targets.
    /// Replaces reset observations with saved terminal observations, preserving kind, dtype, device, and gradient paths.
    /// Adds the batch axis to unbatched terminal observations; scalar terminals `[1]` become rows `[1, 1]`.
    pub fn transition_next_observations(&self) -> Tensor<O, K> {
        let mut observations = self.observations.clone();
        let mut indices = Vec::new();
        let mut terminals = Vec::new();
        for (index, observation) in self.terminal_observations.iter().enumerate() {
            if let Some(observation) = observation {
                indices.push(index as i64);
                terminals.push(observation.clone());
            }
        }
        if !indices.is_empty() {
            if const { matches!(K::KIND, Kind::Bool) } {
                // Boolean indexed updates support OR, so replace terminal rows through native slice assignment.
                for (index, terminal) in indices.into_iter().zip(terminals) {
                    let start = index as usize;
                    let mut terminal_batch_shape = observations.dims();
                    terminal_batch_shape[0] = 1;
                    observations = observations.slice_assign(
                        [Slice::from(start..start + 1)],
                        terminal.reshape(terminal_batch_shape),
                    );
                }
            } else {
                let count = indices.len();
                let rows = Tensor::<1, Int>::from_data(
                    TensorData::new(indices, [count]),
                    (&observations.device(), DType::I64),
                );
                observations = observations.select_assign(
                    0,
                    rows,
                    Tensor::stack(terminals, 0),
                    IndexingUpdateOp::Assign,
                );
            }
        }
        observations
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
    use burn::tensor::{Bool, Device};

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
        let targets = step.transition_next_observations();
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
        let observations = step.transition_next_observations();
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
                .into_data()
                .iter::<bool>()
                .collect::<Vec<_>>(),
            vec![false, false, true, false]
        );
    }
}
