//! Environment-independent wrappers for [`crate::gym::Gym`].
//!
//! The modules group observation transformations, reward transformations, and episode controls.

use crate::observation_batch::{ObservationBatch, ObservationBatchError};
use crate::tensor_rank::TensorBatchTypes;
use burn::tensor::{Device, Int, Tensor, kind::Basic};
use std::convert::Infallible;

use crate::{
    gym::{LegalActionsMultiGym, MultiGym, MultiGymStepInfo, PerfectStateMultiGym},
    spaces::{ActionSpace, ObservationSpace},
};

/// Reports an environment failure or a caller-defined mapping failure.
#[derive(Debug, thiserror::Error)]
pub enum TensorMapMultiGymError<E, M = Infallible> {
    #[error("observation batching failed: {0}")]
    ObservationBatch(#[from] ObservationBatchError),
    #[error("wrapped gym error: {0}")]
    Gym(#[source] E),
    #[error("tensor mapping failed: {0}")]
    Mapping(#[source] M),
}

/// Maps batched actions before dispatch. Reset, outputs, and space descriptions pass through unchanged.
pub struct InputMapMultiGymWrapper<G, F> {
    gym: G,
    map_input: F,
}

impl<G, F> InputMapMultiGymWrapper<G, F> {
    /// Creates a callback for rank-`A` actions `[num_envs, ...action_shape]` in the inner action kind.
    /// The callback must preserve the layout and meet the inner gym's dtype and device requirements.
    pub fn new<I, E, const A: usize>(gym: G, map_input: F) -> Self
    where
        G: MultiGym<I, A>,
        F: FnMut(
            Tensor<A, <G::ActionSpace as TensorBatchTypes>::Kind>,
        ) -> Result<Tensor<A, <G::ActionSpace as TensorBatchTypes>::Kind>, E>,
    {
        Self { gym, map_input }
    }

    pub fn inner(&self) -> &G {
        &self.gym
    }

    pub fn inner_mut(&mut self) -> &mut G {
        &mut self.gym
    }

    pub fn into_inner(self) -> G {
        self.gym
    }
}

impl<G, F, I, E, const A: usize> MultiGym<I, A> for InputMapMultiGymWrapper<G, F>
where
    G: MultiGym<I, A>,
    F: FnMut(
        <G::ActionSpace as TensorBatchTypes>::Batch,
    ) -> Result<<G::ActionSpace as TensorBatchTypes>::Batch, E>,
{
    type Error = TensorMapMultiGymError<G::Error, E>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Maps rank-`A` actions `[num_envs, ...action_shape]` and forwards the inner gym's observations.
    /// Rewards keep `[num_envs, 1]`. Output kinds, dtypes, and devices remain unchanged.
    fn step(
        &mut self,
        action: <G::ActionSpace as TensorBatchTypes>::Batch,
    ) -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, Self::Error>
    {
        let action = (self.map_input)(action).map_err(TensorMapMultiGymError::Mapping)?;
        self.gym.step(action).map_err(TensorMapMultiGymError::Gym)
    }

    /// Returns unchanged reset observations in the inner kind, dtype, and device.
    fn reset(&mut self) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        self.gym.reset().map_err(TensorMapMultiGymError::Gym)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.gym.action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.gym.observation_space()
    }

    fn num_envs(&self) -> usize {
        self.gym.num_envs()
    }
}

impl<G, F, I, E, const A: usize> PerfectStateMultiGym<I, A> for InputMapMultiGymWrapper<G, F>
where
    G: PerfectStateMultiGym<I, A>,
    F: FnMut(
        <G::ActionSpace as TensorBatchTypes>::Batch,
    ) -> Result<<G::ActionSpace as TensorBatchTypes>::Batch, E>,
{
    type State = G::State;

    fn save_state(&self, slot: usize) -> Result<Self::State, Self::Error> {
        self.gym
            .save_state(slot)
            .map_err(TensorMapMultiGymError::Gym)
    }

    fn set_state(&mut self, slot: usize, state: &Self::State) -> Result<(), Self::Error> {
        self.gym
            .set_state(slot, state)
            .map_err(TensorMapMultiGymError::Gym)
    }
}

impl<G, F, I, E> LegalActionsMultiGym<I> for InputMapMultiGymWrapper<G, F>
where
    G: LegalActionsMultiGym<I>,
    F: FnMut(
        <G::ActionSpace as TensorBatchTypes>::Batch,
    ) -> Result<<G::ActionSpace as TensorBatchTypes>::Batch, E>,
{
    fn legal_actions(&self, slot: usize) -> Result<Vec<usize>, Self::Error> {
        self.gym
            .legal_actions(slot)
            .map_err(TensorMapMultiGymError::Gym)
    }
}

/// Maps each reset or complete step output with one callback invocation.
/// Actions and space descriptions pass through unchanged. Callbacks must keep observations consistent with the declared space.
pub struct OutputMapMultiGymWrapper<G, FReset, FStep> {
    gym: G,
    map_reset: FReset,
    map_step: FStep,
}

impl<G, FReset, FStep> OutputMapMultiGymWrapper<G, FReset, FStep> {
    /// Creates callbacks for batched reset observations and complete step results.
    /// Step callbacks also receive rewards `[num_envs, 1]` and unbatched terminal observations.
    /// Callbacks must preserve layouts and native kinds; they control output dtypes and devices.
    pub fn new<I, E, const A: usize>(gym: G, map_reset: FReset, map_step: FStep) -> Self
    where
        G: MultiGym<I, A>,
        FReset: FnMut(
            <G::ObservationSpace as ObservationSpace>::Batch,
        ) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, E>,
        FStep: FnMut(
            MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>,
        ) -> Result<
            MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>,
            E,
        >,
    {
        Self {
            gym,
            map_reset,
            map_step,
        }
    }

    pub fn inner(&self) -> &G {
        &self.gym
    }

    pub fn inner_mut(&mut self) -> &mut G {
        &mut self.gym
    }

    pub fn into_inner(self) -> G {
        self.gym
    }
}

impl<G, FReset, FStep, I, E, const A: usize> MultiGym<I, A>
    for OutputMapMultiGymWrapper<G, FReset, FStep>
where
    G: MultiGym<I, A>,
    FReset: FnMut(
        <G::ObservationSpace as ObservationSpace>::Batch,
    ) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, E>,
    FStep:
        FnMut(
            MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>,
        )
            -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, E>,
{
    type Error = TensorMapMultiGymError<G::Error, E>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Forwards rank-`A` actions `[num_envs, ...action_shape]` and maps the complete step result.
    /// Rewards retain `[num_envs, 1]`, and terminal observations remain unbatched.
    fn step(
        &mut self,
        action: <G::ActionSpace as TensorBatchTypes>::Batch,
    ) -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, Self::Error>
    {
        let step = self.gym.step(action).map_err(TensorMapMultiGymError::Gym)?;
        (self.map_step)(step).map_err(TensorMapMultiGymError::Mapping)
    }

    /// Maps reset observation batches without changing the layout or kind.
    fn reset(&mut self) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        let observations = self.gym.reset().map_err(TensorMapMultiGymError::Gym)?;
        (self.map_reset)(observations).map_err(TensorMapMultiGymError::Mapping)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.gym.action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.gym.observation_space()
    }

    fn num_envs(&self) -> usize {
        self.gym.num_envs()
    }
}

impl<G, FReset, FStep, I, E, const A: usize> PerfectStateMultiGym<I, A>
    for OutputMapMultiGymWrapper<G, FReset, FStep>
where
    G: PerfectStateMultiGym<I, A>,
    FReset: FnMut(
        <G::ObservationSpace as ObservationSpace>::Batch,
    ) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, E>,
    FStep:
        FnMut(
            MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>,
        )
            -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, E>,
{
    type State = G::State;

    fn save_state(&self, slot: usize) -> Result<Self::State, Self::Error> {
        self.gym
            .save_state(slot)
            .map_err(TensorMapMultiGymError::Gym)
    }

    fn set_state(&mut self, slot: usize, state: &Self::State) -> Result<(), Self::Error> {
        self.gym
            .set_state(slot, state)
            .map_err(TensorMapMultiGymError::Gym)
    }
}

impl<G, FReset, FStep, I, E> LegalActionsMultiGym<I> for OutputMapMultiGymWrapper<G, FReset, FStep>
where
    G: LegalActionsMultiGym<I>,
    FReset: FnMut(
        <G::ObservationSpace as ObservationSpace>::Batch,
    ) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, E>,
    FStep:
        FnMut(
            MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>,
        )
            -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, E>,
{
    fn legal_actions(&self, slot: usize) -> Result<Vec<usize>, Self::Error> {
        self.gym
            .legal_actions(slot)
            .map_err(TensorMapMultiGymError::Gym)
    }
}

/// Transfers batched observations and unbatched terminal observations to `device` in one packed batch.
fn transfer_batched_observations<I, B: ObservationBatch>(
    step: &mut MultiGymStepInfo<I, B>,
    device: &Device,
) -> Result<(), ObservationBatchError> {
    if step.observations.is_on_device(device)
        && step
            .terminal_observations
            .iter()
            .flatten()
            .all(|obs| B::item_is_on_device(obs, device))
    {
        return Ok(());
    }
    let count = step.observations.batch_size();
    let terminals: Vec<_> = step
        .terminal_observations
        .iter()
        .flatten()
        .cloned()
        .collect();
    if terminals.is_empty() {
        step.observations = step.observations.clone().to_device(device);
        return Ok(());
    }
    // Pack terminal rows with current observations so one transfer supplies both next-observation layouts.
    let packed = ObservationBatch::cat(vec![step.observations.clone(), B::stack(terminals)?])?;
    let packed = packed.to_device(device);
    step.observations = packed.slice_rows(0..count)?;
    for (offset, observation) in step.terminal_observations.iter_mut().flatten().enumerate() {
        *observation = packed.row(count + offset)?;
    }
    Ok(())
}

/// Transfers actions to the environment device and observations and rewards to the agent device.
/// Space descriptions stay on the inner gym's device. CPU simulators can keep their own RNG placement.
pub struct DeviceMultiGymWrapper<G> {
    gym: G,
    environment_device: Device,
    agent_device: Device,
}

impl<G> DeviceMultiGymWrapper<G> {
    pub fn new(gym: G, environment_device: Device, agent_device: Device) -> Self {
        Self {
            gym,
            environment_device,
            agent_device,
        }
    }

    pub fn inner(&self) -> &G {
        &self.gym
    }

    pub fn inner_mut(&mut self) -> &mut G {
        &mut self.gym
    }

    pub fn into_inner(self) -> G {
        self.gym
    }
}

impl<G, I, const A: usize, AK: Basic> MultiGym<I, A> for DeviceMultiGymWrapper<G>
where
    G: MultiGym<I, A>,
    G::ActionSpace: ActionSpace<A, Kind = AK>,
{
    type Error = TensorMapMultiGymError<G::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Transfers rank-`A` actions `[num_envs, ...action_shape]` to the environment device.
    /// Returns observations, rewards `[num_envs, 1]`, and unbatched terminal observations on the agent device.
    /// Preserves tensor kinds, dtypes, item axes, and gradients.
    fn step(
        &mut self,
        action: Tensor<A, AK>,
    ) -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, Self::Error>
    {
        let action = action.to_device(&self.environment_device);
        let mut step = self.gym.step(action).map_err(TensorMapMultiGymError::Gym)?;
        transfer_batched_observations(&mut step, &self.agent_device)?;
        step.rewards = step.rewards.to_device(&self.agent_device);
        Ok(step)
    }

    /// Transfers reset observations to the agent device, preserving kind and dtype.
    fn reset(&mut self) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        Ok(ObservationBatch::to_device(
            self.gym.reset().map_err(TensorMapMultiGymError::Gym)?,
            &self.agent_device,
        ))
    }

    fn num_envs(&self) -> usize {
        self.gym.num_envs()
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.gym.action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.gym.observation_space()
    }
}

impl<G, I, const A: usize, AK: Basic> PerfectStateMultiGym<I, A> for DeviceMultiGymWrapper<G>
where
    G: PerfectStateMultiGym<I, A>,
    G::ActionSpace: ActionSpace<A, Kind = AK>,
{
    type State = G::State;

    fn save_state(&self, slot: usize) -> Result<Self::State, Self::Error> {
        self.gym
            .save_state(slot)
            .map_err(TensorMapMultiGymError::Gym)
    }

    fn set_state(&mut self, slot: usize, state: &Self::State) -> Result<(), Self::Error> {
        self.gym
            .set_state(slot, state)
            .map_err(TensorMapMultiGymError::Gym)
    }
}

impl<G, I> LegalActionsMultiGym<I> for DeviceMultiGymWrapper<G>
where
    G: LegalActionsMultiGym<I>,
    G::ActionSpace: ActionSpace<2, Kind = Int>,
{
    fn legal_actions(&self, slot: usize) -> Result<Vec<usize>, Self::Error> {
        self.gym
            .legal_actions(slot)
            .map_err(TensorMapMultiGymError::Gym)
    }
}

pub mod info;
pub mod normalize;
pub mod observation;
pub mod reward;
pub mod time_limit;

#[cfg(test)]
pub(crate) mod state_test_support;

pub use info::{
    EpisodeStatistics, EpisodeStatisticsInfo, RawRewardInfo, RecordEpisodeStatisticsGym,
    RecordRawRewardGym,
};
pub use normalize::{
    NormalizeObservationGym, NormalizeObservationGymConfigurationError,
    NormalizeObservationGymError, NormalizeObservationGymState, NormalizeRewardGym,
    NormalizeRewardGymConfigurationError, NormalizeRewardGymState, RunningMeanStd,
    RunningMeanStdError,
};
pub(crate) use observation::split_legal_action_mask;
pub use observation::{
    FrameStackGym, FrameStackGymConfigurationError, FrameStackGymError, LegalActionMaskGym,
    LegalActionMaskGymError, MaxAndSkipGym, MaxAndSkipGymConfigurationError, MaxAndSkipGymError,
};
pub use reward::{ClipRewardGym, ClipRewardGymError};
pub use time_limit::{TimeLimitGym, TimeLimitGymConfigurationError};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spaces::BoxSpace;
    use crate::wrappers::state_test_support::{StateTestGym, assert_slot_round_trip};
    use burn::tensor::{Bool, DType, Int, Slice, TensorData};

    #[test]
    fn input_map_multi_gym_preserves_slot_state() {
        assert_slot_round_trip::<_, (), 2>(
            || {
                InputMapMultiGymWrapper::new(
                    crate::gym::VectorizedGymWrapper::new(vec![
                        StateTestGym::new(11),
                        StateTestGym::new(22),
                    ])
                    .unwrap(),
                    |actions: Tensor<2, Int>| Ok::<_, Infallible>(actions),
                )
            },
            Tensor::<2, Int>::zeros([2, 1], &Device::flex()),
            1,
            1,
            4,
        );
    }

    #[test]
    fn output_map_multi_gym_preserves_slot_state() {
        assert_slot_round_trip::<_, (), 2>(
            || {
                OutputMapMultiGymWrapper::new(
                    crate::gym::VectorizedGymWrapper::new(vec![
                        StateTestGym::new(11),
                        StateTestGym::new(22),
                    ])
                    .unwrap(),
                    |observations: Tensor<2>| Ok::<_, Infallible>(observations),
                    |step: MultiGymStepInfo| Ok::<_, Infallible>(step),
                )
            },
            Tensor::<2, Int>::zeros([2, 1], &Device::flex()),
            1,
            1,
            4,
        );
    }

    #[test]
    fn device_multi_gym_preserves_slot_state() {
        assert_slot_round_trip::<_, (), 2>(
            || {
                DeviceMultiGymWrapper::new(
                    crate::gym::VectorizedGymWrapper::new(vec![
                        StateTestGym::new(11),
                        StateTestGym::new(22),
                    ])
                    .unwrap(),
                    Device::flex(),
                    Device::flex(),
                )
            },
            Tensor::<2, Int>::zeros([2, 1], &Device::flex()),
            1,
            1,
            4,
        );
    }

    struct TensorMapTestGym;

    impl MultiGym for TensorMapTestGym {
        type Error = Infallible;
        type ActionSpace = BoxSpace<2>;
        type ObservationSpace = BoxSpace<2>;

        /// Returns Float observations `[2, 3]`, rewards `[2, 1]`, and one terminal observation `[3]` from scalar actions `[2, 1]`.
        fn step(&mut self, action: Tensor<2>) -> Result<MultiGymStepInfo, Self::Error> {
            let actions = action.into_data().try_to_vec::<f32>().unwrap();
            let observations = Tensor::from_data(
                [[2.0, 0.0, actions[0]], [2.0, 1.0, actions[1]]],
                &Device::flex(),
            );
            Ok(MultiGymStepInfo {
                rewards: Tensor::from_data(TensorData::new(actions, [2, 1]), &Device::flex()),
                terminal_observations: vec![
                    None,
                    Some(observations.clone().slice([Slice::from(1..2)]).reshape([3])),
                ],
                observations,
                infos: vec![(), ()],
                terminated: vec![false, true],
                truncated: vec![false, false],
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            BoxSpace::new_unbounded([1, 1], &Device::flex())
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            BoxSpace::new_unbounded([1, 3], &Device::flex())
        }

        fn num_envs(&self) -> usize {
            2
        }

        /// Returns Float reset observations `[2, 3]` on the fixture device.
        fn reset(&mut self) -> Result<Tensor<2>, Self::Error> {
            Ok(Tensor::from_data(
                [[2.0f32, 0.0, -1.0], [2.0, 1.0, -1.0]],
                &Device::flex(),
            ))
        }
    }

    #[derive(Debug, PartialEq, thiserror::Error)]
    #[error("mapping failed: {0}")]
    struct MappingError(&'static str);

    #[test]
    fn output_mapping_receives_one_complete_output_per_operation() {
        let calls = std::cell::RefCell::new(Vec::new());
        let input = InputMapMultiGymWrapper::new(TensorMapTestGym, |action: Tensor<2>| {
            Ok::<_, Infallible>(action * 2.0)
        });
        let mut gym = OutputMapMultiGymWrapper::new(
            input,
            |observations: Tensor<2>| {
                calls.borrow_mut().push("reset");
                Ok::<_, Infallible>(observations + 10.0)
            },
            |mut step: MultiGymStepInfo| {
                calls.borrow_mut().push("step");
                step.observations = step.observations + 10.0;
                for observation in step.terminal_observations.iter_mut().flatten() {
                    *observation = observation.clone() + 10.0;
                }
                Ok(step)
            },
        );
        assert_eq!(
            gym.reset()
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            vec![12.0, 10.0, 9.0, 12.0, 11.0, 9.0]
        );
        let step = gym
            .step(Tensor::from_data([[1.0f32], [2.0]], &Device::flex()))
            .unwrap();
        assert_eq!(
            step.observations.into_data().try_to_vec::<f32>().unwrap(),
            vec![12.0, 10.0, 12.0, 12.0, 11.0, 14.0]
        );
        assert_eq!(
            step.rewards.into_data().try_to_vec::<f32>().unwrap(),
            vec![2.0, 4.0]
        );
        assert_eq!(step.terminated, vec![false, true]);
        assert_eq!(step.truncated, vec![false, false]);
        assert_eq!(step.infos, vec![(), ()]);
        assert!(step.terminal_observations[0].is_none());
        assert_eq!(
            step.terminal_observations[1]
                .clone()
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            vec![12.0, 11.0, 14.0]
        );
        assert_eq!(*calls.borrow(), vec!["reset", "step"]);
    }

    #[test]
    fn mappings_propagate_callback_errors() {
        let mut gym = OutputMapMultiGymWrapper::new(
            TensorMapTestGym,
            |_| Err(MappingError("reset")),
            |_| Err(MappingError("step")),
        );
        assert!(matches!(
            gym.reset(),
            Err(TensorMapMultiGymError::Mapping(MappingError("reset")))
        ));
        assert!(matches!(
            gym.step(Tensor::from_data([[1.0f32], [2.0]], &Device::flex())),
            Err(TensorMapMultiGymError::Mapping(MappingError("step")))
        ));
        let mut gym =
            InputMapMultiGymWrapper::new(TensorMapTestGym, |_| Err(MappingError("input")));
        assert!(matches!(
            gym.step(Tensor::from_data([[1.0f32], [2.0]], &Device::flex())),
            Err(TensorMapMultiGymError::Mapping(MappingError("input")))
        ));
    }

    #[test]
    #[allow(deprecated)]
    fn device_wrapper_transfers_reset_step_and_terminal_observations() {
        let environment_device = Device::flex();
        let agent_device = Device::ndarray();
        assert_ne!(environment_device, agent_device);

        let mut gym =
            DeviceMultiGymWrapper::new(TensorMapTestGym, environment_device, agent_device.clone());
        assert_eq!(gym.reset().unwrap().device(), agent_device);
        let step = gym
            .step(Tensor::from_data([[1.0f32], [2.0]], &agent_device))
            .unwrap();
        assert_eq!(step.observations.device(), agent_device);
        assert_eq!(step.rewards.device(), agent_device);
        assert_eq!(
            step.terminal_observations[1].as_ref().unwrap().device(),
            agent_device
        );
        assert_eq!(
            step.transition_next_observations()
                .unwrap()
                .into_data()
                .try_to_vec::<f32>()
                .unwrap(),
            vec![2.0, 0.0, 1.0, 2.0, 1.0, 2.0]
        );
    }

    #[test]
    #[allow(deprecated)]
    fn device_wrapper_reports_terminal_batch_errors() {
        for observation in [
            Tensor::zeros([4], &Device::flex()),
            Tensor::zeros([3], (&Device::flex(), DType::F64)),
            Tensor::zeros([3], &Device::ndarray()),
        ] {
            let gym = OutputMapMultiGymWrapper::new(
                TensorMapTestGym,
                Ok::<_, Infallible>,
                move |mut step: MultiGymStepInfo| {
                    step.terminal_observations[1] = Some(observation.clone());
                    Ok::<_, Infallible>(step)
                },
            );
            let mut gym = DeviceMultiGymWrapper::new(gym, Device::flex(), Device::ndarray());
            assert!(matches!(
                gym.step(Tensor::zeros([2, 1], &Device::flex())),
                Err(TensorMapMultiGymError::ObservationBatch(_))
            ));
        }
    }

    #[test]
    fn packed_transfer_preserves_scalar_integer_and_boolean_layouts() {
        let device = Device::flex();
        let mut integers = MultiGymStepInfo::<(), Tensor<2, Int>> {
            observations: Tensor::<2, Int>::from_data([[4i32], [5]], &device),
            rewards: Tensor::zeros([2, 1], &device),
            infos: vec![(), ()],
            terminated: vec![false, true],
            truncated: vec![false, false],
            terminal_observations: vec![None, Some(Tensor::from_data([8i32], &device))],
        };
        transfer_batched_observations(&mut integers, &device).unwrap();
        assert_eq!(integers.observations.dims(), [2, 1]);
        assert_eq!(
            integers.terminal_observations[1].as_ref().unwrap().dims(),
            [1]
        );
        assert_eq!(
            integers
                .transition_next_observations()
                .unwrap()
                .into_data()
                .try_to_vec::<i32>()
                .unwrap(),
            vec![4, 8]
        );
        let mut booleans = MultiGymStepInfo::<(), Tensor<2, Bool>> {
            observations: Tensor::<2, Bool>::from_data([[true, false], [false, true]], &device),
            rewards: Tensor::zeros([2, 1], &device),
            infos: vec![(), ()],
            terminated: vec![false, true],
            truncated: vec![false, false],
            terminal_observations: vec![None, Some(Tensor::from_data([true, true], &device))],
        };
        transfer_batched_observations(&mut booleans, &device).unwrap();
        assert_eq!(booleans.observations.dims(), [2, 2]);
        assert_eq!(
            booleans.terminal_observations[1].as_ref().unwrap().dims(),
            [2]
        );
        assert_eq!(
            booleans
                .transition_next_observations()
                .unwrap()
                .into_data()
                .try_to_vec::<bool>()
                .unwrap(),
            vec![true, false, true, true]
        );
    }

    #[test]
    fn packed_transfer_preserves_f64_and_handles_no_terminal_observations() {
        let device = Device::flex();
        let mut step = TensorMapTestGym
            .step(Tensor::zeros([2, 1], &device))
            .unwrap();
        step.observations = step.observations.cast(DType::F64);
        for observation in step.terminal_observations.iter_mut().flatten() {
            *observation = observation.clone().cast(DType::F64);
        }
        transfer_batched_observations(&mut step, &device).unwrap();
        assert_eq!(step.observations.dtype(), DType::F64);
        assert_eq!(
            step.terminal_observations[1].as_ref().unwrap().dtype(),
            DType::F64
        );
        step.terminal_observations = vec![None, None];
        transfer_batched_observations(&mut step, &device).unwrap();
        assert_eq!(step.observations.dims(), [2, 3]);
    }

    #[test]
    #[allow(deprecated)]
    fn packed_transfer_does_not_skip_mixed_device_tuple_observations() {
        let flex = Device::flex();
        let ndarray = Device::ndarray();

        // No terminals: second field on ndarray must still be moved to flex.
        let mut step = MultiGymStepInfo::<(), (Tensor<2>, Tensor<2, Int>)> {
            observations: (
                Tensor::zeros([2, 2], &flex),
                Tensor::from_data([[1u8], [2]], (&ndarray, DType::U8)),
            ),
            rewards: Tensor::zeros([2, 1], &flex),
            infos: vec![(); 2],
            terminated: vec![false; 2],
            truncated: vec![false; 2],
            terminal_observations: vec![None, None],
        };
        transfer_batched_observations(&mut step, &flex).unwrap();
        assert!(step.observations.is_on_device(&flex));
        assert_eq!(step.observations.1.device(), flex);

        // With mixed-device terminal: must not silently succeed with a wrong-device field.
        let mut step_with_terminal = MultiGymStepInfo::<(), (Tensor<2>, Tensor<2, Int>)> {
            observations: (
                Tensor::zeros([2, 2], &flex),
                Tensor::from_data([[1u8], [2]], (&flex, DType::U8)),
            ),
            rewards: Tensor::zeros([2, 1], &flex),
            infos: vec![(); 2],
            terminated: vec![true, false],
            truncated: vec![false; 2],
            terminal_observations: vec![
                Some((
                    Tensor::zeros([2], &flex),
                    Tensor::from_data([9u8], (&ndarray, DType::U8)),
                )),
                None,
            ],
        };
        assert!(matches!(
            transfer_batched_observations(&mut step_with_terminal, &flex),
            Err(ObservationBatchError::DeviceMismatch)
        ));
    }
}

#[cfg(test)]
mod test_support {
    use std::collections::VecDeque;

    use burn::tensor::{Device, Int, Tensor};
    use std::convert::Infallible;

    use crate::{
        gym::{Gym, ResetInfo, StepInfo},
        spaces::{BoxSpace, Discrete},
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct TestInfo {
        pub(super) sequence: u32,
    }

    pub(super) struct TestGym {
        steps: VecDeque<StepInfo<TestInfo>>,
        device: Device,
        reset_count: u32,
    }

    impl TestGym {
        pub(super) fn new(steps: impl IntoIterator<Item = StepInfo<TestInfo>>) -> Self {
            Self {
                steps: steps.into_iter().collect(),
                device: Device::flex(),
                reset_count: 0,
            }
        }

        /// Creates a transition with one scalar Float observation `[1]`.
        pub(super) fn step(
            observation: f32,
            reward: f32,
            terminated: bool,
            truncated: bool,
            sequence: u32,
        ) -> StepInfo<TestInfo> {
            StepInfo {
                observation: Tensor::from_data([observation], &Device::flex()),
                reward,
                terminated,
                truncated,
                info: TestInfo { sequence },
            }
        }
    }

    impl Gym<TestInfo> for TestGym {
        type Error = Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = BoxSpace<2>;

        /// Accepts one scalar Int action `[1]` and returns a scalar Float observation `[1]` on the fixture device.
        fn step(&mut self, _action: Tensor<1, Int>) -> Result<StepInfo<TestInfo>, Self::Error> {
            Ok(self.steps.pop_front().expect("test step script exhausted"))
        }

        /// Returns one scalar Float observation `[1]` on the fixture device.
        fn reset(&mut self) -> Result<ResetInfo<TestInfo>, Self::Error> {
            self.reset_count += 1;
            Ok(ResetInfo {
                observation: Tensor::from_data([100.0 * self.reset_count as f32], &self.device),
                info: TestInfo { sequence: 0 },
            })
        }

        fn action_space(&self) -> Self::ActionSpace {
            Discrete::new(4).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            BoxSpace::new(
                Tensor::from_data([[-10_000.0f32]], &self.device),
                Tensor::from_data([[10_000.0f32]], &self.device),
            )
        }
    }

    /// Creates one scalar Int action `[1]` on the fixture device.
    pub(super) fn action() -> Tensor<1, Int> {
        Tensor::from_data([0i32], &Device::flex())
    }

    /// Reads one scalar Float tensor `[1]` to the host.
    pub(super) fn scalar(tensor: &Tensor<1>) -> f32 {
        tensor.clone().into_scalar::<f32>()
    }
}
