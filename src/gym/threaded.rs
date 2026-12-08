use super::{
    Gym, GymBatchMetadata, MultiGym, MultiGymStepInfo, StackedMultiGymError, VectorizedGymError,
    VectorizedGymWrapper, batch_metadata, batch_offsets, combine_step_outputs, combine_steps,
};
use crate::observation_batch::ObservationBatch;
use crate::spaces::{ActionSpace, ObservationSpace};
use crate::tensor_rank::{NextRank, PrevRank, TensorBatchTypes};
use burn::tensor::{Slice, Tensor, kind::Basic};
use std::{sync::mpsc, thread};

struct WorkerCommand<const A: usize, K: Basic> {
    action: Option<Tensor<A, K>>,
}

enum WorkerResponse<I, B: ObservationBatch, E> {
    Metadata(GymBatchMetadata),
    Step(Box<Result<MultiGymStepInfo<I, B>, E>>),
    Reset(Box<Result<B, E>>),
}

struct GymWorker<I, B: ObservationBatch, E, const A: usize, K: Basic> {
    commands: mpsc::Sender<WorkerCommand<A, K>>,
    responses: mpsc::Receiver<WorkerResponse<I, B, E>>,
}

/// Constructs and owns a MultiGym on a persistent worker thread.
/// Step commands carry actions `[num_envs, ...action_shape]` of rank `A`; responses carry batched observations and rank-2 rewards.
/// Native tensor kinds come from G's spaces. Commands preserve dtype, device, and axis order.
fn start_worker<G, F, I, AK: Basic + 'static, const A: usize>(
    make_gym: F,
) -> GymWorker<I, <G::ObservationSpace as ObservationSpace>::Batch, G::Error, A, AK>
where
    G: MultiGym<I, A> + 'static,
    <G::ObservationSpace as ObservationSpace>::Batch: 'static,
    <<G::ObservationSpace as ObservationSpace>::Batch as ObservationBatch>::Item: 'static,
    G::ActionSpace: ActionSpace<A, Kind = AK>,
    F: FnOnce() -> G + Send + 'static,
    G::Error: Send + 'static,
    I: Send + 'static,
{
    let (commands, command_rx) = mpsc::channel::<WorkerCommand<A, AK>>();
    let (response_tx, responses) = mpsc::channel();
    thread::spawn(move || {
        let mut gym = make_gym();
        if response_tx
            .send(WorkerResponse::Metadata(batch_metadata(&gym)))
            .is_err()
        {
            return;
        }
        while let Ok(command) = command_rx.recv() {
            let response = match command.action {
                Some(action) => WorkerResponse::Step(Box::new(gym.step(action))),
                None => WorkerResponse::Reset(Box::new(gym.reset())),
            };
            if response_tx.send(response).is_err() {
                break;
            }
        }
    });
    GymWorker {
        commands,
        responses,
    }
}

type MultiGymWorker<G, I, const A: usize> = GymWorker<
    I,
    <<G as MultiGym<I, A>>::ObservationSpace as ObservationSpace>::Batch,
    <G as MultiGym<I, A>>::Error,
    A,
    <<G as MultiGym<I, A>>::ActionSpace as TensorBatchTypes>::Kind,
>;

type SingleGymWorker<G, I, const BA: usize> = GymWorker<
    I,
    <<G as Gym<I, BA>>::ObservationSpace as ObservationSpace>::Batch,
    VectorizedGymError<<G as Gym<I, BA>>::Error>,
    BA,
    <<G as Gym<I, BA>>::ActionSpace as TensorBatchTypes>::Kind,
>;

/// Flattens homogeneous MultiGym batches, with one persistent worker per group.
/// Constructors run on their owning threads. Dispatches all groups before waiting and preserves group order.
/// Reset after an error because other groups may have advanced.
pub struct MultithreadedStackedMultiGym<G, I = (), const A: usize = 2>
where
    G: MultiGym<I, A>,
{
    groups: Vec<MultiGymWorker<G, I, A>>,
    group_offsets: Vec<usize>,
    action_space: G::ActionSpace,
    observation_space: G::ObservationSpace,
}

impl<G, I, const A: usize, AK: Basic + 'static> MultithreadedStackedMultiGym<G, I, A>
where
    G: MultiGym<I, A> + 'static,
    <G::ObservationSpace as ObservationSpace>::Batch: 'static,
    <<G::ObservationSpace as ObservationSpace>::Batch as ObservationBatch>::Item: 'static,
    G::ActionSpace: ActionSpace<A, Kind = AK>,
    G::Error: Send + 'static,
    G::ObservationSpace: Clone,
    G::ActionSpace: Clone,
    I: Send + 'static,
{
    /// Starts nonempty groups whose item shapes match the supplied observation and action spaces.
    pub fn new<F>(
        gym_constructors: Vec<F>,
        observation_space: G::ObservationSpace,
        action_space: G::ActionSpace,
    ) -> Result<Self, StackedMultiGymError<G::Error>>
    where
        F: FnOnce() -> G + Send + 'static,
    {
        const {
            assert!(A >= 2, "batched actions require batch and item axes");
        }
        if gym_constructors.is_empty() {
            return Err(StackedMultiGymError::Empty);
        }
        let groups: Vec<_> = gym_constructors.into_iter().map(start_worker).collect();
        let mut metadata = Vec::with_capacity(groups.len());
        for (gym_index, group) in groups.iter().enumerate() {
            match group.responses.recv() {
                Ok(WorkerResponse::Metadata(info)) => metadata.push(info),
                _ => return Err(StackedMultiGymError::WorkerDisconnected { gym_index }),
            }
        }
        let observation_shape = observation_space.shape();
        let action_shape = action_space.shape();
        let group_offsets = batch_offsets(&metadata, &observation_shape, &action_shape)?;
        Ok(Self {
            groups,
            group_offsets,
            action_space,
            observation_space,
        })
    }

    pub fn group_offsets(&self) -> &[usize] {
        &self.group_offsets
    }

    pub fn num_groups(&self) -> usize {
        self.groups.len()
    }
}

impl<G, I, const A: usize, AK: Basic + 'static> MultiGym<I, A>
    for MultithreadedStackedMultiGym<G, I, A>
where
    G: MultiGym<I, A> + 'static,
    <G::ObservationSpace as ObservationSpace>::Batch: 'static,
    <<G::ObservationSpace as ObservationSpace>::Batch as ObservationBatch>::Item: 'static,
    G::ActionSpace: ActionSpace<A, Kind = AK>,
    G::Error: Send + 'static,
    G::ObservationSpace: Clone,
    G::ActionSpace: Clone,
    I: Send + 'static,
{
    type Error = StackedMultiGymError<G::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Splits rank-`A` actions `[total_size, ...action_shape]` into rank-`A` group batches and steps them concurrently.
    /// Returns concatenated observation batches and rewards `[total_size, 1]`.
    /// Validates the action batch, observation batch sizes, and metadata lengths before concatenating. Dtype and device follow the inner gyms' contracts.
    fn step(
        &mut self,
        action: Tensor<A, AK>,
    ) -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, Self::Error>
    {
        let expected = self.num_envs();
        let actual = action.dims()[0];
        if actual != expected {
            return Err(StackedMultiGymError::InvalidActionBatch { expected, actual });
        }

        // Prepare every action group before dispatch so a slicing failure cannot advance only part of the stack.
        let actions: Vec<_> = self
            .group_offsets
            .windows(2)
            .map(|range| action.clone().slice([Slice::from(range[0]..range[1])]))
            .collect();
        let sent: Vec<_> = self
            .groups
            .iter()
            .zip(actions)
            .map(|(group, action)| {
                group
                    .commands
                    .send(WorkerCommand {
                        action: Some(action),
                    })
                    .is_ok()
            })
            .collect();
        // Drain every dispatched response before reporting an error so the next reset cannot consume stale step replies.
        let replies: Vec<_> =
            self.groups
                .iter()
                .zip(sent)
                .enumerate()
                .map(|(gym_index, (group, sent))| {
                    if !sent {
                        return Err(StackedMultiGymError::WorkerDisconnected { gym_index });
                    }
                    match group.responses.recv() {
                        Ok(WorkerResponse::Step(result)) => (*result)
                            .map_err(|error| StackedMultiGymError::Inner { gym_index, error }),
                        _ => Err(StackedMultiGymError::WorkerDisconnected { gym_index }),
                    }
                })
                .collect();
        let steps = replies.into_iter().collect::<Result<Vec<_>, _>>()?;
        let observation_shape = self.observation_space.shape();
        combine_steps(steps, &self.group_offsets, &observation_shape)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.action_space.clone()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.observation_space.clone()
    }

    fn num_envs(&self) -> usize {
        self.group_offsets[self.group_offsets.len() - 1]
    }

    /// Resets groups concurrently, validating each reset observation batch size before concatenating.
    /// Observation kind, dtype, and device follow the supplied space. Gradient paths are preserved.
    fn reset(&mut self) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        let sent: Vec<_> = self
            .groups
            .iter()
            .map(|group| group.commands.send(WorkerCommand { action: None }).is_ok())
            .collect();
        let replies: Vec<_> =
            self.groups
                .iter()
                .zip(sent)
                .enumerate()
                .map(|(gym_index, (group, sent))| {
                    if !sent {
                        return Err(StackedMultiGymError::WorkerDisconnected { gym_index });
                    }
                    match group.responses.recv() {
                        Ok(WorkerResponse::Reset(result)) => (*result)
                            .map_err(|error| StackedMultiGymError::Inner { gym_index, error }),
                        _ => Err(StackedMultiGymError::WorkerDisconnected { gym_index }),
                    }
                })
                .collect();
        let observations = replies.into_iter().collect::<Result<Vec<_>, _>>()?;
        let observation_shape = self.observation_space.shape();
        for (gym_index, observation) in observations.iter().enumerate() {
            super::validate_group_observation_shape(
                gym_index,
                "reset observations",
                observation,
                super::group_size(&self.group_offsets, gym_index),
                &observation_shape,
            )?;
        }
        Ok(ObservationBatch::cat(observations)?)
    }
}

/// Steps independent environments concurrently while preserving environment order.
/// Each worker owns a one-environment vectorizer, which saves terminal observations before auto-reset.
/// Reset after an error because some environments may already have advanced.
pub struct MultithreadedVectorizedGymWrapper<G, I = (), const BA: usize = 2>
where
    G: Gym<I, BA>,
{
    envs: Vec<SingleGymWorker<G, I, BA>>,
    action_space: G::ActionSpace,
    observation_space: G::ObservationSpace,
}

impl<G, I, const A: usize, const BA: usize, AK: Basic + 'static>
    MultithreadedVectorizedGymWrapper<G, I, BA>
where
    G: Gym<I, BA> + 'static,
    <G::ObservationSpace as ObservationSpace>::Batch: 'static,
    <<G::ObservationSpace as ObservationSpace>::Batch as ObservationBatch>::Item: 'static,
    G::ActionSpace: ActionSpace<BA, Kind = AK, Item = Tensor<A, AK>>,
    Tensor<BA, AK>: PrevRank<Prev = Tensor<A, AK>>,
    Tensor<A, AK>: NextRank<Next = Tensor<BA, AK>>,
    G::Error: Send + 'static,
    G::ObservationSpace: Clone,
    G::ActionSpace: Clone,
    I: Send + 'static,
{
    /// Starts nonempty environment constructors on their persistent worker threads.
    /// Supplied spaces must describe every environment.
    pub fn new<F>(
        env_constructors: Vec<F>,
        observation_space: G::ObservationSpace,
        action_space: G::ActionSpace,
    ) -> Result<Self, VectorizedGymError<G::Error>>
    where
        F: FnOnce() -> G + Send + 'static,
    {
        if env_constructors.is_empty() {
            return Err(VectorizedGymError::Empty);
        }
        let envs: Vec<_> = env_constructors
            .into_iter()
            .map(|make_env| start_worker(move || VectorizedGymWrapper::from(make_env())))
            .collect();
        for (environment_index, env) in envs.iter().enumerate() {
            if !matches!(env.responses.recv(), Ok(WorkerResponse::Metadata(_))) {
                return Err(VectorizedGymError::WorkerDisconnected { environment_index });
            }
        }
        Ok(Self {
            envs,
            action_space,
            observation_space,
        })
    }
}

impl<G, I, const A: usize, const BA: usize, AK: Basic + 'static> MultiGym<I, BA>
    for MultithreadedVectorizedGymWrapper<G, I, BA>
where
    G: Gym<I, BA> + 'static,
    <G::ObservationSpace as ObservationSpace>::Batch: 'static,
    <<G::ObservationSpace as ObservationSpace>::Batch as ObservationBatch>::Item: 'static,
    G::ActionSpace: ActionSpace<BA, Kind = AK, Item = Tensor<A, AK>>,
    Tensor<BA, AK>: PrevRank<Prev = Tensor<A, AK>>,
    Tensor<A, AK>: NextRank<Next = Tensor<BA, AK>>,
    G::Error: Send + 'static,
    G::ObservationSpace: Clone,
    G::ActionSpace: Clone,
    I: Send + 'static,
{
    type Error = VectorizedGymError<G::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Sends rank-`BA` action slices `[1, ...action_shape]` to each worker's vectorizer, which removes the batch axis before Gym execution.
    /// Concatenates worker observation batches and F32 rewards `[1, 1]` in environment order.
    /// Rejects an action batch mismatch before dispatch. Inputs must match the environments' dtype and device contracts.
    fn step(
        &mut self,
        action: Tensor<BA, AK>,
    ) -> Result<MultiGymStepInfo<I, <G::ObservationSpace as ObservationSpace>::Batch>, Self::Error>
    {
        let expected = self.num_envs();
        let actual = action.dims()[0];
        if actual != expected {
            return Err(VectorizedGymError::InvalidActionBatch { expected, actual });
        }

        let actions: Vec<_> = (0..self.envs.len())
            .map(|index| action.clone().slice([Slice::from(index..index + 1)]))
            .collect();
        let sent: Vec<_> = self
            .envs
            .iter()
            .zip(actions)
            .map(|(env, action)| {
                env.commands
                    .send(WorkerCommand {
                        action: Some(action),
                    })
                    .is_ok()
            })
            .collect();
        // Consume all responses in order, including successes after a failed environment.
        let replies: Vec<_> = self
            .envs
            .iter()
            .zip(sent)
            .enumerate()
            .map(|(environment_index, (env, sent))| {
                if !sent {
                    return Err(VectorizedGymError::WorkerDisconnected { environment_index });
                }
                match env.responses.recv() {
                    Ok(WorkerResponse::Step(result)) => *result,
                    _ => Err(VectorizedGymError::WorkerDisconnected { environment_index }),
                }
            })
            .collect();
        let steps = replies.into_iter().collect::<Result<Vec<_>, _>>()?;
        Ok(combine_step_outputs(steps)?)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.action_space.clone()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.observation_space.clone()
    }

    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Resets workers concurrently and concatenates their observation batches.
    /// Observation kind, dtype, device, and item dimensions must match across environments. Gradients are preserved.
    fn reset(&mut self) -> Result<<G::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        let sent: Vec<_> = self
            .envs
            .iter()
            .map(|env| env.commands.send(WorkerCommand { action: None }).is_ok())
            .collect();
        let replies: Vec<_> = self
            .envs
            .iter()
            .zip(sent)
            .enumerate()
            .map(|(environment_index, (env, sent))| {
                if !sent {
                    return Err(VectorizedGymError::WorkerDisconnected { environment_index });
                }
                match env.responses.recv() {
                    Ok(WorkerResponse::Reset(result)) => *result,
                    _ => Err(VectorizedGymError::WorkerDisconnected { environment_index }),
                }
            })
            .collect();
        let observations = replies.into_iter().collect::<Result<Vec<_>, _>>()?;
        Ok(ObservationBatch::cat(observations)?)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{StackedMultiGym, test_support::*};
    use super::*;
    use crate::spaces::{BoxSpace, Discrete};
    use burn::tensor::{Device, Int};

    #[test]
    fn threaded_batch_errors_are_recoverable_on_reset_and_step() {
        let device = Device::flex();
        for observation in mismatched_observations() {
            let observations = vec![Tensor::zeros([2], &device), observation];
            let factories = observations
                .into_iter()
                .map(|observation| move || ObservationEnv { observation })
                .collect();
            let mut env = MultithreadedVectorizedGymWrapper::new(
                factories,
                BoxSpace::new_unbounded([1, 2], &device),
                Discrete::new(2).unwrap(),
            )
            .unwrap();
            assert!(matches!(
                env.reset(),
                Err(VectorizedGymError::ObservationBatch(_))
            ));
            assert!(matches!(
                env.step(Tensor::<2, Int>::zeros([2, 1], &device)),
                Err(VectorizedGymError::ObservationBatch(_))
            ));
        }
        for observation in mismatched_observations().into_iter().skip(1) {
            let observations = vec![Tensor::zeros([2], &device), observation];
            let factories = observations
                .into_iter()
                .map(|observation| {
                    move || VectorizedGymWrapper::from(ObservationEnv { observation })
                })
                .collect();
            let mut env = MultithreadedStackedMultiGym::new(
                factories,
                BoxSpace::new_unbounded([1, 2], &device),
                Discrete::new(2).unwrap(),
            )
            .unwrap();
            assert!(matches!(
                env.reset(),
                Err(StackedMultiGymError::ObservationBatch(_))
            ));
            assert!(matches!(
                env.step(Tensor::<2, Int>::zeros([2, 1], &device)),
                Err(StackedMultiGymError::ObservationBatch(_))
            ));
        }
    }

    #[test]
    fn invalid_threaded_vectorized_batches_do_not_advance_workers() {
        let mut env = MultithreadedVectorizedGymWrapper::new(
            vec![|| CounterEnv::new(0), || CounterEnv::new(1)],
            BoxSpace::new_unbounded([1, 2], &Device::flex()),
            Discrete::new(10).unwrap(),
        )
        .unwrap();

        for actual in [1, 3] {
            assert!(matches!(
                env.step(Tensor::<2, Int>::zeros([actual, 1], &Device::flex())),
                Err(VectorizedGymError::InvalidActionBatch {
                    expected: 2,
                    actual: count,
                }) if count == actual
            ));
        }
        let step = env
            .step(Tensor::<2, Int>::zeros([2, 1], &Device::flex()))
            .unwrap();
        assert!(step.infos.iter().all(|info| info.step == 1));
    }

    #[test]
    fn invalid_threaded_stacked_batches_do_not_step_groups() {
        let factories: Vec<_> = [(10, 2), (20, 3)]
            .into_iter()
            .map(|(id, count)| {
                move || {
                    let mut gym = GroupEnv::new(id, count);
                    gym.fail_next = id == 20;
                    gym
                }
            })
            .collect();
        let mut env = MultithreadedStackedMultiGym::new(
            factories,
            BoxSpace::new_unbounded([1, 3], &Device::flex()),
            BoxSpace::new_unbounded([1, 1], &Device::flex()),
        )
        .unwrap();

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
    fn threaded_scalar_batches_preserve_item_axes_and_terminals() {
        let device = Device::flex();
        let mut env = MultithreadedVectorizedGymWrapper::new(
            vec![|| ScalarEnv, || ScalarEnv],
            BoxSpace::new_unbounded([1, 1], &device),
            BoxSpace::new_unbounded([1, 1], &device),
        )
        .unwrap();
        assert_eq!(env.reset().unwrap().dims(), [2, 1]);
        let step = env
            .step(Tensor::from_data(
                [[2.0f64], [3.0]],
                (&device, burn::tensor::DType::F64),
            ))
            .unwrap();
        assert_eq!(step.observations.dims(), [2, 1]);
        assert_eq!(step.rewards.dims(), [2, 1]);
        assert_eq!(step.terminated, [true, true]);
        assert!(
            step.terminal_observations
                .iter()
                .flatten()
                .all(|observation| observation.dims() == [1])
        );
        assert_eq!(
            step.transition_next_observations()
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            [2.0, 3.0]
        );
    }

    #[test]
    fn threaded_vectorization_preserves_unbatched_continuous_actions_and_terminals() {
        let device = Device::flex();
        let mut env = MultithreadedVectorizedGymWrapper::new(
            vec![|| ContinuousEnv, || ContinuousEnv],
            BoxSpace::new_unbounded([1, 2], &device),
            BoxSpace::new_with_universal_bounds([1, 2], -10.0, 10.0, &device),
        )
        .unwrap();
        assert_eq!(env.reset().unwrap().dims(), [2, 2]);
        let step = env
            .step(Tensor::from_data(
                [[1.0f64, 2.0], [3.0, 4.0]],
                (&device, burn::tensor::DType::F64),
            ))
            .unwrap();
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
    fn threaded_vectorization_preserves_auto_reset_and_error_recovery() {
        let factories: Vec<_> = (0..2)
            .map(|id| {
                move || {
                    let mut env = CounterEnv::new(id);
                    env.fail_next = id == 0;
                    env
                }
            })
            .collect();
        let mut env = MultithreadedVectorizedGymWrapper::new(
            factories,
            BoxSpace::new_unbounded([1, 2], &Device::flex()),
            Discrete::new(10).unwrap(),
        )
        .unwrap();
        env.reset().unwrap();
        let actions = Tensor::<2, Int>::from_data([[3], [4]], &Device::flex());
        assert!(matches!(
            env.step(actions.clone()),
            Err(VectorizedGymError::Single(TestError::Forced))
        ));
        assert_eq!(
            env.reset()
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![0.0, 0.0, 1.0, 0.0]
        );
        let first = env.step(actions.clone()).unwrap();
        assert_eq!(
            first.infos[1],
            TestInfo {
                id: 1,
                step: 1,
                action: 4
            }
        );
        let ended = env.step(actions).unwrap();
        assert_eq!(ended.terminated, vec![true, false]);
        assert_eq!(ended.truncated, vec![false, true]);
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
    }

    #[test]
    fn threaded_vectorized_gym_rejects_short_action_batches_before_stepping() {
        let env_constructors = (0..3).map(|id| move || CounterEnv::new(id)).collect();
        let mut env = MultithreadedVectorizedGymWrapper::new(
            env_constructors,
            BoxSpace::new_unbounded([1, 2], &Device::flex()),
            Discrete::new(10).unwrap(),
        )
        .unwrap();
        env.reset().unwrap();
        assert!(matches!(
            env.step(Tensor::<2, Int>::zeros([2, 1], &Device::flex())),
            Err(VectorizedGymError::InvalidActionBatch {
                expected: 3,
                actual: 2,
            })
        ));
        let valid = env.step(Tensor::<2, Int>::zeros([3, 1], &Device::flex()));
        assert!(valid.is_ok());
    }

    #[test]
    fn threaded_stacked_gym_rejects_invalid_action_batches_before_dispatch() {
        let factories = (0..2).map(|id| move || GroupEnv::new(id, 1)).collect();
        let mut env = MultithreadedStackedMultiGym::new(
            factories,
            BoxSpace::new_unbounded([1, 3], &Device::flex()),
            BoxSpace::new_unbounded([1, 1], &Device::flex()),
        )
        .unwrap();
        assert!(matches!(
            env.step(Tensor::zeros([1, 1], &Device::flex())),
            Err(StackedMultiGymError::InvalidActionBatch {
                expected: 2,
                actual: 1,
            })
        ));
    }

    #[test]
    fn threaded_stacked_gym_validates_step_shapes_and_metadata() {
        for (malformed_output, field, expected, actual) in [
            (
                MalformedGroupOutput::StepObservations,
                "observations",
                vec![2, 3],
                vec![1, 3],
            ),
            (MalformedGroupOutput::StepInfos, "infos", vec![2], vec![1]),
        ] {
            let factories = vec![move || {
                let mut env = GroupEnv::new(0, 2);
                env.malformed_output = Some(malformed_output);
                env
            }];
            let mut env = MultithreadedStackedMultiGym::new(
                factories,
                BoxSpace::new_unbounded([1, 3], &Device::flex()),
                BoxSpace::new_unbounded([1, 1], &Device::flex()),
            )
            .unwrap();
            assert!(matches!(
                env.step(Tensor::zeros([2, 1], &Device::flex())),
                Err(StackedMultiGymError::InvalidOutputShape {
                    gym_index: 0,
                    field: actual_field,
                    expected: actual_expected,
                    actual: actual_shape,
                }) if actual_field == field
                    && actual_expected == expected
                    && actual_shape == actual
            ));
        }
    }

    #[test]
    fn threaded_stacked_gym_validates_reset_shapes() {
        let factories = vec![|| {
            let mut env = GroupEnv::new(0, 2);
            env.malformed_output = Some(MalformedGroupOutput::ResetObservations);
            env
        }];
        let mut env = MultithreadedStackedMultiGym::new(
            factories,
            BoxSpace::new_unbounded([1, 3], &Device::flex()),
            BoxSpace::new_unbounded([1, 1], &Device::flex()),
        )
        .unwrap();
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
    fn threaded_stacked_gym_rejects_uniform_wrong_item_shape_across_groups() {
        use std::convert::Infallible;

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

        let mut env = MultithreadedStackedMultiGym::new(
            vec![|| WrongItemShapeGroup, || WrongItemShapeGroup],
            BoxSpace::new_unbounded([1, 2], &Device::flex()),
            BoxSpace::new_unbounded([1, 1], &Device::flex()),
        )
        .unwrap();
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
    fn threaded_stacking_matches_sequential_order_and_recovers_after_errors() {
        let factories: Vec<_> = [(10, 2), (20, 3)]
            .into_iter()
            .map(|(id, count)| move || GroupEnv::new(id, count))
            .collect();
        let mut threaded = MultithreadedStackedMultiGym::new(
            factories,
            BoxSpace::new_unbounded([1, 3], &Device::flex()),
            BoxSpace::new_unbounded([1, 1], &Device::flex()),
        )
        .unwrap();
        let mut sequential =
            StackedMultiGym::new(vec![GroupEnv::new(10, 2), GroupEnv::new(20, 3)]).unwrap();
        assert_eq!(threaded.group_offsets(), &[0, 2, 5]);
        assert_eq!(threaded.num_groups(), 2);
        assert_eq!(threaded.num_envs(), 5);
        assert_eq!(
            threaded.reset().unwrap().into_data(),
            sequential.reset().unwrap().into_data()
        );
        let actions = Tensor::from_data([[0.0], [1.0], [2.0], [3.0], [4.0]], &Device::flex());
        let a = threaded.step(actions.clone()).unwrap();
        let b = sequential.step(actions).unwrap();
        assert_eq!(
            a.observations.clone().into_data(),
            b.observations.clone().into_data()
        );
        assert_eq!(a.infos, b.infos);
        assert_eq!(a.terminated, b.terminated);
        assert_eq!(
            a.transition_next_observations().unwrap().into_data(),
            b.transition_next_observations().unwrap().into_data()
        );
        let factories: Vec<_> = (0..2)
            .map(|id| {
                move || {
                    let mut env = GroupEnv::new(id, 1);
                    env.fail_next = id == 0;
                    env
                }
            })
            .collect();
        let mut failing = MultithreadedStackedMultiGym::new(
            factories,
            BoxSpace::new_unbounded([1, 3], &Device::flex()),
            BoxSpace::new_unbounded([1, 1], &Device::flex()),
        )
        .unwrap();
        assert!(matches!(
            failing.step(Tensor::zeros([2, 1], &Device::flex())),
            Err(StackedMultiGymError::Inner {
                gym_index: 0,
                error: TestError::Forced
            })
        ));
        assert_eq!(failing.reset().unwrap().dims(), [2, 3]);
        assert!(failing.step(Tensor::zeros([2, 1], &Device::flex())).is_ok());
    }

    #[test]
    fn threaded_groups_enter_step_concurrently() {
        let gate = std::sync::Arc::new((
            std::sync::Mutex::new(GateState::default()),
            std::sync::Condvar::new(),
        ));
        let factories: Vec<_> = (0..2)
            .map(|id| {
                let gate = gate.clone();
                move || {
                    let mut env = GroupEnv::new(id, 1);
                    env.gate = Some(gate);
                    env
                }
            })
            .collect();
        let mut env = MultithreadedStackedMultiGym::new(
            factories,
            BoxSpace::new_unbounded([1, 3], &Device::flex()),
            BoxSpace::new_unbounded([1, 1], &Device::flex()),
        )
        .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(env.step(Tensor::zeros([2, 1], &Device::flex())));
        });
        let (lock, ready) = &*gate;
        let entered = {
            let state = lock.lock().unwrap();
            let (mut state, _) = ready
                .wait_timeout_while(state, std::time::Duration::from_secs(2), |state| {
                    state.entered < 2
                })
                .unwrap();
            let entered = state.entered;
            state.released = true;
            ready.notify_all();
            entered
        };
        assert_eq!(entered, 2);
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_secs(2))
                .unwrap()
                .unwrap()
                .observations
                .dims(),
            [2, 3]
        );
    }

    #[test]
    fn threaded_vectorization_recovers_after_auto_reset_failure() {
        let factories: Vec<_> = (0..2)
            .map(|id| {
                move || {
                    let mut env = CounterEnv::new(id);
                    env.fail_reset = id == 0;
                    env
                }
            })
            .collect();
        let mut env = MultithreadedVectorizedGymWrapper::new(
            factories,
            BoxSpace::new_unbounded([1, 2], &Device::flex()),
            Discrete::new(10).unwrap(),
        )
        .unwrap();
        env.reset().unwrap();
        let actions = Tensor::<2, Int>::from_data([[3], [4]], &Device::flex());
        env.step(actions.clone()).unwrap();
        assert!(matches!(
            env.step(actions.clone()),
            Err(VectorizedGymError::Single(TestError::Forced))
        ));
        assert_eq!(
            env.reset()
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![0.0, 0.0, 1.0, 0.0]
        );
        let step = env.step(actions).unwrap();
        assert_eq!(
            step.infos,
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
    }

    #[test]
    fn worker_panics_are_reported_as_disconnects() {
        fn failed_constructor() -> CounterEnv {
            panic!("fixture constructor failure");
        }
        assert!(matches!(
            MultithreadedVectorizedGymWrapper::new(
                vec![failed_constructor],
                BoxSpace::new_unbounded([1, 2], &Device::flex()),
                Discrete::new(2).unwrap()
            ),
            Err(VectorizedGymError::WorkerDisconnected {
                environment_index: 0
            })
        ));
    }
}
