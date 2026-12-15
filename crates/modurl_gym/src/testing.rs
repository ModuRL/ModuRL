#![cfg(test)]

use burn::tensor::{Device, Int, Tensor, TensorData, TensorReadError};
use modurl::{
    gym::{Gym, PerfectStateGym},
    observation_batch::ObservationBatch,
    spaces::ObservationSpace,
    tensor_rank::TensorBatchTypes,
};

pub(crate) const PARITY_STEPS: usize = 64;

pub(crate) fn discrete_actions(actions: &[u32]) -> Vec<Tensor<1, Int>> {
    actions
        .iter()
        .map(|action| Tensor::from_data([*action], &Device::flex()))
        .collect()
}

pub(crate) fn check_perfect_state_replay<G>(
    mut environment: G,
    prefix_actions: &[<G::ActionSpace as TensorBatchTypes>::Item],
    replay_actions: &[<G::ActionSpace as TensorBatchTypes>::Item],
) where
    G: PerfectStateGym<(), 2>,
    G::ActionSpace: TensorBatchTypes,
    G::ObservationSpace: ObservationSpace,
    <G::ObservationSpace as ObservationSpace>::Batch: ObservationBatch<Item = Tensor<1>>,
    G::Error: std::fmt::Debug,
{
    environment.reset().expect("Failed to reset environment.");
    for action in prefix_actions {
        environment
            .step(action.clone())
            .expect("Failed to take prefix step.");
    }

    let state = environment
        .save_state()
        .expect("Failed to save environment state.");
    let expected = record_replay(&mut environment, replay_actions);
    environment
        .set_state(&state)
        .expect("Failed to restore environment state.");
    let actual = record_replay(&mut environment, replay_actions);

    assert_eq!(actual, expected);
}

fn record_replay<G>(
    environment: &mut G,
    actions: &[<G::ActionSpace as TensorBatchTypes>::Item],
) -> Vec<(TensorData, u32, bool, bool)>
where
    G: PerfectStateGym<(), 2>,
    G::ActionSpace: TensorBatchTypes,
    G::ObservationSpace: ObservationSpace,
    <G::ObservationSpace as ObservationSpace>::Batch: ObservationBatch<Item = Tensor<1>>,
    G::Error: std::fmt::Debug,
{
    let mut transitions = Vec::with_capacity(actions.len());
    for (index, action) in actions.iter().enumerate() {
        let step = environment
            .step(action.clone())
            .expect("Failed to take replay step.");
        transitions.push((
            step.observation.to_data(),
            step.reward.to_bits(),
            step.terminated,
            step.truncated,
        ));

        if step.terminated || step.truncated || index == actions.len() / 2 {
            environment.reset().expect("Failed to reset during replay.");
        }
    }
    transitions
}

#[derive(serde::Deserialize)]
struct ExpectedOutput {
    observation: Vec<f32>,
    reward: f32,
    terminated: bool,
    truncated: bool,
    info: Option<serde_json::Value>,
}

pub(crate) struct Tolerances {
    reward_tol: f32,
    obs_tol: f32,
}

impl Tolerances {
    pub fn new(reward_tol: f32, obs_tol: f32) -> Self {
        Self {
            reward_tol,
            obs_tol,
        }
    }
}

/// Checks a discrete environment against its saved parity trajectory.
///
/// `reset` returns one observation with the environment's observation shape.
/// `set_state` receives the preceding fixture observation as a flat
/// `[observation_dim]` tensor.
pub(crate) fn check_discrete_parity<T, E>(
    folder: &str,
    mut environment: T,
    reset: fn(&mut T) -> Result<Tensor<1>, TensorReadError>,
    set_state: fn(&mut T, Tensor<1>, Option<serde_json::Value>),
    tolerances: Option<Tolerances>,
) where
    T: Gym<
            Error = E,
            ActionSpace = modurl::spaces::Discrete,
            ObservationSpace = modurl::spaces::BoxSpace<2>,
        >,
    E: std::fmt::Debug,
{
    let tolerances = tolerances.unwrap_or(Tolerances {
        reward_tol: 1e-4,
        obs_tol: 1e-4,
    });
    // Read the JSON files
    let inputs_path = format!(
        "{}/python_tests/{}/inputs.json",
        env!("CARGO_MANIFEST_DIR"),
        folder
    );
    let outputs_path = format!(
        "{}/python_tests/{}/output.json",
        env!("CARGO_MANIFEST_DIR"),
        folder
    );

    let inputs_json = std::fs::read_to_string(inputs_path).expect("Failed to read inputs.json");
    let outputs_json = std::fs::read_to_string(outputs_path).expect("Failed to read output.json");

    let inputs: Vec<u32> = serde_json::from_str(&inputs_json).expect("Failed to parse inputs.json");
    let expected_outputs: Vec<ExpectedOutput> =
        serde_json::from_str(&outputs_json).expect("Failed to parse output.json");

    assert_eq!(inputs.len(), PARITY_STEPS, "Unexpected parity input count");
    assert_eq!(
        inputs.len(),
        expected_outputs.len(),
        "Input and output lengths should match"
    );

    reset(&mut environment).expect("Failed to reset environment");

    for i in 0..inputs.len() {
        let action = inputs[i];
        let action_tensor = Tensor::from_data(TensorData::new(vec![action], [1]), &Device::flex());

        if i == 0 || expected_outputs[i - 1].terminated || expected_outputs[i - 1].truncated {
            reset(&mut environment).expect("Failed to reset environment");
        } else {
            let state_dim = expected_outputs[i - 1].observation.len();
            set_state(
                &mut environment,
                Tensor::from_data(
                    TensorData::new(expected_outputs[i - 1].observation.clone(), [state_dim]),
                    &Device::flex(),
                ),
                expected_outputs[i - 1].info.clone(),
            );
        }

        let step_info = environment
            .step(action_tensor)
            .expect("Failed to step environment");

        let expected = &expected_outputs[i];

        // Get the actual observation as a vector
        let actual_obs = step_info
            .observation
            .clone()
            .try_into_data_as::<f32>()
            .and_then(|data| data.try_to_vec::<f32>().map_err(TensorReadError::from))
            .expect("Failed to convert state to vector");

        assert_eq!(
            actual_obs.len(),
            expected.observation.len(),
            "Mismatch at step {i}: observation lengths differ"
        );

        if (step_info.reward - expected.reward).abs() > tolerances.reward_tol {
            panic!(
                "Mismatch at step {}: expected reward {}, got {}, expected obs {:?}, got {:?}",
                i, expected.reward, step_info.reward, expected.observation, actual_obs
            );
        }

        assert!(
            step_info.terminated == expected.terminated,
            "Mismatch at step {}: expected terminated={}, got {}",
            i + 1,
            expected.terminated,
            step_info.terminated
        );

        assert!(
            step_info.truncated == expected.truncated,
            "Mismatch at step {}: expected truncated {}, got {}",
            i + 1,
            expected.truncated,
            step_info.truncated
        );

        // verify observation matches expected (within a tolerance)
        for (j, actual) in actual_obs.iter().enumerate() {
            assert!(
                (*actual - expected.observation[j]).abs() < tolerances.obs_tol,
                "Mismatch at step {}, observation index {}: expected {}, got {}",
                i,
                j,
                expected.observation[j],
                actual
            );
        }
    }
}
