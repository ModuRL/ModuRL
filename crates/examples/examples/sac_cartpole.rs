use burn::module::Param;
use burn::{
    nn::{Initializer, Tanh},
    optim::AdamWConfig,
    tensor::{DType, Device, Tensor},
};
use modurl::prelude::*;
use modurl_gym::classic_control::cartpole::CartPoleV1;

mod support;
use support::graphers::SACGrapher;

const DTYPE: DType = DType::F32;

fn sac_mlp(
    input_size: usize,
    output_size: usize,
    output_gain: f64,
    device: &Device,
) -> Result<MLP, ModelError> {
    MLP::builder()
        .input_size(input_size)
        .output_size(output_size)
        .hidden_layer_sizes(vec![64, 64])
        .activation(Tanh)
        .hidden_initializer(Initializer::Orthogonal {
            gain: 2.0_f64.sqrt(),
        })
        .output_initializer(Initializer::Orthogonal { gain: output_gain })
        .options((device, DTYPE))
        .build()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let total_timesteps = std::env::var("MODURL_SAC_TIMESTEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(100_000);
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let device = Device::flex();
    #[cfg(feature = "cuda")]
    let device = Device::cuda(0);
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    let device = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
    let device = device.autodiff();
    let environment_device = Device::flex();
    let env = VectorizedGymWrapper::from(CartPoleV1::builder().seed(42).build()?);
    let mut env = DeviceMultiGymWrapper::new(env, environment_device, device.clone());
    let action_space = env.action_space();
    let observation_space = env.observation_space();
    let observation_size = observation_space.shape().as_leaf().unwrap()[0];
    let action_count = action_space.get_possible_values();
    let mut policy = ProbabilisticPolicyModel::new(
        sac_mlp(observation_size, action_count, 0.01, &device)?,
        CategoricalDistribution,
    );
    let mut policy_optimizer = AdamWConfig::new().with_weight_decay(0.0).init();
    let mut critics = Vec::new();
    let mut critic_optimizers = Vec::new();
    for _ in 0..2 {
        critics.push(OnlineTarget::new(DiscreteVectorHeadCritic::new(sac_mlp(
            observation_size,
            action_count,
            1.0,
            &device,
        )?)));
        critic_optimizers.push(AdamWConfig::new().with_weight_decay(0.0).init());
    }
    let mut log_alpha = Param::from_tensor(Tensor::zeros([1], (&device, DTYPE)));
    let mut alpha_optimizer = AdamWConfig::new().with_weight_decay(0.0).init();
    let entropy = SACEntropyConfiguration::automatic_with_target_schedule(3e-4, move |progress| {
        (1.0 - progress) * (action_count as f64).ln()
    })?;
    let mut grapher = SACGrapher::new();
    let mut agent = SACAgent::builder()
        .dtype(DTYPE)
        .policy_learning_rate(3e-4)
        .critic_learning_rates(vec![3e-4, 3e-4])
        .entropy_configuration(entropy)
        .action_space(action_space)
        .observation_space(observation_space)
        .aggregation_mode(ActionValueCriticAggregationMode::Mean)
        .entropy_change_penalty(0.5)
        .replay_capacity(100_000)
        .batch_size(64)
        .training_horizon(total_timesteps)
        .logger(&mut grapher)
        .build()?;
    let models = SACModels::builder()
        .policy(&mut policy)
        .policy_optimizer(&mut policy_optimizer)
        .critics(&mut critics)
        .critic_optimizers(&mut critic_optimizers)
        .log_alpha(&mut log_alpha)
        .alpha_optimizer(&mut alpha_optimizer)
        .build();
    agent.learn(models, &mut env, total_timesteps)?;
    grapher.display();
    Ok(())
}
