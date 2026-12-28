use burn::module::{Module, Param};
use burn::{
    nn::{Initializer, Tanh},
    optim::AdamWConfig,
    tensor::{DType, Device, Tensor},
};
use modurl::prelude::*;

mod support;
use support::{
    graphers::SACGrapher,
    mujoco::{self, ENVIRONMENT_NAME},
};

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

/// Produces Gaussian parameters `[batch_size, 2 * action_size]` from native observations `[batch_size, observation_size]`.
#[derive(Module, Debug)]
struct GaussianModule {
    mean: MLP,
    log_std: Param<Tensor<2>>,
}

impl Forward<Tensor<2>> for GaussianModule {
    type Output = Tensor<2>;
    type Error = ModelError;

    /// Broadcasts learned log standard deviations `[1, action_size]` over the batch axis and joins them with the means.
    /// Maps observations `[batch_size, observation_size]` to `[batch_size, 2 * action_size]`, preserving model dtype, device, and gradients.
    fn forward(&self, observations: Tensor<2>) -> Result<Tensor<2>, Self::Error> {
        let mean = self.mean.forward(observations)?;
        let log_std = self.log_std.val().expand(mean.dims()).clamp(-20.0, 2.0);
        Ok(Tensor::cat(vec![mean, log_std], 1))
    }
}

impl SACPolicyModel<Tensor<2>, BoxSpace<2>> for GaussianModule {}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let total_timesteps = std::env::var("MODURL_SAC_TIMESTEPS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1_000_000);
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let device = Device::flex();
    #[cfg(feature = "cuda")]
    let device = Device::cuda(0);
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    let device = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
    let device = device.autodiff();
    println!("Environment: {ENVIRONMENT_NAME}");
    let env =
        VectorizedGymWrapper::from(TimeLimitGym::new(mujoco::build_environment(), 1_000).unwrap());
    let mut env = DeviceMultiGymWrapper::new(env, Device::flex(), device.clone());
    let action_space = env.action_space();
    let observation_space = env.observation_space();
    let observation_size = observation_space.shape().as_leaf().unwrap()[0];
    let action_size = action_space.shape().as_leaf().unwrap().iter().product();
    let model = GaussianModule {
        mean: sac_mlp(observation_size, action_size, 0.01, &device)?,
        log_std: Param::from_tensor(Tensor::zeros([1, action_size], (&device, DTYPE))),
    };
    let distribution =
        TransformedDistribution::new(GaussianDistribution::new([action_size])?, TanhTransform);
    let mut policy = ProbabilisticPolicyModel::new(model, distribution);
    let mut policy_optimizer = AdamWConfig::new().with_weight_decay(0.0).init();
    let mut critics = Vec::new();
    let mut critic_optimizers = Vec::new();
    for _ in 0..2 {
        critics.push(OnlineTarget::new(ScalarStateActionCritic::new(sac_mlp(
            observation_size + action_size,
            1,
            1.0,
            &device,
        )?)));
        critic_optimizers.push(AdamWConfig::new().with_weight_decay(0.0).init());
    }
    let mut log_alpha = Param::from_tensor(Tensor::zeros([1], (&device, DTYPE)));
    let mut alpha_optimizer = AdamWConfig::new().with_weight_decay(0.0).init();
    let entropy = SACEntropyConfiguration::automatic(3e-4)?;
    let mut grapher = SACGrapher::new();
    let mut agent = SACAgent::builder()
        .dtype(DTYPE)
        .policy_learning_rate(3e-4)
        .critic_learning_rates(vec![3e-4, 3e-4])
        .entropy_configuration(entropy)
        .action_space(action_space)
        .observation_space(observation_space)
        .aggregation_mode(ActionValueCriticAggregationMode::Min)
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
