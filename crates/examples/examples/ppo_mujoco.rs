use burn::{
    module::{Module, Param},
    nn::{Initializer, Tanh},
    optim::AdamWConfig,
    tensor::{DType, Device, Tensor},
};
use modurl::prelude::*;

mod support;
use support::{
    graphers::OnPolicyGrapher,
    mujoco::{self, ENVIRONMENT_NAME},
};

const TOTAL_TIMESTEPS: usize = 1_000_000;
const DTYPE: DType = DType::F32;

/// Produces the parameter tensor required by `GaussianDistribution`.
///
/// For observations shaped `[batch, observation_size]`, `mean` produces
/// `[batch, action_size]`. `log_std` has shape `[1, action_size]`, making it
/// trainable but observation-independent. `forward` returns
/// `[mean_0, ..., mean_(A-1), log_std_0, ..., log_std_(A-1)]` in each batch row,
/// with shape `[batch, 2 * action_size]`.
#[derive(Module, Debug)]
struct GaussianParameterModule {
    mean: MLP,
    log_std: Param<Tensor<2>>,
}

impl Forward<Tensor<2>> for GaussianParameterModule {
    type Output = Tensor<2>;
    type Error = ModelError;

    /// Maps observations `[batch, observation_size]` to Gaussian parameters `[batch, 2 * action_size]`.
    /// Broadcasts the learned log standard deviation `[1, action_size]` over the batch axis.
    fn forward(&self, observations: Tensor<2>) -> Result<Tensor<2>, Self::Error> {
        let mean = self.mean.forward(observations)?;
        let log_std = self.log_std.val().expand(mean.shape());
        Ok(Tensor::cat(vec![mean, log_std], 1))
    }
}

fn main() {
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let device = Device::flex();
    #[cfg(feature = "cuda")]
    let device = Device::cuda(0);
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    let device = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);
    let device = device.autodiff();
    println!("Environment: {ENVIRONMENT_NAME}");
    println!("Using device: {device:?}");

    let env = TimeLimitGym::new(mujoco::build_environment(), 1_000).unwrap();
    let env = NormalizeObservationGym::new(RecordRawRewardGym::new(env))
        .with_clip(10.0)
        .unwrap();
    let env = NormalizeRewardGym::new(env, 0.99, &device)
        .unwrap()
        .with_clip(10.0)
        .unwrap();
    let env = VectorizedGymWrapper::new(vec![env]).unwrap();
    let mut env = DeviceMultiGymWrapper::new(env, Device::flex(), device.clone());
    let action_space = env.action_space();
    let observation_space = env.observation_space();
    let observation_size = observation_space.shape().as_leaf().unwrap()[0];
    let action_shape_tree = action_space.shape();
    let action_shape = action_shape_tree.as_leaf().unwrap();
    let action_size = action_shape.iter().product::<usize>();

    let actor = GaussianParameterModule {
        // The mean network returns action_size values. GaussianParameterModule
        // appends another action_size values for log_std.
        mean: MLP::builder()
            .input_size(observation_size)
            .output_size(action_size)
            .options((&device, DTYPE))
            .hidden_layer_sizes(vec![64, 64])
            .activation(Tanh)
            .hidden_initializer(Initializer::Orthogonal {
                gain: 2.0_f64.sqrt(),
            })
            .output_initializer(Initializer::Orthogonal { gain: 0.01 })
            .build()
            .unwrap(),
        // The actor module owns this parameter and updates it with the mean network.
        log_std: Param::from_tensor(Tensor::zeros([1, action_size], (&device, DTYPE))),
    };

    let critic = MLP::builder()
        .input_size(observation_size)
        .output_size(1)
        .options((&device, DTYPE))
        .hidden_layer_sizes(vec![64, 64])
        .activation(Tanh)
        .hidden_initializer(Initializer::Orthogonal {
            gain: 2.0_f64.sqrt(),
        })
        .output_initializer(Initializer::Orthogonal { gain: 1.0 })
        .build()
        .unwrap();

    // The policy interprets actor output as [mean, log_std], samples an
    // unsquashed Gaussian action, and evaluates its log probability.
    // BoxSpace separately clips the action sent to the environment.
    let mut actor =
        ProbabilisticPolicyModel::new(actor, GaussianDistribution::new([action_size]).unwrap());
    let mut critic = critic;
    let optimizer_config = AdamWConfig::new().with_epsilon(1e-5).with_weight_decay(0.0);
    let mut actor_optimizer = optimizer_config.init();
    let mut critic_optimizer = optimizer_config.init();
    let network_config = SeparatePPOConfig::builder()
        .actor_learning_rate(LinearSchedule::new(3e-4, 0.0))
        .critic_learning_rate(LinearSchedule::new(3e-4, 0.0))
        .combined_loss(true)
        .build()
        .unwrap();

    let mut grapher = OnPolicyGrapher::ppo_mujoco(TOTAL_TIMESTEPS, ENVIRONMENT_NAME);

    let mut agent = PPOAgent::builder()
        .action_space(action_space)
        .observation_space(observation_space)
        .network_config(network_config)
        .batch_size(2_048)
        .mini_batch_size(64)
        .num_epochs(10)
        .normalize_advantage(true)
        .clip_range(ConstantSchedule::new(0.2))
        .clip_value_loss(true)
        .gamma(0.99)
        .advantage_estimator(GAE::new(0.95).unwrap())
        .ent_coef(0.0)
        .vf_coef(0.5)
        .training_horizon(TOTAL_TIMESTEPS)
        .logger(&mut grapher)
        .build()
        .unwrap();

    let models = SeparatePPOModels::builder()
        .actor(&mut actor)
        .actor_optimizer(&mut actor_optimizer)
        .critic(&mut critic)
        .critic_optimizer(&mut critic_optimizer)
        .build();
    agent.learn(models, &mut env, TOTAL_TIMESTEPS).unwrap();

    grapher.display();
}
