use burn::{
    nn::Initializer,
    optim::AdamWConfig,
    tensor::{DType, Device},
};
use modurl::prelude::*;
use modurl_gym::classic_control::cartpole::CartPoleV1;

mod support;
use support::graphers::PPOGrapher;

const DTYPE: DType = DType::F32;

fn main() {
    ppo_cartpole();
}

fn ppo_cartpole() {
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let device = Device::flex();
    #[cfg(feature = "cuda")]
    let device = Device::cuda(0);
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    let device = Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice);

    #[cfg(any(feature = "cuda", feature = "metal"))]
    {
        device.seed(42);
        println!("Setting seed for device {:?}", device);
    }
    let device = device.autodiff();
    println!("Using device: {:?}", device);

    let mut envs = vec![];
    for index in 0..8 {
        let env = CartPoleV1::builder().seed(42 + index).build().unwrap();
        envs.push(env);
    }
    let vec_env: VectorizedGymWrapper<CartPoleV1> = VectorizedGymWrapper::new(envs).unwrap();
    let mut vec_env = DeviceMultiGymWrapper::new(vec_env, Device::flex(), device.clone());

    let action_space = vec_env.action_space();
    let observation_space = vec_env.observation_space();

    // Actor network: 2x64, tanh activation
    let actor_network = MLP::builder()
        .input_size(observation_space.shape().as_leaf().unwrap()[0])
        .output_size(action_space.get_possible_values())
        .options((&device, DTYPE))
        .activation(burn::nn::Tanh)
        .hidden_layer_sizes(vec![64, 64])
        .hidden_initializer(Initializer::Orthogonal {
            gain: 2.0f64.sqrt(),
        })
        .output_initializer(Initializer::Orthogonal { gain: 0.01 })
        .build()
        .unwrap();
    // Optimizers: both with lr=3e-4
    let config = AdamWConfig::new().with_weight_decay(0.01);
    let mut actor = ProbabilisticPolicyModel::new(actor_network, CategoricalDistribution);
    let mut actor_optimizer = config.init();

    // Critic network: 2x64, tanh activation
    let mut critic = MLP::builder()
        .input_size(observation_space.shape().as_leaf().unwrap()[0])
        .output_size(1)
        .options((&device, DTYPE))
        .activation(burn::nn::Tanh)
        .hidden_layer_sizes(vec![64, 64])
        .hidden_initializer(Initializer::Orthogonal {
            gain: 2.0f64.sqrt(),
        })
        .output_initializer(Initializer::Orthogonal { gain: 1.0 })
        .build()
        .unwrap();

    let mut critic_optimizer = config.init();

    let mut logger = PPOGrapher::new();

    let network_config = SeparatePPOConfig::builder()
        .actor_learning_rate(3e-4)
        .critic_learning_rate(3e-4)
        .build()
        .unwrap();

    // PPO config
    // Stable baselines3 config:
    let mut agent = PPOAgent::builder()
        .action_space(action_space)
        .observation_space(observation_space)
        .network_config(network_config)
        .batch_size(2048)
        .mini_batch_size(64)
        .normalize_advantage(true)
        .ent_coef(0.005)
        .gamma(0.99)
        .vf_coef(0.5)
        .clip_range(ConstantSchedule::new(0.2))
        .clipped(true)
        .advantage_estimator(GAE::new(0.95).unwrap())
        .num_epochs(10)
        .training_horizon(100_000)
        .logger(&mut logger)
        .build()
        .unwrap();

    let models = SeparatePPOModels::builder()
        .actor(&mut actor)
        .actor_optimizer(&mut actor_optimizer)
        .critic(&mut critic)
        .critic_optimizer(&mut critic_optimizer)
        .build();
    agent.learn(models, &mut vec_env, 100_000).unwrap();

    logger.display();
}
