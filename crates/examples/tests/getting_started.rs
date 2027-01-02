use burn::{
    nn::Tanh,
    optim::AdamWConfig,
    tensor::{DType, Device},
};
use modurl::prelude::*;
use modurl_gym::classic_control::cartpole::CartPoleV1;

#[test]
fn getting_started_program_trains_one_rollout() {
    let device = Device::flex().autodiff();

    let envs = (0..4)
        .map(|index| CartPoleV1::builder().seed(42 + index).build().unwrap())
        .collect::<Vec<_>>();
    let mut env = DeviceMultiGymWrapper::new(
        VectorizedGymWrapper::new(envs).unwrap(),
        Device::flex(),
        device.clone(),
    );

    let action_space = env.action_space();
    let observation_space = env.observation_space();

    let actor_network = MLP::builder()
        .input_size(observation_space.shape().as_leaf().unwrap()[0])
        .output_size(action_space.get_possible_values())
        .options((&device, DType::F32))
        .activation(Tanh)
        .hidden_layer_sizes(vec![64, 64])
        .build()
        .expect("failed to build actor network");

    let critic_network = MLP::builder()
        .input_size(observation_space.shape().as_leaf().unwrap()[0])
        .output_size(1)
        .options((&device, DType::F32))
        .activation(Tanh)
        .hidden_layer_sizes(vec![64, 64])
        .build()
        .expect("failed to build critic network");

    let optimizer_config = AdamWConfig::new();
    let mut actor_optimizer = optimizer_config.init();
    let mut critic_optimizer = optimizer_config.init();

    let mut actor = ProbabilisticPolicyModel::new(actor_network, CategoricalDistribution);
    let mut critic = critic_network;

    let network_config = SeparatePPOConfig::builder()
        .actor_learning_rate(3e-4)
        .critic_learning_rate(3e-4)
        .build()
        .unwrap();

    let mut agent = PPOAgent::builder()
        .action_space(action_space)
        .observation_space(observation_space)
        .network_config(network_config)
        .batch_size(1024)
        .mini_batch_size(64)
        .clip_range(ConstantSchedule::new(0.2))
        .training_horizon(1024)
        .build()
        .unwrap();

    let models = SeparatePPOModels::builder()
        .actor(&mut actor)
        .actor_optimizer(&mut actor_optimizer)
        .critic(&mut critic)
        .critic_optimizer(&mut critic_optimizer)
        .build();
    agent
        .learn(models, &mut env, 1024)
        .expect("PPO learning failed");
    println!("Training complete.");
}
