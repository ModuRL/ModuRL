use burn::{
    nn::Tanh,
    optim::SgdConfig,
    tensor::{DType, Device},
};
use modurl::{agents::action_value_critic::ScalarStateActionCritic, prelude::*};
use modurl_gym::classic_control::pendulum::PendulumV1;

#[test]
fn ddpg_trains_with_cpu_environment_and_separate_replay_device() {
    let device = Device::flex().autodiff();
    let mut env = VectorizedGymWrapper::from(
        TimeLimitGym::new(PendulumV1::builder().build().unwrap(), 2).unwrap(),
    );
    let mut actor = OnlineTarget::new(
        MLP::builder()
            .input_size(3)
            .output_size(1)
            .hidden_layer_sizes(vec![4])
            .output_activation(Tanh)
            .options((&device, DType::F32))
            .build()
            .unwrap(),
    );
    let mut actor_optimizer = SgdConfig::new().init();
    let mut critic = OnlineTarget::new(ScalarStateActionCritic::new(
        MLP::builder()
            .input_size(4)
            .output_size(1)
            .hidden_layer_sizes(vec![4])
            .options((&device, DType::F32))
            .build()
            .unwrap(),
    ));
    let mut critic_optimizer = SgdConfig::new().init();
    let mut agent = DDPGAgent::builder()
        .actor_learning_rate(0.001)
        .critic_learning_rate(0.001)
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_device(Device::cpu())
        .replay_capacity(8)
        .batch_size(2)
        .training_start(0)
        .training_horizon(4)
        .exploration_noise(0.0)
        .build()
        .unwrap();
    let models = DDPGModels::builder()
        .actor(&mut actor)
        .actor_optimizer(&mut actor_optimizer)
        .critic(&mut critic)
        .critic_optimizer(&mut critic_optimizer)
        .build();
    agent.learn(models, &mut env, 4).unwrap();
    let observations = env.reset().unwrap();
    let actions = agent
        .act_deterministic(actor.online(), &observations)
        .unwrap();
    assert_eq!(actions.dims(), [1, 1]);
    assert_eq!(actions.dtype(), DType::F32);
}
