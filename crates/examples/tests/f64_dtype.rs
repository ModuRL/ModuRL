use burn::{
    module::Module,
    nn::Tanh,
    optim::SgdConfig,
    tensor::{DType, Device, Float, Tensor},
};
use modurl::prelude::*;
use modurl_gym::classic_control::cartpole::CartPoleV1;
use std::sync::Mutex;

#[derive(Module, Debug)]
struct Float64Model {
    model: MLP,
}

impl Forward<Tensor<2>> for Float64Model {
    type Output = Tensor<2>;
    type Error = ModelError;

    /// Explicitly casts native F32 observations [batch_size, features] to F64 and returns F64 predictions [batch_size, outputs].
    fn forward(&self, observations: Tensor<2>) -> Result<Tensor<2>, Self::Error> {
        self.model.forward(observations.cast(DType::F64))
    }
}

impl QNetwork<Tensor<2>> for Float64Model {}
impl<AS: ActionSpace<A>, const A: usize> SACPolicyModel<Tensor<2>, AS, A> for Float64Model {}

static RNG_LOCK: Mutex<()> = Mutex::new(());

fn model(input: usize, output: usize, device: &Device) -> Float64Model {
    Float64Model {
        model: MLP::builder()
            .input_size(input)
            .output_size(output)
            .hidden_layer_sizes(vec![8])
            .activation(Tanh)
            .options((device, DType::F64))
            .build()
            .unwrap(),
    }
}

fn cartpole() -> VectorizedGymWrapper<CartPoleV1> {
    VectorizedGymWrapper::from(CartPoleV1::builder().build().unwrap())
}

fn f64_rewards(mut step: MultiGymStepInfo) -> Result<MultiGymStepInfo, std::convert::Infallible> {
    step.rewards = step.rewards.cast(DType::F64);
    Ok(step)
}

#[test]
fn dqn_updates_f64_networks_from_native_f32_observations() {
    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut env =
        OutputMapMultiGymWrapper::new(cartpole(), Ok::<_, std::convert::Infallible>, f64_rewards);
    let mut q_network = OnlineTarget::new(model(4, 2, &device));
    let mut optimizer = SgdConfig::new().init();
    let mut agent = DQNAgent::builder()
        .learning_rate(0.01)
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(8)
        .batch_size(2)
        .training_start(0)
        .training_horizon(4)
        .build()
        .unwrap();
    let models = QModels::builder()
        .network(&mut q_network)
        .optimizer(&mut optimizer)
        .build();
    agent.learn(models, &mut env, 4).unwrap();
    assert_eq!(
        agent
            .act(q_network.online(), &env.reset().unwrap(), &mut ())
            .unwrap()
            .dims(),
        [1, 1]
    );
}

#[test]
fn ddqn_updates_f64_networks_from_native_f32_observations() {
    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut env =
        OutputMapMultiGymWrapper::new(cartpole(), Ok::<_, std::convert::Infallible>, f64_rewards);
    let mut q_network = OnlineTarget::new(model(4, 2, &device));
    let mut optimizer = SgdConfig::new().init();
    let mut agent = DDQNAgent::builder()
        .learning_rate(0.01)
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(8)
        .batch_size(2)
        .training_start(0)
        .training_horizon(4)
        .build()
        .unwrap();
    let models = QModels::builder()
        .network(&mut q_network)
        .optimizer(&mut optimizer)
        .build();
    agent.learn(models, &mut env, 4).unwrap();
    assert_eq!(
        agent
            .act(q_network.online(), &env.reset().unwrap(), &mut ())
            .unwrap()
            .dims(),
        [1, 1]
    );
}

#[test]
fn ppo_updates_f64_networks_from_native_f32_observations() {
    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut env =
        OutputMapMultiGymWrapper::new(cartpole(), Ok::<_, std::convert::Infallible>, f64_rewards);
    let mut actor = ProbabilisticPolicyModel::new(model(4, 2, &device), CategoricalDistribution);
    let mut critic = model(4, 1, &device);
    let mut actor_optimizer = SgdConfig::new().init();
    let mut critic_optimizer = SgdConfig::new().init();
    let network_config = SeparatePPOConfig::builder()
        .actor_learning_rate(0.01)
        .critic_learning_rate(0.01)
        .build()
        .unwrap();
    let mut agent = PPOAgent::builder()
        .network_config(network_config)
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .batch_size(4)
        .mini_batch_size(2)
        .num_epochs(1)
        .training_horizon(4)
        .build()
        .unwrap();
    let models = SeparatePPOModels::builder()
        .actor(&mut actor)
        .actor_optimizer(&mut actor_optimizer)
        .critic(&mut critic)
        .critic_optimizer(&mut critic_optimizer)
        .build();
    agent.learn(models, &mut env, 4).unwrap();
    assert_eq!(env.reset().unwrap().dtype(), DType::F32);
}

#[test]
fn a2c_updates_f64_networks_from_native_f32_observations() {
    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let mut env =
        OutputMapMultiGymWrapper::new(cartpole(), Ok::<_, std::convert::Infallible>, f64_rewards);
    let mut actor = ProbabilisticPolicyModel::new(model(4, 2, &device), CategoricalDistribution);
    let mut critic = model(4, 1, &device);
    let mut actor_optimizer = SgdConfig::new().init();
    let mut critic_optimizer = SgdConfig::new().init();
    let network_config = SeparatePPOConfig::builder()
        .actor_learning_rate(0.01)
        .critic_learning_rate(0.01)
        .build()
        .unwrap();
    let mut agent = A2CAgent::builder()
        .network_config(network_config)
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .batch_size(4)
        .training_horizon(4)
        .build()
        .unwrap();
    let models = SeparatePPOModels::builder()
        .actor(&mut actor)
        .actor_optimizer(&mut actor_optimizer)
        .critic(&mut critic)
        .critic_optimizer(&mut critic_optimizer)
        .build();
    agent.learn(models, &mut env, 4).unwrap();
    assert_eq!(env.reset().unwrap().dtype(), DType::F32);
}

#[test]
fn sac_updates_f64_networks_from_native_f32_observations() {
    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let cast_rewards = std::cell::Cell::new(false);
    let mut env = OutputMapMultiGymWrapper::new(cartpole(), Ok, |step| {
        if cast_rewards.get() {
            f64_rewards(step)
        } else {
            Ok(step)
        }
    });
    let mut policy = ProbabilisticPolicyModel::new(model(4, 2, &device), CategoricalDistribution);
    let mut policy_optimizer = SgdConfig::new().init();
    let mut critics = vec![OnlineTarget::new(DiscreteVectorHeadCritic::new(model(
        4, 2, &device,
    )))];
    let mut critic_optimizers = vec![SgdConfig::new().init()];
    let mut agent = SACAgent::builder()
        .dtype(DType::F64)
        .policy_learning_rate(0.01)
        .critic_learning_rates(vec![0.01])
        .entropy_configuration(SACEntropyConfiguration::fixed(0.1).unwrap())
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(8)
        .batch_size(2)
        .training_start(0)
        .training_horizon(4)
        .build()
        .unwrap();
    assert!(matches!(
        agent.learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_optimizer)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_optimizers)
                .build(),
            &mut env,
            4,
        ),
        Err(SACError::ReplayStorageError(SACReplayError::Storage(
            modurl::buffers::experience_replay::ReplayStorageError::DTypeMismatch {
                field: "rewards",
                expected: DType::F64,
                actual: DType::F32,
            }
        )))
    ));
    cast_rewards.set(true);
    agent
        .learn(
            SACModels::builder()
                .policy(&mut policy)
                .policy_optimizer(&mut policy_optimizer)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_optimizers)
                .build(),
            &mut env,
            4,
        )
        .unwrap();
    assert_eq!(env.reset().unwrap().dtype(), DType::F32);
}

#[derive(Module, Debug)]
struct Float64ContinuousCritic {
    model: MLP,
}

impl ActionValueCriticNetwork for Float64ContinuousCritic {
    type ActionKind = Float;
    type Error = ActionValueCriticError<ModelError>;

    /// Casts observations [batch_size, 3] explicitly to F64 and evaluates F64 actions [batch_size, 1], returning Q values [batch_size, 1].
    fn replay_values(
        &self,
        observations: &Tensor<2>,
        actions: &Tensor<2>,
    ) -> Result<Tensor<2>, Self::Error> {
        <modurl::agents::action_value_critic::ScalarStateActionCritic<MLP> as ActionValueCriticNetwork<Tensor<2>, 2, 3>>::replay_values(
            &modurl::agents::action_value_critic::ScalarStateActionCritic::new(self.model.clone()), &observations.clone().cast(DType::F64), actions)
    }

    /// Casts observations [batch_size, 3] explicitly to F64 and evaluates candidates [batch_size, candidates, 1], returning [batch_size, candidates, 1].
    fn policy_values(
        &self,
        observations: &Tensor<2>,
        actions: &Tensor<3>,
    ) -> Result<Tensor<3>, Self::Error> {
        <modurl::agents::action_value_critic::ScalarStateActionCritic<MLP> as ActionValueCriticNetwork<Tensor<2>, 2, 3>>::policy_values(
            &modurl::agents::action_value_critic::ScalarStateActionCritic::new(self.model.clone()), &observations.clone().cast(DType::F64), actions)
    }

    /// Evaluates F64 candidates [batch_size, candidates, 1] after casting observations [batch_size, 3]; preserves action gradients and omits critic gradients.
    fn actor_values(
        &self,
        observations: &Tensor<2>,
        actions: &Tensor<3>,
    ) -> Result<Tensor<3>, Self::Error> {
        <modurl::agents::action_value_critic::ScalarStateActionCritic<MLP> as ActionValueCriticNetwork<Tensor<2>, 2, 3>>::actor_values(
            &modurl::agents::action_value_critic::ScalarStateActionCritic::new(self.model.clone()), &observations.clone().cast(DType::F64), actions)
    }
}

fn continuous_critic(device: &Device) -> OnlineTarget<Float64ContinuousCritic> {
    OnlineTarget::new(Float64ContinuousCritic {
        model: model(4, 1, device).model,
    })
}

#[test]
fn ddpg_updates_f64_networks_from_native_f32_observations() {
    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let env = VectorizedGymWrapper::from(
        modurl_gym::classic_control::pendulum::PendulumV1::builder()
            .build()
            .unwrap(),
    );
    let mut env =
        OutputMapMultiGymWrapper::new(env, Ok::<_, std::convert::Infallible>, f64_rewards);
    let mut actor = OnlineTarget::new(model(3, 1, &device));
    let mut actor_optimizer = SgdConfig::new().init();
    let mut critic = continuous_critic(&device);
    let mut critic_optimizer = SgdConfig::new().init();
    let mut agent = DDPGAgent::builder()
        .dtype(DType::F64)
        .actor_learning_rate(0.01)
        .critic_learning_rate(0.01)
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(8)
        .batch_size(2)
        .training_start(0)
        .training_horizon(4)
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
    assert_eq!(observations.dtype(), DType::F32);
    assert_eq!(
        agent
            .act_deterministic(actor.online(), &observations)
            .unwrap()
            .dtype(),
        DType::F64
    );
}

#[test]
fn td3_updates_f64_networks_from_native_f32_observations() {
    let _guard = RNG_LOCK.lock().unwrap();
    let device = Device::flex().autodiff();
    let env = VectorizedGymWrapper::from(
        modurl_gym::classic_control::pendulum::PendulumV1::builder()
            .build()
            .unwrap(),
    );
    let mut env =
        OutputMapMultiGymWrapper::new(env, Ok::<_, std::convert::Infallible>, f64_rewards);
    let mut actor = OnlineTarget::new(model(3, 1, &device));
    let mut actor_optimizer = SgdConfig::new().init();
    let mut critics = vec![continuous_critic(&device), continuous_critic(&device)];
    let mut critic_optimizers = vec![SgdConfig::new().init(), SgdConfig::new().init()];
    let mut agent = TD3Agent::builder()
        .dtype(DType::F64)
        .actor_learning_rate(0.01)
        .critic_learning_rates(vec![0.01, 0.01])
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_capacity(8)
        .batch_size(2)
        .training_start(0)
        .training_horizon(4)
        .build()
        .unwrap();
    let models = TD3Models::builder()
        .actor(&mut actor)
        .actor_optimizer(&mut actor_optimizer)
        .critics(&mut critics)
        .critic_optimizers(&mut critic_optimizers)
        .build();
    agent.learn(models, &mut env, 4).unwrap();
    let observations = env.reset().unwrap();
    assert_eq!(observations.dtype(), DType::F32);
    assert_eq!(
        agent
            .act_deterministic(actor.online(), &observations)
            .unwrap()
            .dtype(),
        DType::F64
    );
}
