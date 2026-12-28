use burn::{
    module::Module,
    nn::{Initializer, Relu, Tanh},
    optim::AdamWConfig,
    tensor::{DType, Device, Tensor},
};
use modurl::prelude::*;
use modurl_gym::{
    EnvironmentError,
    classic_control::{cartpole::CartPoleV1, pendulum::PendulumV1},
};
use serde::Deserialize;
use serde_json::json;
use std::time::Instant;

use crate::{
    RESULT_PREFIX, Result,
    cli::{Target, positive},
    debug_error, phases,
    runner::{WORKLOADS, Workload},
    select_device,
    worker::PpoUpdates,
};

#[derive(Deserialize)]
struct Common {
    seed: u64,
    hidden_width: usize,
    trainable_parameters: usize,
    learning_rate: f64,
    adam_epsilon: f32,
    gamma: f64,
    observation_shape: [usize; 1],
    actions: usize,
}

impl Common {
    fn optimizer(&self) -> AdamWConfig {
        AdamWConfig::new()
            .with_epsilon(self.adam_epsilon)
            .with_weight_decay(0.0)
    }

    fn check_parameters(&self, actual: usize) -> Result<()> {
        if actual != self.trainable_parameters {
            return Err(format!(
                "expected {} parameters, built {actual}",
                self.trainable_parameters
            )
            .into());
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct PpoConfig {
    #[serde(flatten)]
    common: Common,
    environments: usize,
    rollout_size: usize,
    mini_batch_size: usize,
    ppo_epochs: usize,
    gae_lambda: f64,
    clip_range: f64,
    entropy_coefficient: f64,
    value_coefficient: f64,
    max_gradient_norm: f64,
}

struct Timing {
    seconds: f64,
    updates: usize,
    actor_updates: Option<usize>,
}

fn ppo(
    config: &PpoConfig,
    run: &Workload,
    steps: usize,
    device: &Device,
    profile: bool,
) -> Result<Timing> {
    let cfg = &config.common;
    let environments = (0..config.environments)
        .map(|index| CartPoleV1::builder().seed(cfg.seed + index as u64).build())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut env = DeviceMultiGymWrapper::new(
        phases::Environment(VectorizedGymWrapper::new(environments)?, profile),
        Device::flex(),
        device.clone(),
    );
    let network = |outputs, gain| {
        MLP::builder()
            .input_size(cfg.observation_shape[0])
            .output_size(outputs)
            .hidden_layer_sizes(vec![cfg.hidden_width; 2])
            .activation(Tanh)
            .hidden_initializer(Initializer::Orthogonal {
                gain: 2.0_f64.sqrt(),
            })
            .output_initializer(Initializer::Orthogonal { gain })
            .options((device, DType::F32))
            .build()
    };
    let actor = network(cfg.actions, 0.01)?;
    let mut critic = network(1, 1.0)?;
    cfg.check_parameters(actor.num_params() + critic.num_params())?;
    let mut actor = ProbabilisticPolicyModel::new(actor, CategoricalDistribution);
    let mut actor_optimizer = cfg.optimizer().init();
    let mut critic_optimizer = cfg.optimizer().init();
    let network_config = SeparatePPOConfig::builder()
        .actor_learning_rate(cfg.learning_rate)
        .critic_learning_rate(cfg.learning_rate)
        .combined_loss(true)
        .build()?;
    let mut logger = PpoUpdates::new(run.warmup_steps);
    let mut agent = PPOAgent::builder()
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .network_config(network_config)
        .batch_size(config.rollout_size)
        .mini_batch_size(config.mini_batch_size)
        .num_epochs(config.ppo_epochs)
        .gamma(cfg.gamma)
        .advantage_estimator(GAE::new(config.gae_lambda)?)
        .normalize_advantage(true)
        .clip_range(ConstantSchedule::new(config.clip_range))
        .clip_value_loss(true)
        .vf_coef(config.value_coefficient)
        .ent_coef(config.entropy_coefficient)
        .gradient_clip(config.max_gradient_norm)
        .training_horizon(run.warmup_steps + steps)
        .logger(&mut logger)
        .build()
        .map_err(debug_error)?;
    agent
        .learn(
            SeparatePPOModels::builder()
                .actor(&mut actor)
                .actor_optimizer(&mut actor_optimizer)
                .critic(&mut critic)
                .critic_optimizer(&mut critic_optimizer)
                .build(),
            &mut env,
            run.warmup_steps,
        )
        .map_err(debug_error)?;
    if agent.schedule_progress().elapsed_steps() != run.warmup_steps {
        return Err("PPO did not collect the intended warmup transitions".into());
    }
    device.sync()?;
    phases::start();
    let start = Instant::now();
    agent
        .learn(
            SeparatePPOModels::builder()
                .actor(&mut actor)
                .actor_optimizer(&mut actor_optimizer)
                .critic(&mut critic)
                .critic_optimizer(&mut critic_optimizer)
                .build(),
            &mut env,
            steps,
        )
        .map_err(debug_error)?;
    device.sync()?;
    let seconds = start.elapsed().as_secs_f64();
    if agent.schedule_progress().elapsed_steps() != run.warmup_steps + steps {
        return Err("PPO did not collect the intended transitions".into());
    }
    let updates = logger.finish(steps, config.mini_batch_size, config.ppo_epochs)?;
    Ok(Timing {
        seconds,
        updates,
        actor_updates: None,
    })
}

#[derive(Deserialize)]
struct Td3Config {
    #[serde(flatten)]
    common: Common,
    replay_capacity: usize,
    batch_size: usize,
    random_steps: usize,
    policy_delay: usize,
    normalized_action_limit: f32,
    torque_scale: f64,
    max_episode_steps: usize,
    tau: f64,
    exploration_noise: f64,
    target_policy_noise: f64,
    target_noise_clip: f64,
}

struct NormalizedPendulum {
    gym: PendulumV1,
    action_limit: f32,
    torque_scale: f64,
}

impl Gym for NormalizedPendulum {
    type Error = EnvironmentError;
    type ActionSpace = BoxSpace;
    type ObservationSpace = BoxSpace;

    fn reset(&mut self) -> std::result::Result<ResetInfo, Self::Error> {
        self.gym.reset()
    }

    /// Scales the normalized action shaped `[1]` into Pendulum torque.
    fn step(&mut self, action: Tensor<1>) -> std::result::Result<StepInfo, Self::Error> {
        self.gym.step(action * self.torque_scale)
    }

    fn action_space(&self) -> Self::ActionSpace {
        BoxSpace::new_with_universal_bounds(
            [1, 1],
            -self.action_limit,
            self.action_limit,
            &Device::flex(),
        )
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.gym.observation_space()
    }
}

struct Td3Timing<'a> {
    device: &'a Device,
    warmup: usize,
    start: Option<std::result::Result<Instant, burn::tensor::ExecutionError>>,
    updates: usize,
    actor_updates: usize,
}

impl TD3Logger for Td3Timing<'_> {
    fn log(&mut self, entry: &DeterministicActorCriticLogEntry) {
        if entry.collection_timestep > self.warmup {
            self.updates += 1;
            self.actor_updates += usize::from(entry.actor_updated);
        }
    }

    fn log_collection(&mut self, entry: &DeterministicActorCriticCollectionLogEntry) {
        if entry.collection_timestep == self.warmup {
            self.start = Some(self.device.sync().map(|()| {
                phases::start();
                Instant::now()
            }));
        }
    }
}

fn td3(
    config: &Td3Config,
    run: &Workload,
    steps: usize,
    device: &Device,
    profile: bool,
) -> Result<Timing> {
    let cfg = &config.common;
    let gym = TimeLimitGym::new(
        NormalizedPendulum {
            gym: PendulumV1::builder().seed(cfg.seed).build()?,
            action_limit: config.normalized_action_limit,
            torque_scale: config.torque_scale,
        },
        config.max_episode_steps,
    )?;
    let mut env = DeviceMultiGymWrapper::new(
        phases::Environment(VectorizedGymWrapper::from(gym), profile),
        Device::flex(),
        device.clone(),
    );
    let actor = MLP::builder()
        .input_size(cfg.observation_shape[0])
        .output_size(cfg.actions)
        .hidden_layer_sizes(vec![cfg.hidden_width; 2])
        .activation(Relu)
        .output_activation(Tanh)
        .options((device, DType::F32))
        .build()?;
    let mut critic_params = 0;
    let mut critics = Vec::new();
    let mut critic_optimizers = Vec::new();
    for _ in 0..2 {
        let critic = MLP::builder()
            .input_size(cfg.observation_shape[0] + cfg.actions)
            .output_size(1)
            .hidden_layer_sizes(vec![cfg.hidden_width; 2])
            .activation(Relu)
            .options((device, DType::F32))
            .build()?;
        critic_params += critic.num_params();
        critics.push(OnlineTarget::new(ScalarStateActionCritic::new(critic)));
        critic_optimizers.push(cfg.optimizer().init());
    }
    cfg.check_parameters(actor.num_params() + critic_params)?;
    let mut actor = OnlineTarget::new(actor);
    let mut actor_optimizer = cfg.optimizer().init();
    let mut timing = Td3Timing {
        device,
        warmup: run.warmup_steps,
        start: None,
        updates: 0,
        actor_updates: 0,
    };
    let mut agent = TD3Agent::builder()
        .actor_learning_rate(cfg.learning_rate)
        .critic_learning_rates(vec![cfg.learning_rate, cfg.learning_rate])
        .action_space(env.action_space())
        .observation_space(env.observation_space())
        .replay_device(Device::flex())
        .replay_capacity(config.replay_capacity)
        .batch_size(config.batch_size)
        .training_start(config.random_steps)
        .update_frequency(1)
        .actor_update_interval(config.policy_delay)
        .exploration_noise(config.exploration_noise)
        .target_policy_noise(config.target_policy_noise)
        .target_noise_clip(config.target_noise_clip)
        .gamma(cfg.gamma)
        .tau(config.tau)
        .training_horizon(run.warmup_steps + steps)
        .logger(&mut timing)
        .build()?;
    agent
        .learn(
            TD3Models::builder()
                .actor(&mut actor)
                .actor_optimizer(&mut actor_optimizer)
                .critics(&mut critics)
                .critic_optimizers(&mut critic_optimizers)
                .build(),
            &mut env,
            run.warmup_steps + steps,
        )
        .map_err(debug_error)?;
    device.sync()?;
    let collected = agent.schedule_progress().elapsed_steps();
    let seconds = timing
        .start
        .ok_or("TD3 did not reach its warmup boundary")??
        .elapsed()
        .as_secs_f64();
    if collected != run.warmup_steps + steps {
        return Err("TD3 did not collect the intended transitions".into());
    }
    Ok(Timing {
        seconds,
        updates: timing.updates,
        actor_updates: Some(timing.actor_updates),
    })
}

pub(crate) fn run(arguments: impl IntoIterator<Item = String>) -> Result<()> {
    let mut name = None;
    let mut target = None;
    let mut steps = None;
    let mut threads = 1;
    let mut profile = false;
    let mut arguments = arguments.into_iter();
    while let Some(flag) = arguments.next() {
        if flag == "--phases" {
            profile = true;
            continue;
        }
        let value = arguments
            .next()
            .ok_or_else(|| format!("missing value after {flag}"))?;
        match flag.as_str() {
            "--run" => name = Some(value),
            "--device" => target = Some(Target::parse(&value)?),
            "--steps" => steps = Some(positive(&flag, &value)?),
            "--threads" => threads = positive(&flag, &value)?,
            _ => return Err(format!("unknown worker flag: {flag}").into()),
        }
    }
    let name = name.ok_or("missing worker --run")?;
    let run = WORKLOADS
        .iter()
        .find(|run| !run.atari && run.name == name)
        .ok_or("unknown classic-control run")?;
    let target = target.ok_or("missing worker --device")?;
    let steps = run.measured_steps(steps)?;
    let config = run.config()?;
    let seed = config["seed"].as_u64().ok_or("missing workload seed")?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let device = select_device(target.device(), "native")?.autodiff();
    Device::flex().seed(seed);
    device.seed(seed);
    let (timing, phase_seconds) = phases::run(profile, &device, || match run.name {
        "ppo-cartpole" => ppo(
            &serde_json::from_value(config.clone())?,
            run,
            steps,
            &device,
            profile,
        ),
        "td3-pendulum" => td3(
            &serde_json::from_value(config.clone())?,
            run,
            steps,
            &device,
            profile,
        ),
        _ => Err("unimplemented classic-control run".into()),
    })?;
    let mut output = json!({
        "run": run.name, "algorithm": run.algorithm, "framework": "modurl",
        "framework_version": "0.1.0 (workspace)", "backend": format!("burn 0.23.0-pre.4 ({})", target.backend()),
        "device": target, "threads": threads, "measured_steps": steps, "warmup_steps": run.warmup_steps,
        "worker_kind": "none", "environment_workers": 0,
        "optimizer_steps": timing.updates, "actor_updates": timing.actor_updates,
        "elapsed_seconds": timing.seconds, "steps_per_second": steps as f64 / timing.seconds,
        "config": config,
        "phase_seconds": phase_seconds,
    });
    crate::optimization::add_settings(&mut output, target);
    println!("{RESULT_PREFIX}{output}");
    Ok(())
}
