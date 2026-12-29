use burn::{
    module::Module,
    nn::Initializer,
    optim::AdamWConfig,
    tensor::{DType, Device, Int, Tensor},
};
use modurl::prelude::*;
use serde_json::{Value, json};
use std::{error::Error, fmt::Debug, path::PathBuf, time::Instant};

use crate::support::{
    atari,
    nature_cnn::{NatureCnn, NatureCnnError},
    rnd,
};

#[cfg(feature = "tracing")]
use crate::profile;
use crate::runner::{WORKLOADS, Workload};
use crate::{cli::PhaseMode, phases};
use crate::{debug_error, select_device, worker::PpoUpdates};

const SEED: u64 = 42;
#[cfg(test)]
const PPO_ENV_COUNT: usize = 32;
#[cfg(test)]
const PPO_ROLLOUT_SIZE: usize = PPO_ENV_COUNT * 128;
#[cfg(test)]
const DQN_REPLAY_CAPACITY: usize = 1_000_000;
#[cfg(test)]
const DQN_TRAINING_START: usize = 80_000;

#[derive(Debug)]
struct Args {
    algorithm: String,
    device: String,
    backend: String,
    trace: Option<PathBuf>,
    trace_sync: bool,
    rom: PathBuf,
    steps: usize,
    warmup_steps: usize,
    threads: usize,
    workload: Workload,
    config: Value,
    phases: bool,
    phase_mode: PhaseMode,
}

impl Args {
    fn parse(arguments: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut algorithm = "ppo".to_owned();
        let mut device = "cuda".to_owned();
        let mut backend = "native".to_owned();
        let mut trace = None;
        let mut trace_sync = false;
        let mut rom = None;
        let mut steps = None;
        let mut threads = 1;
        let mut num_envs = None;
        let mut phases = false;
        let mut phase_mode = PhaseMode::default();
        let mut arguments = arguments.into_iter();
        while let Some(flag) = arguments.next() {
            if flag == "--phases" {
                phases = true;
                continue;
            }
            let value = arguments
                .next()
                .ok_or_else(|| format!("missing value after {flag}"))?;
            match flag.as_str() {
                "--algorithm" => algorithm = value,
                "--phase-mode" => {
                    phase_mode = PhaseMode::parse(&value)?;
                    phases = true;
                }
                "--device" => device = value,
                "--backend" => backend = value,
                "--trace" => trace = Some(PathBuf::from(value)),
                "--trace-sync" => {
                    trace_sync = value
                        .parse()
                        .map_err(|_| "--trace-sync requires true or false")?
                }
                "--rom" => rom = Some(PathBuf::from(value)),
                "--steps" => steps = Some(value.parse().map_err(|_| "invalid --steps")?),
                "--threads" => threads = value.parse().map_err(|_| "invalid --threads")?,
                "--num-envs" => {
                    num_envs = Some(
                        crate::cli::positive(&flag, &value).map_err(|error| error.to_string())?,
                    )
                }
                _ => return Err(format!("unknown argument: {flag}")),
            }
        }
        let workload = WORKLOADS
            .iter()
            .find(|run| run.atari && run.algorithm == algorithm)
            .ok_or_else(|| format!("unsupported algorithm: {algorithm}"))?
            .with_num_envs(num_envs)
            .map_err(|error| error.to_string())?;
        let steps = workload
            .measured_steps(steps)
            .map_err(|error| error.to_string())?;
        let config = workload.config().map_err(|error| error.to_string())?;
        let parsed = Self {
            algorithm,
            device,
            backend,
            trace,
            trace_sync,
            rom: rom.ok_or("--rom requires a local Atari ROM path")?,
            steps,
            warmup_steps: workload.warmup_steps,
            threads,
            workload,
            config,
            phases,
            phase_mode,
        };
        if parsed.phase_mode == PhaseMode::GpuTimeline && parsed.device != "cuda" {
            return Err("gpu-timeline phase mode requires CUDA".to_owned());
        }
        if parsed.threads == 0 || parsed.steps == 0 {
            return Err("--threads and --steps must be nonzero".to_owned());
        }
        if parsed.trace.is_some() && parsed.algorithm != "ppo" {
            return Err("--trace requires --algorithm ppo".to_owned());
        }
        if parsed.trace_sync && parsed.trace.is_none() {
            return Err("--trace-sync requires --trace".to_owned());
        }
        if parsed.trace.is_some() && !cfg!(feature = "tracing") {
            return Err("--trace requires --features tracing".to_owned());
        }
        if !parsed.rom.is_file() {
            return Err(format!("ROM file does not exist: {}", parsed.rom.display()));
        }
        Ok(parsed)
    }
}

#[derive(Module, Debug)]
struct AtariQNetwork {
    encoder: NatureCnn,
    head: MLP,
}

struct DQNTimingLogger {
    device: Device,
    warmup_steps: usize,
    start: Option<Instant>,
    sync_error: Option<burn::tensor::ExecutionError>,
    updates: usize,
}

impl<I> DQNLogger<I> for DQNTimingLogger {
    fn log(&mut self, _entry: &QLogEntry) {
        self.updates += 1;
    }

    fn log_collection(&mut self, entry: &QCollectionLogEntry<I>) {
        if entry.collection_timestep == self.warmup_steps {
            match self.device.sync() {
                Ok(()) => {
                    phases::start();
                    self.start = Some(Instant::now());
                }
                Err(error) => self.sync_error = Some(error),
            }
        }
    }
}

impl AtariQNetwork {
    fn new(device: &Device) -> Result<Self, ModelError> {
        let bound = 1.0 / 512.0f64.sqrt();
        Ok(Self {
            encoder: NatureCnn::new(device, false)?,
            head: MLP::builder()
                .input_size(512)
                .output_size(4)
                .hidden_layer_sizes(vec![])
                .output_initializer(Initializer::Uniform {
                    min: -bound,
                    max: bound,
                })
                .options((device, DType::F32))
                .build()?,
        })
    }
}

impl Forward<Tensor<4, Int>> for AtariQNetwork {
    type Output = Tensor<2>;
    type Error = NatureCnnError;

    /// Maps U8 [batch_size, 4, 84, 84] to F32 Q values [batch_size, 4] on the model device.
    /// The encoder converts and normalizes observations; both model stages preserve gradients.
    fn forward(&self, observations: Tensor<4, Int>) -> Result<Tensor<2>, Self::Error> {
        Ok(self.head.forward(self.encoder.forward(observations)?)?)
    }
}

impl QNetwork<Tensor<4, Int>> for AtariQNetwork {}

fn ppo(args: &Args, device: &Device) -> Result<(f64, usize), Box<dyn Error>> {
    let action_count = if args.algorithm == "rnd" { 18 } else { 4 };
    let max_episode_frames = args.config["max_episode_frames"].as_u64().unwrap() as usize;
    let action_space = Discrete::new(action_count)?;
    let constructors = (0..args.config["environments"].as_u64().unwrap() as usize)
        .map(|index| {
            let rom = args.rom.clone();
            move || {
                let env = atari::make_atari_env(
                    rom,
                    (SEED + index as u64) as i32,
                    max_episode_frames,
                    false,
                );
                assert_eq!(
                    env.action_space().get_possible_values(),
                    action_count,
                    "wrong ROM for workload"
                );
                env
            }
        })
        .collect();
    let envs = MultithreadedVectorizedGymWrapper::new(
        constructors,
        atari::FrameObservationSpace,
        action_space.clone(),
    )
    .map_err(debug_error)?;
    let mut envs = DeviceMultiGymWrapper::new(
        phases::Environment(envs, args.phases),
        Device::flex(),
        device.clone(),
    );
    if args.algorithm == "rnd" {
        let target_network = rnd::Network::new(device, false)?;
        let mut predictor_network = rnd::Network::new(device, true)?;
        let mut rnd_optimizer = AdamWConfig::new()
            .with_epsilon(args.config["adam_epsilon"].as_f64().unwrap() as f32)
            .with_weight_decay(0.0)
            .init();
        let mut rnd_wrapper = RndMultiGymWrapper::builder()
            .gym(envs)
            .learning_rate(args.config["learning_rate"].as_f64().unwrap())
            .extrinsic_coef(args.config["extrinsic_coefficient"].as_f64().unwrap())
            .intrinsic_coef(args.config["intrinsic_coefficient"].as_f64().unwrap())
            .gamma_intrinsic(args.config["intrinsic_gamma"].as_f64().unwrap())
            .update_interval(args.config["rnd_update_interval"].as_u64().unwrap() as usize)
            .update_proportion(args.config["rnd_update_proportion"].as_f64().unwrap())
            .gradient_clip(args.config["max_gradient_norm"].as_f64().unwrap())
            .build()?;
        let mut envs = rnd_wrapper.bind(
            RndModels::builder()
                .target_network(&target_network)
                .predictor_network(&mut predictor_network)
                .optimizer(&mut rnd_optimizer)
                .build(),
        );
        return train_ppo(args, device, action_count, &mut envs);
    }
    train_ppo(args, device, action_count, &mut envs)
}

fn train_ppo<I, G>(
    args: &Args,
    device: &Device,
    action_count: usize,
    envs: &mut G,
) -> Result<(f64, usize), Box<dyn Error>>
where
    G: MultiGym<I, ActionSpace = Discrete, ObservationSpace = atari::FrameObservationSpace>,
    G::Error: Debug,
{
    let config = &args.config;
    let mut cnn = NatureCnn::new(device, true)?;
    let actor = MLP::builder()
        .input_size(512)
        .output_size(action_count)
        .hidden_layer_sizes(vec![])
        .output_initializer(Initializer::Orthogonal { gain: 0.01 })
        .options((device, DType::F32))
        .build()?;
    let mut critic = MLP::builder()
        .input_size(512)
        .output_size(1)
        .hidden_layer_sizes(vec![])
        .output_initializer(Initializer::Orthogonal { gain: 1.0 })
        .options((device, DType::F32))
        .build()?;
    assert_eq!(
        cnn.num_params() + actor.num_params() + critic.num_params(),
        config["trainable_parameters"].as_u64().unwrap() as usize
    );
    let mut actor = ProbabilisticPolicyModel::new(actor, CategoricalDistribution);
    let mut optimizer = AdamWConfig::new()
        .with_epsilon(config["adam_epsilon"].as_f64().unwrap() as f32)
        .with_weight_decay(0.0)
        .init();
    let network_config = SharedPPOConfig::builder()
        .learning_rate(config["learning_rate"].as_f64().unwrap())
        .build()?;
    let mut logger = PpoUpdates::new(args.warmup_steps);
    let mini_batch_size = config["mini_batch_size"].as_u64().unwrap() as usize;
    let epochs = config["ppo_epochs"].as_u64().unwrap() as usize;
    let mut agent = PPOAgent::builder()
        .action_space(envs.action_space())
        .observation_space(envs.observation_space())
        .network_config(network_config)
        .batch_size(config["rollout_size"].as_u64().unwrap() as usize)
        .mini_batch_size(mini_batch_size)
        .num_epochs(epochs)
        .gamma(config["gamma"].as_f64().unwrap())
        .advantage_estimator(GAE::new(config["gae_lambda"].as_f64().unwrap())?)
        .clip_range(ConstantSchedule::new(
            config["clip_range"].as_f64().unwrap(),
        ))
        .clip_value_loss(true)
        .vf_coef(config["value_coefficient"].as_f64().unwrap())
        .ent_coef(config["entropy_coefficient"].as_f64().unwrap())
        .gradient_clip(config["max_gradient_norm"].as_f64().unwrap())
        .training_horizon(args.warmup_steps + args.steps)
        .logger(&mut logger)
        .build()
        .map_err(debug_error)?;
    agent
        .learn(
            SharedPPOModels::builder()
                .shared(&mut cnn)
                .actor(&mut actor)
                .critic(&mut critic)
                .optimizer(&mut optimizer)
                .build(),
            envs,
            args.warmup_steps,
        )
        .map_err(debug_error)?;
    if agent.schedule_progress().elapsed_steps() != args.warmup_steps {
        return Err("PPO did not collect the intended warmup transitions".into());
    }
    device.sync()?;
    phases::start();
    let mut measure = || {
        let start = Instant::now();
        agent
            .learn(
                SharedPPOModels::builder()
                    .shared(&mut cnn)
                    .actor(&mut actor)
                    .critic(&mut critic)
                    .optimizer(&mut optimizer)
                    .build(),
                envs,
                args.steps,
            )
            .map_err(debug_error)?;
        device.sync()?;
        Ok::<_, Box<dyn Error>>(start.elapsed().as_secs_f64())
    };
    #[cfg(feature = "tracing")]
    let elapsed = if let Some(path) = &args.trace {
        profile::record(path, device, args.trace_sync, || {
            agent
                .learn(
                    SharedPPOModels::builder()
                        .shared(&mut cnn)
                        .actor(&mut actor)
                        .critic(&mut critic)
                        .optimizer(&mut optimizer)
                        .build(),
                    envs,
                    args.steps,
                )
                .map_err(debug_error)
        })?
    } else {
        measure()?
    };
    #[cfg(not(feature = "tracing"))]
    let elapsed = measure()?;
    if agent.schedule_progress().elapsed_steps() != args.warmup_steps + args.steps {
        return Err("PPO did not collect the intended measured transitions".into());
    }
    Ok((elapsed, logger.finish(args.steps, mini_batch_size, epochs)?))
}

fn dqn(args: &Args, device: &Device) -> Result<(f64, usize), Box<dyn Error>> {
    let config = &args.config;
    let envs = VectorizedGymWrapper::new(vec![atari::make_atari_env(
        args.rom.clone(),
        SEED as i32,
        config["max_episode_frames"].as_u64().unwrap() as usize,
        false,
    )])
    .map_err(debug_error)?;
    let mut envs = DeviceMultiGymWrapper::new(
        phases::Environment(envs, args.phases),
        Device::flex(),
        device.clone(),
    );
    if envs.action_space().get_possible_values() != 4 {
        return Err("Breakout requires its four-action minimal action set".into());
    }
    let online = AtariQNetwork::new(device)?;
    assert_eq!(online.num_params(), 1_686_180);
    let mut network = OnlineTarget::new(online);
    let horizon = args.warmup_steps + args.steps;
    let mut logger = DQNTimingLogger {
        device: device.clone(),
        warmup_steps: args.warmup_steps,
        start: None,
        sync_error: None,
        updates: 0,
    };
    let mut optimizer = AdamWConfig::new()
        .with_epsilon(config["adam_epsilon"].as_f64().unwrap() as f32)
        .with_weight_decay(0.0)
        .init();
    let initial = config["epsilon_initial"].as_f64().unwrap();
    let final_ = config["epsilon_final"].as_f64().unwrap();
    let annealing_steps = config["epsilon_annealing_steps"].as_f64().unwrap();
    let update_frequency = config["update_frequency"].as_u64().unwrap() as usize;
    let training_start = config["training_start"].as_u64().unwrap() as usize;
    let mut agent = DQNAgent::builder()
        .action_space(envs.action_space())
        .observation_space(envs.observation_space())
        .logger(&mut logger)
        .learning_rate(config["learning_rate"].as_f64().unwrap())
        .replay_capacity(config["replay_capacity"].as_u64().unwrap() as usize)
        .batch_size(config["batch_size"].as_u64().unwrap() as usize)
        .training_start(training_start + 1)
        .update_frequency(update_frequency)
        .target_update_interval(config["target_update_interval"].as_u64().unwrap() as usize)
        .gamma(config["gamma"].as_f64().unwrap())
        .training_horizon(horizon)
        .epsilon_schedule(move |progress: f64| {
            initial - (initial - final_) * (progress * horizon as f64 / annealing_steps).min(1.0)
        })
        .replay_device(Device::flex())
        .build()
        .map_err(debug_error)?;
    agent
        .learn(
            QModels::builder()
                .network(&mut network)
                .optimizer(&mut optimizer)
                .build(),
            &mut envs,
            horizon,
        )
        .map_err(debug_error)?;
    if agent.schedule_progress().elapsed_steps() != horizon {
        return Err("DQN did not collect the intended transitions".into());
    }
    device.sync()?;
    if let Some(error) = logger.sync_error {
        return Err(error.into());
    }
    let start = logger
        .start
        .ok_or("DQN did not reach its warmup boundary")?;
    let elapsed = start.elapsed().as_secs_f64();
    let warmup_updates =
        (args.warmup_steps / update_frequency).saturating_sub(training_start / update_frequency);
    let updates = logger
        .updates
        .checked_sub(warmup_updates)
        .ok_or("DQN did not complete its warmup updates")?;
    let expected = args
        .workload
        .expected_updates(config, args.steps)
        .ok_or("too many DQN updates")?;
    if updates != expected {
        return Err(format!("DQN performed {} updates, expected {}", updates, expected).into());
    }
    Ok((elapsed, updates))
}

pub(crate) fn run(arguments: impl IntoIterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let args = Args::parse(arguments).map_err(|error| format!("argument error: {error}"))?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .build_global()?;
    let device = select_device(&args.device, &args.backend)?.autodiff();
    Device::flex().seed(SEED);
    device.seed(SEED);
    let ((elapsed, updates), phase_seconds) =
        phases::run(args.phases, args.phase_mode, &device, || {
            match args.algorithm.as_str() {
                "ppo" | "rnd" => ppo(&args, &device),
                "dqn" => dqn(&args, &device),
                _ => unreachable!(),
            }
        })?;
    let mut output = json!({ "algorithm": args.algorithm, "framework": "modurl", "framework_version": "0.1.0 (workspace)",
        "backend": format!("burn 0.23.0-pre.4 ({})", args.backend), "device": args.device, "threads": args.threads,
        "ale_version": "0.6 (bundled)",
        "trace": args.trace,
        "phase_seconds": phase_seconds,
        "timing_mode": if args.trace_sync { "synchronized trace" } else if args.trace.is_some() { "host trace" } else { "untraced" },
        "environment_workers": if args.algorithm == "dqn" { json!(0) } else { args.config["environments"].clone() },
        "worker_kind": if args.algorithm == "dqn" { "none" } else { "threads" },
        "measured_steps": args.steps, "warmup_steps": args.warmup_steps, "elapsed_seconds": elapsed,
        "optimizer_steps": updates,
        "steps_per_second": args.steps as f64 / elapsed, "config": args.config });
    crate::optimization::add_settings(&mut output, crate::cli::Target::parse(&args.device)?);
    println!("BENCH_RESULT={output}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn ppo_defaults_to_ten_warmup_rollouts() {
        let args = Args::parse(
            ["--rom", concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")]
                .into_iter()
                .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(args.warmup_steps, 40_960);
    }

    #[test]
    fn dqn_uses_fixed_warmup() {
        let args = Args::parse(
            [
                "--algorithm",
                "dqn",
                "--rom",
                concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"),
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .unwrap();
        assert_eq!(args.warmup_steps, 80_004);
    }

    #[test]
    fn warmup_override_is_rejected_as_unknown_argument() {
        let flag = ["--warmup", "-steps"].concat();
        let args = [
            "--rom".to_owned(),
            concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml").to_owned(),
            flag.clone(),
            "4096".to_owned(),
        ];
        assert_eq!(
            Args::parse(args).unwrap_err(),
            format!("unknown argument: {flag}")
        );
    }

    #[test]
    fn libtorch_is_rejected_instead_of_falling_back_to_native() {
        assert_eq!(
            select_device("cpu", "libtorch").unwrap_err(),
            "Burn 0.23 removed the LibTorch backend; use --backend native"
        );
    }

    #[cfg(any(feature = "cuda", feature = "tracing"))]
    struct ByteGym;

    #[cfg(any(feature = "cuda", feature = "tracing"))]
    impl Gym<(), 2> for ByteGym {
        type Error = std::convert::Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = atari::FrameObservationSpace;

        /// Returns a CPU U8 item [4, 84, 84].
        fn reset(&mut self) -> Result<ResetInfo<(), Tensor<3, Int>>, Self::Error> {
            Ok(ResetInfo {
                observation: Tensor::zeros([4, 84, 84], (&Device::flex(), DType::U8)),
                info: (),
            })
        }

        /// Accepts CPU Int actions [1] and returns a CPU U8 item [4, 84, 84] with a scalar F32 reward.
        fn step(
            &mut self,
            action: Tensor<1, Int>,
        ) -> Result<StepInfo<(), Tensor<3, Int>>, Self::Error> {
            assert_eq!(action.device(), Device::flex());
            Ok(StepInfo {
                observation: Tensor::full([4, 84, 84], 127, (&Device::flex(), DType::U8)),
                reward: 1.0,
                terminated: false,
                truncated: true,
                info: (),
            })
        }

        fn action_space(&self) -> Discrete {
            Discrete::new(4).unwrap()
        }

        fn observation_space(&self) -> Self::ObservationSpace {
            atari::FrameObservationSpace
        }
    }

    #[cfg(feature = "tracing")]
    #[test]
    fn rnd_phase_captures_distillation_without_wrapping_environment_steps() {
        #[derive(Module, Debug)]
        struct ByteFeatures(MLP);

        impl Forward<Tensor<4, Int>> for ByteFeatures {
            type Output = Tensor<2>;
            type Error = ModelError;

            /// Reduces frames [batch, 4, 84, 84] to one feature per observation [batch, 1].
            fn forward(&self, observations: Tensor<4, Int>) -> Result<Tensor<2>, ModelError> {
                self.0
                    .forward(observations.float().flatten::<2>(1, 3).mean_dim(1))
            }
        }

        let device = Device::flex().autodiff();
        let features = || {
            ByteFeatures(
                MLP::builder()
                    .input_size(1)
                    .output_size(1)
                    .options((&device, DType::F32))
                    .build()
                    .unwrap(),
            )
        };
        let env = DeviceMultiGymWrapper::new(
            phases::Environment(VectorizedGymWrapper::from(ByteGym), true),
            Device::flex(),
            device.clone(),
        );
        let target_network = features();
        let mut predictor_network = features();
        let mut optimizer = AdamWConfig::new().init();
        let mut wrapper = RndMultiGymWrapper::builder().gym(env).build().unwrap();
        let mut env = wrapper.bind(
            RndModels::builder()
                .target_network(&target_network)
                .predictor_network(&mut predictor_network)
                .optimizer(&mut optimizer)
                .build(),
        );
        let (_, times) = phases::run(true, PhaseMode::Synchronized, &device, || {
            env.reset().map_err(debug_error)?;
            phases::start();
            for _ in 0..2 {
                env.step(Tensor::zeros([1, 1], (&device, DType::U32)))
                    .map_err(debug_error)?;
            }
            Ok(())
        })
        .unwrap();
        let times = times.unwrap();
        assert!(wrapper.last_predictor_loss().is_some());
        assert!(times["rnd"] > 0.0);
        assert!(times["env_step"] > 0.0);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_dqn_trains_from_cpu_byte_replay_and_boolean_flags() {
        assert!(std::any::type_name::<burn_cubecl::Cube>().contains("Fusion<"));
        let device = Device::cuda(0).autodiff();
        let envs = VectorizedGymWrapper::new(vec![ByteGym]).unwrap();
        let mut envs = DeviceMultiGymWrapper::new(envs, Device::flex(), device.clone());
        let mut network = OnlineTarget::new(AtariQNetwork::new(&device).unwrap());
        let mut optimizer = AdamWConfig::new().init();
        let mut logger = DQNTimingLogger {
            device: device.clone(),
            warmup_steps: 2,
            start: None,
            sync_error: None,
            updates: 0,
        };
        let mut agent = DQNAgent::builder()
            .action_space(envs.action_space())
            .observation_space(envs.observation_space())
            .learning_rate(1e-4)
            .replay_capacity(8)
            .batch_size(2)
            .training_start(1)
            .update_frequency(1)
            .target_update_interval(2)
            .training_horizon(4)
            .logger(&mut logger)
            .replay_device(Device::flex())
            .build()
            .unwrap();
        agent
            .learn(
                QModels::builder()
                    .network(&mut network)
                    .optimizer(&mut optimizer)
                    .build(),
                &mut envs,
                4,
            )
            .unwrap();
        device.sync().unwrap();
        assert_eq!(logger.updates, 3);
        assert!(logger.start.is_some());
        assert!(logger.sync_error.is_none());
    }

    /// Checks U8 CPU observations [32, 4, 84, 84] and Int actions [32, 1] across native workers.
    #[test]
    fn parallel_native_workers_preserve_byte_frame_stacks() {
        let Some(rom) = env::var_os("MODURL_ALE_TEST_ROM") else {
            eprintln!("skipping: MODURL_ALE_TEST_ROM is not set");
            return;
        };
        let constructors = (0..PPO_ENV_COUNT)
            .map(|index| {
                let rom = PathBuf::from(rom.clone());
                move || atari::make_atari_env(rom, (SEED + index as u64) as i32, 400_000, false)
            })
            .collect();
        let mut envs = MultithreadedVectorizedGymWrapper::new(
            constructors,
            atari::FrameObservationSpace,
            Discrete::new(4).unwrap(),
        )
        .unwrap();
        let observations = envs.reset().unwrap();
        assert_eq!(observations.dims(), [PPO_ENV_COUNT, 4, 84, 84]);
        assert_eq!(observations.dtype(), DType::U8);
        assert_eq!(observations.device(), Device::flex());
        for _ in 0..4 {
            let step = envs
                .step(Tensor::<2, Int>::zeros(
                    [PPO_ENV_COUNT, 1],
                    (&Device::flex(), DType::U32),
                ))
                .unwrap();
            assert_eq!(step.observations.dtype(), DType::U8);
            assert_eq!(step.observations.dims(), [PPO_ENV_COUNT, 4, 84, 84]);
            assert_eq!(step.observations.device(), Device::flex());
        }
    }

    #[test]
    fn workload_preserves_native_observations_and_cpu_replay() {
        let workloads: Value = serde_json::from_str(include_str!("../workloads.json")).unwrap();
        assert_eq!(workloads["ppo"]["environments"], PPO_ENV_COUNT);
        assert_eq!(workloads["ppo"]["rollout_size"], PPO_ROLLOUT_SIZE);
        assert_eq!(workloads["dqn"]["replay_capacity"], DQN_REPLAY_CAPACITY);
        assert_eq!(workloads["dqn"]["training_start"], DQN_TRAINING_START);
        assert_eq!(workloads["dqn"]["replay_storage"], "cpu");
        for algorithm in ["ppo", "dqn"] {
            assert_eq!(workloads[algorithm]["observation_dtype"], "uint8");
        }
    }

    #[test]
    fn dqn_module_converts_byte_inputs_and_has_expected_parameter_count() {
        let device = Device::flex();
        let model = AtariQNetwork::new(&device).unwrap();
        assert_eq!(model.num_params(), 1_686_180);
        let observations = Tensor::<4, Int>::zeros([1, 4, 84, 84], (&device, DType::U8));
        let output = model.forward(observations.clone()).unwrap();
        assert_eq!(observations.dtype(), DType::U8);
        assert_eq!(output.dtype(), DType::F32);
        assert_eq!(output.dims(), [1, 4]);
    }
}
