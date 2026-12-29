use std::path::PathBuf;

use crate::{Result, runner};

const HELP: &str = "\
End-to-end ModuRL training throughput

Usage: modurl-benches [OPTIONS]

  --list                       List workloads and compiled backends
  --run NAME                   Select a workload; repeat to select several
  --algorithm ppo|dqn|all      Legacy matched Breakout selection (requires --rom)
  --device cpu|cuda|metal      Repeat to compare [default: cpu; cuda with --algorithm]
  --backend native|flex|cuda|metal
                               Select a Burn backend (native leaves --device unchanged)
  --framework modurl|sb3|cleanrl
                               Repeat to select frameworks [default: all three]
  --rom PATH                   Local Breakout ROM
  --montezuma-rom PATH          Local Montezuma's Revenge ROM
  --num-envs N[,N...]           Atari PPO/RND batch sweep (one rollout per window by default)
  --repeats N                  Fresh process samples per case [default: 5]
  --steps N                    Override measured transitions, not warmup
  --threads N                  Tensor compute threads [default: 1]
  --python PATH                Python executable for SB3 and CleanRL [default: python]
  --python-compile on|off      Use PyTorch Inductor for SB3 and CleanRL [default: on]
  --compare LABEL=PATH         Compare with a prebuilt ModuRL benchmark binary; repeatable
  --cache-dir PATH|off         Persistent ModuRL GPU cache parent [default: target/benchmark-cache]
  --trace-dir PATH             Capture a separate ModuRL PPO Atari trace per sample
  --trace-sync                 Synchronize traced spans (diagnostic, changes timing)
  --phases                     Run a separate synchronized phase profile per case
  --phase-mode synchronized|gpu-timeline
                               Run a separate phase profile (gpu-timeline requires CUDA and nsys)
  --output PATH                Write the JSON report here
  -h, --help                   Show this help
";

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Target {
    Cpu,
    Cuda,
    Metal,
}

impl Target {
    pub(crate) fn parse(value: &str) -> Result<Self> {
        match value {
            "cpu" | "flex" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "metal" => Ok(Self::Metal),
            _ => Err(format!("unknown device/backend: {value}").into()),
        }
    }

    pub(crate) fn device(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
        }
    }

    pub(crate) fn backend(self) -> &'static str {
        match self {
            Self::Cpu => "flex",
            Self::Cuda => "cuda",
            Self::Metal => "wgpu-msl",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Framework {
    Modurl,
    Sb3,
    Cleanrl,
}

impl Framework {
    const ALL: [Self; 3] = [Self::Modurl, Self::Sb3, Self::Cleanrl];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Modurl => "modurl",
            Self::Sb3 => "sb3",
            Self::Cleanrl => "cleanrl",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum PhaseMode {
    #[default]
    Synchronized,
    GpuTimeline,
}

impl PhaseMode {
    pub(crate) fn parse(value: &str) -> std::result::Result<Self, String> {
        match value {
            "synchronized" => Ok(Self::Synchronized),
            "gpu-timeline" => Ok(Self::GpuTimeline),
            _ => Err(format!("unknown phase mode: {value}")),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Synchronized => "synchronized",
            Self::GpuTimeline => "gpu-timeline",
        }
    }
}

pub(crate) struct Options {
    pub(crate) workloads: Vec<&'static runner::Workload>,
    pub(crate) targets: Vec<Target>,
    pub(crate) frameworks: Vec<Framework>,
    pub(crate) rom: Option<PathBuf>,
    pub(crate) montezuma_rom: Option<PathBuf>,
    pub(crate) num_envs: Vec<usize>,
    pub(crate) repeats: usize,
    pub(crate) steps: Option<usize>,
    pub(crate) threads: usize,
    pub(crate) python: PathBuf,
    pub(crate) python_compile: bool,
    pub(crate) compare: Vec<(String, PathBuf)>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) trace_dir: Option<PathBuf>,
    pub(crate) trace_sync: bool,
    pub(crate) phases: bool,
    pub(crate) phase_mode: PhaseMode,
    pub(crate) output: Option<PathBuf>,
}

enum Invocation {
    Help,
    List,
    Run(Box<Options>),
}

impl Options {
    fn parse(arguments: impl IntoIterator<Item = String>) -> Result<Invocation> {
        let mut options = Self {
            workloads: Vec::new(),
            targets: Vec::new(),
            frameworks: Vec::new(),
            rom: None,
            montezuma_rom: None,
            num_envs: Vec::new(),
            repeats: 5,
            steps: None,
            threads: 1,
            python: "python".into(),
            python_compile: true,
            compare: Vec::new(),
            cache_dir: Some("target/benchmark-cache".into()),
            trace_dir: None,
            trace_sync: false,
            phases: false,
            phase_mode: PhaseMode::default(),
            output: None,
        };
        let mut arguments = arguments.into_iter();
        let mut algorithm = None;
        let mut runs = Vec::new();
        while let Some(flag) = arguments.next() {
            match flag.as_str() {
                "--help" | "-h" => return Ok(Invocation::Help),
                "--list" => return Ok(Invocation::List),
                _ => {}
            }
            if flag == "--phases" {
                options.phases = true;
                continue;
            }
            if flag == "--trace-sync" {
                options.trace_sync = true;
                continue;
            }
            let mut value = || {
                arguments
                    .next()
                    .ok_or_else(|| format!("missing value after {flag}"))
            };
            match flag.as_str() {
                "--algorithm" if algorithm.is_none() => algorithm = Some(value()?),
                "--phase-mode" => {
                    options.phase_mode = PhaseMode::parse(&value()?)?;
                    options.phases = true;
                }
                "--algorithm" => return Err("--algorithm may only be specified once".into()),
                "--run" => push_unique(&mut runs, value()?),
                "--device" => push_unique(&mut options.targets, Target::parse(&value()?)?),
                "--backend" => match value()?.as_str() {
                    "native" => {}
                    "libtorch" => {
                        return Err(
                            "Burn 0.23 removed the LibTorch backend; use --backend native".into(),
                        );
                    }
                    backend => push_unique(&mut options.targets, Target::parse(backend)?),
                },
                "--framework" => {
                    let value = value()?;
                    let framework = Framework::ALL
                        .into_iter()
                        .find(|framework| framework.name() == value)
                        .ok_or_else(|| format!("unknown framework: {value}"))?;
                    push_unique(&mut options.frameworks, framework);
                }
                "--rom" => options.rom = Some(value()?.into()),
                "--montezuma-rom" => options.montezuma_rom = Some(value()?.into()),
                "--num-envs" => {
                    for count in value()?.split(',') {
                        push_unique(&mut options.num_envs, positive(&flag, count)?);
                    }
                }
                "--repeats" => options.repeats = positive(&flag, &value()?)?,
                "--steps" => options.steps = Some(positive(&flag, &value()?)?),
                "--threads" => options.threads = positive(&flag, &value()?)?,
                "--python" => options.python = value()?.into(),
                "--python-compile" => {
                    options.python_compile = match value()?.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => return Err("--python-compile expects on or off".into()),
                    };
                }
                "--trace-dir" => options.trace_dir = Some(value()?.into()),
                "--cache-dir" => {
                    let value = value()?;
                    options.cache_dir = (value != "off").then(|| value.into());
                }
                "--output" => options.output = Some(value()?.into()),
                "--compare" => {
                    let value = value()?;
                    let (label, path) = value
                        .split_once('=')
                        .ok_or("--compare requires LABEL=PATH")?;
                    if label.is_empty()
                        || !label
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_')
                        || Framework::ALL
                            .iter()
                            .any(|framework| framework.name() == label)
                        || options.compare.iter().any(|(name, _)| name == label)
                        || path.is_empty()
                    {
                        return Err(
                            format!("invalid or duplicate comparison label/path: {value}").into(),
                        );
                    }
                    options.compare.push((label.to_owned(), path.into()));
                }
                _ => return Err(format!("unknown argument: {flag} (see --help)").into()),
            }
        }
        let legacy = algorithm.is_some();
        if legacy {
            if !runs.is_empty() {
                return Err("--algorithm cannot be combined with --run".into());
            }
            if options.rom.is_none() {
                return Err("--algorithm requires --rom with a local Breakout ROM".into());
            }
            match algorithm.as_deref().expect("legacy algorithm") {
                "ppo" => runs.push("ppo-breakout".into()),
                "dqn" => runs.push("dqn-breakout".into()),
                "all" => runs.extend(["ppo-breakout".into(), "dqn-breakout".into()]),
                other => return Err(format!("unknown Atari algorithm: {other}").into()),
            }
        } else if runs.is_empty() {
            runs.extend([
                "ppo-cartpole".into(),
                "td3-pendulum".into(),
                "ppo-breakout".into(),
            ]);
        }
        options.workloads = runs
            .iter()
            .map(|name| {
                runner::WORKLOADS
                    .iter()
                    .find(|workload| workload.name == name)
                    .ok_or_else(|| format!("unknown run: {name} (see --list)").into())
            })
            .collect::<Result<_>>()?;
        if let Some(path) = &options.rom
            && !path.is_file()
        {
            return Err(format!("ROM file does not exist: {}", path.display()).into());
        }
        if let Some(path) = &options.montezuma_rom
            && !path.is_file()
        {
            return Err(format!("Montezuma ROM file does not exist: {}", path.display()).into());
        }
        if options.targets.is_empty() {
            options
                .targets
                .push(if legacy { Target::Cuda } else { Target::Cpu });
        }
        if options.frameworks.is_empty() {
            options.frameworks = Framework::ALL.to_vec();
        }
        if !options.compare.is_empty() && !options.frameworks.contains(&Framework::Modurl) {
            return Err("--compare requires the ModuRL framework".into());
        }
        if options.trace_dir.is_some()
            && !matches!(options.workloads.as_slice(), [run] if run.name == "ppo-breakout")
        {
            return Err("--trace-dir requires selecting only ppo-breakout".into());
        }
        if options.trace_dir.is_some() && !options.frameworks.contains(&Framework::Modurl) {
            return Err("--trace-dir requires the ModuRL framework".into());
        }
        if options.trace_sync && options.trace_dir.is_none() {
            return Err("--trace-sync requires --trace-dir".into());
        }
        if options.phases && options.trace_dir.is_some() {
            return Err("--phases cannot be combined with --trace-dir".into());
        }
        if options.phases
            && options.frameworks.contains(&Framework::Modurl)
            && !cfg!(feature = "tracing")
        {
            return Err("--phases with ModuRL requires --features tracing".into());
        }
        if !options.num_envs.is_empty() && !options.workloads.iter().any(|run| run.sweepable()) {
            return Err("--num-envs requires ppo-breakout or rnd-montezuma-128".into());
        }
        for workload in &options.workloads {
            for count in workload.env_counts(&options) {
                workload
                    .with_num_envs(count)?
                    .measured_steps(options.steps)?;
            }
        }
        Ok(Invocation::Run(Box::new(options)))
    }
}

pub(crate) fn positive(flag: &str, value: &str) -> Result<usize> {
    match value.parse() {
        Ok(value) if value > 0 => Ok(value),
        _ => Err(format!("{flag} must be at least 1").into()),
    }
}

fn push_unique<T: Eq>(values: &mut Vec<T>, value: T) {
    if !values.contains(&value) {
        values.push(value);
    }
}

pub(crate) fn run(arguments: impl IntoIterator<Item = String>) -> Result<()> {
    match Options::parse(arguments)? {
        Invocation::Help => print!("{HELP}"),
        Invocation::List => runner::list(),
        Invocation::Run(options) => return runner::run(*options),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse<const N: usize>(arguments: [&str; N]) -> Result<Options> {
        let Invocation::Run(options) = Options::parse(arguments.into_iter().map(str::to_owned))?
        else {
            panic!("expected benchmark options");
        };
        Ok(*options)
    }

    const ROM: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");

    #[test]
    fn phase_mode_enables_the_profile_and_defaults_to_synchronized() {
        let default = parse(["--framework", "cleanrl"]).unwrap();
        assert!(!default.phases);
        assert_eq!(default.phase_mode, PhaseMode::Synchronized);
        for mode in [PhaseMode::Synchronized, PhaseMode::GpuTimeline] {
            let options = parse(["--framework", "cleanrl", "--phase-mode", mode.name()]).unwrap();
            assert!(options.phases);
            assert_eq!(options.phase_mode, mode);
        }
        let legacy = parse(["--framework", "cleanrl", "--phases"]).unwrap();
        assert!(legacy.phases);
        assert_eq!(legacy.phase_mode, PhaseMode::Synchronized);
        assert!(parse(["--phase-mode"]).is_err());
        assert!(parse(["--phase-mode", "unsupported"]).is_err());
    }

    #[test]
    fn rejects_invalid_montezuma_rom_and_distinguishes_unknown_flags() {
        assert!(
            parse([
                "--montezuma-rom",
                concat!(env!("CARGO_MANIFEST_DIR"), "/missing.bin")
            ])
            .err()
            .unwrap()
            .to_string()
            .contains("Montezuma ROM file does not exist")
        );
        assert!(parse(["--montezuma-rom", ROM]).is_ok());
        assert!(
            parse(["--unknown"])
                .err()
                .unwrap()
                .to_string()
                .contains("unknown argument")
        );
        assert!(
            parse(["--steps"])
                .err()
                .unwrap()
                .to_string()
                .contains("missing value")
        );
    }

    #[test]
    fn legacy_all_uses_each_algorithms_fixed_steps_and_warmup() {
        let options = parse(["--algorithm", "all", "--rom", ROM]).unwrap();
        let workloads: Vec<_> = options
            .workloads
            .iter()
            .map(|run| {
                (
                    run.algorithm,
                    run.measured_steps(options.steps).unwrap(),
                    run.warmup_steps,
                )
            })
            .collect();
        assert_eq!(workloads, [("ppo", 40_960, 40_960), ("dqn", 4_096, 80_004)]);
        assert!(parse(["--rom", ROM, "--warmup-steps", "16384"]).is_err());
    }

    #[test]
    fn validates_selected_steps_and_removed_backend() {
        for steps in ["0", "-1", "4097"] {
            assert!(parse(["--rom", ROM, "--steps", steps]).is_err());
        }
        assert!(parse(["--rom", ROM, "--backend", "libtorch"]).is_err());
    }

    #[test]
    fn suite_defaults_to_all_frameworks_and_cpu_with_optional_atari() {
        let options = parse([]).unwrap();
        let names: Vec<_> = options.workloads.iter().map(|run| run.name).collect();
        assert_eq!(names, ["ppo-cartpole", "td3-pendulum", "ppo-breakout"]);
        assert_eq!(options.targets, [Target::Cpu]);
        assert_eq!(options.frameworks, Framework::ALL);
        assert!(options.rom.is_none());
        assert!(parse(["--run", "td3-pendulum", "--steps", "3"]).is_err());
    }

    #[test]
    fn cache_parent_is_configurable_and_can_be_disabled() {
        assert_eq!(
            parse([]).unwrap().cache_dir,
            Some("target/benchmark-cache".into())
        );
        assert_eq!(
            parse(["--cache-dir", "custom"]).unwrap().cache_dir,
            Some("custom".into())
        );
        assert_eq!(parse(["--cache-dir", "off"]).unwrap().cache_dir, None);
    }

    #[test]
    fn python_compilation_defaults_on_and_can_be_disabled() {
        assert!(parse([]).unwrap().python_compile);
        assert!(!parse(["--python-compile", "off"]).unwrap().python_compile);
        assert!(parse(["--python-compile", "invalid"]).is_err());
    }

    #[test]
    fn atari_sweep_scales_rollouts_and_preserves_fixed_runs() {
        let options = parse([
            "--algorithm",
            "all",
            "--rom",
            ROM,
            "--num-envs",
            "8,32,128,32",
        ])
        .unwrap();
        let ppo = options.workloads[0];
        let dqn = options.workloads[1];
        for (count, expected) in ppo.env_counts(&options).zip([8, 32, 128]) {
            let run = ppo.with_num_envs(count).unwrap();
            assert_eq!(run.warmup_steps, expected * 128);
            assert_eq!(run.measured_steps(None).unwrap(), expected * 128);
            assert_eq!(
                run.expected_updates(&run.config().unwrap(), expected * 128),
                Some(16)
            );
            assert_eq!(run.config().unwrap()["environments"], expected);
        }
        assert_eq!(dqn.env_counts(&options).collect::<Vec<_>>(), [None]);
        assert!(
            parse([
                "--run",
                "ppo-breakout",
                "--num-envs",
                "8,128",
                "--steps",
                "1024"
            ])
            .is_err()
        );
        assert!(parse(["--run", "dqn-breakout", "--num-envs", "8"]).is_err());
    }
}
