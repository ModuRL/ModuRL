use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

use crate::{
    RESULT_PREFIX, Result,
    cache::{Cache, Status},
    cli::{Framework, Options, PhaseMode, Target},
    gpu_timeline::Nsys,
};

const BENCH_DIR: &str = env!("CARGO_MANIFEST_DIR");

#[derive(Clone, Copy, Debug)]
pub(crate) struct Workload {
    pub(crate) name: &'static str,
    pub(crate) algorithm: &'static str,
    pub(crate) atari: bool,
    description: &'static str,
    pub(crate) warmup_steps: usize,
    default_steps: usize,
    step_multiple: usize,
    num_envs: Option<usize>,
}

pub(crate) const WORKLOADS: &[Workload] = &[
    Workload {
        name: "ppo-breakout",
        algorithm: "ppo",
        atari: true,
        description: "Breakout: threaded environments, U8 frame stacks and a shared Nature CNN",
        warmup_steps: 40_960,
        default_steps: 40_960,
        step_multiple: 4_096,
        num_envs: None,
    },
    Workload {
        name: "dqn-breakout",
        algorithm: "dqn",
        atari: true,
        description: "Breakout: byte replay on CPU, Nature CNN and hard target updates",
        warmup_steps: 80_004,
        default_steps: 4_096,
        step_multiple: 1,
        num_envs: None,
    },
    Workload {
        name: "rnd-montezuma-128",
        algorithm: "rnd",
        atari: true,
        description: "Montezuma's Revenge: PPO with 128 environments and Random Network Distillation",
        warmup_steps: 16_384,
        default_steps: 16_384,
        step_multiple: 128 * 128,
        num_envs: None,
    },
    Workload {
        name: "ppo-cartpole",
        algorithm: "ppo",
        atari: false,
        description: "CartPole-v1: synchronous vector rollouts, GAE and separate actor/value MLPs",
        warmup_steps: 512,
        default_steps: 2_048,
        step_multiple: 512,
        num_envs: None,
    },
    Workload {
        name: "td3-pendulum",
        algorithm: "td3",
        atari: false,
        description: "Pendulum-v1: continuous actions, replay, twin critics and delayed target updates",
        warmup_steps: 544,
        default_steps: 128,
        step_multiple: 2,
        num_envs: None,
    },
];

impl Workload {
    pub(crate) fn sweepable(&self) -> bool {
        matches!(self.name, "ppo-breakout" | "rnd-montezuma-128")
    }

    pub(crate) fn env_counts<'a>(
        &self,
        options: &'a Options,
    ) -> impl Iterator<Item = Option<usize>> + 'a {
        let counts = if self.sweepable() {
            options.num_envs.as_slice()
        } else {
            &[]
        };
        counts
            .iter()
            .copied()
            .map(Some)
            .chain(counts.is_empty().then_some(None))
    }

    pub(crate) fn with_num_envs(mut self, count: Option<usize>) -> Result<Self> {
        if let Some(count) = count {
            if !self.sweepable() {
                return Err("--num-envs is only supported for Atari PPO and RND".into());
            }
            self.step_multiple = count.checked_mul(128).ok_or("--num-envs is too large")?;
            self.warmup_steps = self.step_multiple;
            self.default_steps = self.step_multiple;
            self.num_envs = Some(count);
        }
        if self.algorithm == "dqn" {
            let config = self.config()?;
            self.step_multiple = config["update_frequency"].as_u64().unwrap() as usize;
            self.warmup_steps = self.warmup_steps.div_ceil(self.step_multiple) * self.step_multiple;
        }
        Ok(self)
    }

    pub(crate) fn measured_steps(&self, steps: Option<usize>) -> Result<usize> {
        let steps = steps.unwrap_or(self.default_steps);
        let config = self.config()?;
        let multiple = self.step_multiple;
        if steps == 0 || !steps.is_multiple_of(multiple) {
            return Err(format!(
                "{}: --steps must be a positive multiple of {}",
                self.name, multiple
            )
            .into());
        }
        if steps.checked_add(self.warmup_steps).is_none()
            || self.expected_updates(&config, steps).is_none()
        {
            return Err(format!("{}: --steps is too large", self.name).into());
        }
        Ok(steps)
    }

    pub(crate) fn config(&self) -> Result<Value> {
        let specs: Value = serde_json::from_str(include_str!("../workloads.json"))?;
        let mut config = specs[if self.atari && self.algorithm != "rnd" {
            self.algorithm
        } else {
            self.name
        }]
        .clone();
        if let Some(count) = self.num_envs {
            config["environments"] = json!(count);
            config["rollout_size"] = json!(self.step_multiple);
            config["mini_batch_size"] = json!(self.step_multiple / 4);
            if self.algorithm == "rnd" {
                config["warmup_steps"] = json!(self.warmup_steps);
                config["default_steps"] = json!(self.default_steps);
            }
        }
        Ok(config)
    }

    pub(crate) fn expected_updates(&self, config: &Value, steps: usize) -> Option<usize> {
        match self.algorithm {
            "ppo" | "rnd" => (steps / config["mini_batch_size"].as_u64().unwrap() as usize)
                .checked_mul(config["ppo_epochs"].as_u64().unwrap() as usize),
            "dqn" => {
                let frequency = config["update_frequency"].as_u64().unwrap() as usize;
                let training_start = config["training_start"].as_u64().unwrap() as usize;
                let before = self.warmup_steps.max(training_start) / frequency;
                let after = self.warmup_steps.checked_add(steps)? / frequency;
                Some(after.saturating_sub(before))
            }
            _ => Some(steps),
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Capabilities {
    devices: Vec<String>,
    atari: bool,
    tracing: bool,
    #[serde(default)]
    classic: bool,
    #[serde(default)]
    atari_batch_sweep: bool,
    #[serde(default)]
    phases: bool,
    #[serde(default)]
    gpu_cache_identity: Option<Value>,
    #[serde(default)]
    cuda_matmul_tf32: Option<bool>,
}

impl Capabilities {
    pub(crate) fn local() -> Self {
        let mut devices = vec!["cpu".into()];
        if cfg!(feature = "cuda") {
            devices.push("cuda".into());
        }
        if cfg!(feature = "metal") {
            devices.push("metal".into());
        }
        Self {
            devices,
            atari: cfg!(feature = "atari"),
            tracing: cfg!(feature = "tracing"),
            classic: true,
            atari_batch_sweep: cfg!(feature = "atari"),
            phases: cfg!(feature = "tracing"),
            gpu_cache_identity: Some(
                serde_json::from_str(env!("MODURL_GPU_CACHE_IDENTITY"))
                    .expect("build cache identity"),
            ),
            cuda_matmul_tf32: cfg!(feature = "cuda").then(crate::optimization::cuda_matmul_tf32),
        }
    }

    fn skip_reason(
        &self,
        workload: &Workload,
        target: Target,
        options: &Options,
    ) -> Option<String> {
        if workload.atari && !self.atari {
            return Some("Atari requires a build with --features atari".into());
        }
        if (workload.num_envs.is_some() || workload.algorithm == "rnd") && !self.atari_batch_sweep {
            return Some("build does not support Atari batch sweeps or RND".into());
        }
        if !workload.atari && !self.classic {
            return Some("build does not support classic-control runs".into());
        }
        let device = target.device();
        if !self.devices.iter().any(|value| value == device) {
            return Some(format!(
                "{device} requires a build with --features {device}"
            ));
        }
        if options.trace_dir.is_some() && !self.tracing {
            return Some("tracing requires a build with --features tracing".into());
        }
        None
    }
}

pub(crate) fn list() {
    let width = WORKLOADS
        .iter()
        .map(|workload| workload.name.len())
        .max()
        .unwrap_or(0);
    println!("{:<width$}  Workload", "Run");
    for workload in WORKLOADS {
        println!(
            "{:<width$}  {}{}",
            workload.name,
            workload.description,
            match workload.algorithm {
                "rnd" => " (requires --montezuma-rom)",
                _ if workload.atari => " (requires --rom)",
                _ => "",
            }
        );
    }
    println!(
        "Compiled devices: {}",
        Capabilities::local().devices.join(", ")
    );
    if !cfg!(feature = "atari") {
        println!("ModuRL Atari runs require --features atari.");
    }
}

struct Build {
    label: String,
    path: PathBuf,
    capabilities: Capabilities,
}

impl Build {
    fn compare(label: String, path: &Path) -> Result<Self> {
        let path = path
            .canonicalize()
            .map_err(|error| format!("comparison binary {}: {error}", path.display()))?;
        let result = Command::new(&path).arg("__worker-capabilities").output()?;
        if !result.status.success() {
            return Err(format!(
                "comparison binary {} failed its capability probe: {}",
                path.display(),
                String::from_utf8_lossy(&result.stderr)
            )
            .into());
        }
        let capabilities = serde_json::from_slice(&result.stdout)
            .map_err(|error| format!("invalid capabilities from {}: {error}", path.display()))?;
        Ok(Self {
            label,
            path,
            capabilities,
        })
    }
}

enum Worker<'a> {
    Rust(&'a Build),
    Python(Framework),
}

impl Worker<'_> {
    fn name(&self) -> &str {
        match self {
            Self::Rust(build) => &build.label,
            Self::Python(framework) => framework.name(),
        }
    }

    fn skip_reason(&self, case: &Case<'_>, options: &Options, builds: &[Build]) -> Option<String> {
        if case.workload.algorithm == "rnd" {
            if matches!(self, Self::Python(Framework::Sb3)) {
                return Some("SB3 has no matched PPO + RND implementation".into());
            }
            if !case.rom(options).is_some_and(Path::is_file) {
                return Some("supply --montezuma-rom with a local Montezuma's Revenge ROM".into());
            }
        } else if case.workload.atari && options.rom.is_none() {
            return Some("supply --rom with a local Breakout ROM".into());
        }
        if let Self::Rust(build) = self {
            return build
                .capabilities
                .skip_reason(&case.workload, case.target, options);
        }
        if let Some(primary) = builds.first()
            && comparison_build(builds, &case.workload, case.target, options).is_none()
        {
            return primary
                .capabilities
                .skip_reason(&case.workload, case.target, options)
                .map(|reason| format!("ModuRL comparison unavailable: {reason}"));
        }
        None
    }

    fn command(&self, case: &Case<'_>, options: &Options, trace: Option<&Path>) -> Command {
        let mut command = match self {
            Self::Rust(build) if case.workload.atari => {
                let mut command = Command::new(&build.path);
                command.args(["__worker-atari", "--backend", "native"]);
                if let Some(trace) = trace {
                    command.arg("--trace").arg(trace);
                    command.args([
                        "--trace-sync",
                        if options.trace_sync { "true" } else { "false" },
                    ]);
                }
                command
            }
            Self::Rust(build) => {
                let mut command = Command::new(&build.path);
                command.args(["__worker-classic", "--run", case.workload.name]);
                command
            }
            Self::Python(framework) => {
                let mut command = Command::new(&options.python);
                command.arg(Path::new(BENCH_DIR).join("python/benchmark.py"));
                command.args(["--framework", framework.name()]);
                command.args([
                    "--python-compile",
                    if options.python_compile { "on" } else { "off" },
                ]);
                if case.target == Target::Cuda {
                    command.args([
                        "--cuda-matmul-tf32",
                        if case.cuda_matmul_tf32 { "on" } else { "off" },
                    ]);
                }
                if !case.workload.atari {
                    command.args(["--run", case.workload.name]);
                }
                command
            }
        };
        if case.workload.atari {
            command
                .args(["--algorithm", case.workload.algorithm])
                .arg("--rom")
                .arg(case.rom(options).expect("validated ROM path"));
            if let Some(count) = case.workload.num_envs {
                command.arg("--num-envs").arg(count.to_string());
            }
        }
        command
            .args(["--device", case.target.device()])
            .arg("--steps")
            .arg(case.steps.to_string())
            .arg("--threads")
            .arg(options.threads.to_string())
            .env("PYTHONHASHSEED", "42")
            .env("RAYON_NUM_THREADS", options.threads.to_string());
        command
    }
}

fn comparison_build<'a>(
    builds: &'a [Build],
    workload: &Workload,
    target: Target,
    options: &Options,
) -> Option<&'a Build> {
    builds.iter().find(|build| {
        build
            .capabilities
            .skip_reason(workload, target, options)
            .is_none()
    })
}

struct Case<'a> {
    workload: Workload,
    target: Target,
    worker: Worker<'a>,
    steps: usize,
    config: Value,
    samples: Vec<Value>,
    profile: Option<Value>,
    skip_reason: Option<String>,
    cache: Option<Status>,
    cuda_matmul_tf32: bool,
}

impl Case<'_> {
    fn rom<'a>(&self, options: &'a Options) -> Option<&'a Path> {
        if self.workload.algorithm == "rnd" {
            options.montezuma_rom.as_deref()
        } else {
            options.rom.as_deref()
        }
    }

    fn id(&self) -> String {
        format!(
            "{}-envs{}-{}-{}",
            self.workload.name,
            self.config["environments"],
            self.target.device(),
            self.worker.name()
        )
    }

    fn sample(
        &mut self,
        options: &Options,
        repeat: usize,
        total: usize,
        profile: bool,
        directory: &Path,
        batch: &str,
    ) -> Result<()> {
        let id = self.id();
        let label = if profile {
            eprintln!("[phases] {id}");
            "phases".to_string()
        } else {
            eprintln!("[{repeat}/{total}] {id}");
            repeat.to_string()
        };
        let log = directory.join(format!("{id}-{label}.log"));
        let trace = match (&self.worker, &options.trace_dir) {
            (Worker::Rust(_), Some(dir)) => {
                Some(dir.join(batch).join(format!("{id}-{repeat}.json")))
            }
            _ => None,
        };
        let file = fs::File::create(&log)?;
        let mut command = self.worker.command(self, options, trace.as_deref());
        if profile {
            command.arg("--phases");
        }
        if let Some(cache) = &self.cache {
            cache.configure(&mut command);
        }
        let timeline = if profile && options.phase_mode == PhaseMode::GpuTimeline {
            command.args(["--phase-mode", options.phase_mode.name()]);
            let nsys = Nsys::find()?;
            let prefix = directory.canonicalize()?.join(format!("{id}-{label}"));
            command = nsys.profile(&command, &prefix)?;
            Some((nsys, prefix))
        } else {
            None
        };
        let worker_start = Instant::now();
        let status = command
            .stdout(file.try_clone()?)
            .stderr(file)
            .status()
            .map_err(|error| format!("could not start {id}: {error}; log: {}", log.display()))?;
        let worker_wall_seconds = worker_start.elapsed().as_secs_f64();
        if !status.success() {
            return Err(format!("{id} failed ({status}); see {}", log.display()).into());
        }
        let output = fs::read_to_string(&log)?;
        let mut result = validate_sample(&output, self, options.threads)
            .map_err(|error| format!("{id}: {error}; see {}", log.display()))?;
        result["log"] = json!(log);
        result["worker_wall_seconds"] = json!(worker_wall_seconds);
        if result["compile_error"].is_string() {
            eprintln!(
                "{id} ({label}): eager (compile unavailable); see {}",
                log.display()
            );
        }
        if profile {
            let mut report = phase_report(&result)?;
            report["phase_mode"] = json!(options.phase_mode);
            if let Some((nsys, prefix)) = timeline {
                let wall_seconds = report["elapsed_seconds"].as_f64().unwrap();
                let timeline = nsys
                    .report(&prefix, wall_seconds)
                    .map_err(|error| format!("{id}: {error}; see {}", log.display()))?;
                if timeline.dropped_cupti_events > 0 {
                    eprintln!(
                        "warning: {id}: nsys dropped {} CUPTI events; GPU times are incomplete",
                        timeline.dropped_cupti_events
                    );
                }
                report["gpu_timeline"] = serde_json::to_value(timeline)?;
            }
            self.profile = Some(report);
        } else {
            result["repeat"] = json!(repeat);
            self.samples.push(result);
        }
        Ok(())
    }
}

fn phase_report(sample: &Value) -> Result<Value> {
    let total = sample["elapsed_seconds"]
        .as_f64()
        .ok_or("missing profiled elapsed time")?;
    let measured = sample["phase_seconds"]
        .as_object()
        .filter(|phases| !phases.is_empty())
        .ok_or("missing profiled phase times")?;
    let mut phases = serde_json::Map::new();
    let mut subtotal = 0.0;
    for (phase, seconds) in measured {
        let seconds = seconds
            .as_f64()
            .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
            .ok_or("invalid profiled phase time")?;
        subtotal += seconds;
        phases.insert(
            phase.clone(),
            json!({"seconds": seconds, "share": seconds / total}),
        );
    }
    if subtotal > total {
        return Err("phase time exceeded the profiled interval".into());
    }
    let other = total - subtotal;
    phases.insert(
        "other".into(),
        json!({"seconds": other, "share": other / total}),
    );
    Ok(json!({
        "elapsed_seconds": total, "phases": phases, "log": sample["log"],
        "worker_wall_seconds": sample["worker_wall_seconds"],
        "fusion": sample["fusion"], "autotuning": sample["autotuning"],
        "autotune_level": sample["autotune_level"], "tf32": sample["tf32"],
        "python_compile": sample["python_compile"], "compiled_graphs": sample["compiled_graphs"],
        "compile_error": sample["compile_error"],
    }))
}

fn validate_sample(stdout: &str, case: &Case<'_>, threads: usize) -> Result<Value> {
    let mut lines = stdout
        .lines()
        .filter_map(|line| line.strip_prefix(RESULT_PREFIX));
    let result: Value =
        serde_json::from_str(lines.next().ok_or("worker emitted no benchmark result")?)?;
    if lines.next().is_some() {
        return Err("worker emitted multiple benchmark results".into());
    }
    let framework = match case.worker {
        Worker::Rust(_) => Framework::Modurl,
        Worker::Python(framework) => framework,
    };
    for (key, expected) in [
        ("algorithm", json!(case.workload.algorithm)),
        ("device", json!(case.target)),
        ("framework", json!(framework.name())),
        ("threads", json!(threads)),
        ("measured_steps", json!(case.steps)),
        ("warmup_steps", json!(case.workload.warmup_steps)),
        (
            "optimizer_steps",
            json!(case.workload.expected_updates(&case.config, case.steps)),
        ),
    ] {
        if result[key] != expected {
            return Err(
                format!("expected {key}={expected}, worker reported {}", result[key]).into(),
            );
        }
    }
    if result["config"] != case.config {
        return Err("worker reported a different workload configuration".into());
    }
    if !case.workload.atari && result["run"] != case.workload.name {
        return Err("worker reported a different run name".into());
    }
    if case.workload.algorithm == "td3" && result["actor_updates"] != json!(case.steps / 2) {
        return Err("worker reported a different number of delayed actor updates".into());
    }
    let elapsed = result["elapsed_seconds"]
        .as_f64()
        .filter(|seconds| *seconds > 0.0)
        .ok_or("worker reported an invalid elapsed time")?;
    if !(case.steps as f64 / elapsed).is_finite() {
        return Err("worker reported an invalid throughput".into());
    }
    Ok(result)
}

#[derive(Serialize)]
struct Stats {
    mean: f64,
    stddev: Option<f64>,
    median: f64,
    min: f64,
    max: f64,
}

impl Stats {
    fn from_values(values: impl IntoIterator<Item = f64>) -> Self {
        let mut values: Vec<_> = values.into_iter().collect();
        values.sort_by(f64::total_cmp);
        let count = values.len();
        let mean = values.iter().sum::<f64>() / count as f64;
        let median = f64::midpoint(values[(count - 1) / 2], values[count / 2]);
        let stddev = (count > 1).then(|| {
            (values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f64>()
                / (count - 1) as f64)
                .sqrt()
        });
        Self {
            mean,
            stddev,
            median,
            min: values[0],
            max: values[count - 1],
        }
    }

    fn display(&self) -> String {
        match self.stddev {
            Some(stddev) => format!("{:.3} ± {:.3}", self.mean, stddev),
            None => format!("{:.3} (n/a)", self.mean),
        }
    }
}

fn repeat_order(count: usize, repeat: usize) -> impl Iterator<Item = usize> {
    (0..count).map(move |index| (index + repeat - 1) % count)
}

fn workspace() -> &'static Path {
    Path::new(BENCH_DIR)
        .ancestors()
        .nth(2)
        .expect("workspace directory")
}

fn git(arguments: &[&str]) -> Option<String> {
    let result = Command::new("git")
        .current_dir(workspace())
        .args(arguments)
        .output()
        .ok()?;
    result
        .status
        .success()
        .then(|| String::from_utf8_lossy(&result.stdout).trim().to_owned())
}

fn write_report(
    cases: &[Case<'_>],
    options: &Options,
    builds: &[Build],
    now: chrono::DateTime<Utc>,
    batch: &str,
) -> Result<()> {
    println!(
        "| Run | Envs | Backend / device | Runner | Samples | Time (s, mean ± SD) | Transitions/s (mean ± SD) | Median speedup vs ModuRL | Fusion |"
    );
    println!("| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |");
    let mut results = Vec::new();
    for case in cases {
        let backend = match case.worker {
            Worker::Rust(_) => case.target.backend(),
            Worker::Python(_) => "torch",
        };
        let mut result = json!({
            "run": case.workload.name, "backend": backend, "device": case.target,
            "runner": case.worker.name(), "warmup_steps": case.workload.warmup_steps,
            "measured_steps": case.steps, "config": case.config, "samples": case.samples,
        });
        if let Some(cache) = &case.cache {
            result["cubecl_cache"] = json!(cache);
        }
        let runner = case.worker.name();
        let device = case.target.device();
        let workload = case.workload.name;
        let environments = &case.config["environments"];
        result["environments"] = environments.clone();
        if let Some(reason) = &case.skip_reason {
            println!(
                "| {workload} | {environments} | {backend} / {device} | {runner} | 0 | skipped: {reason} | — | — | — |"
            );
            result["skip_reason"] = json!(reason);
        } else {
            let times = Stats::from_values(elapsed_times(case));
            let sps = Stats::from_values(elapsed_times(case).map(|time| case.steps as f64 / time));
            let reference = cases.iter().find(|other| {
                other.workload.name == workload
                    && other.target == case.target
                    && other.config["environments"] == *environments
                    && other.worker.name() == "modurl"
                    && !other.samples.is_empty()
            });
            let speedup = reference.map(|reference| {
                times.median / Stats::from_values(elapsed_times(reference)).median
            });
            let speedup_text = speedup.map_or_else(|| "—".into(), |value| format!("{value:.2}×"));
            let mut fusion: Vec<_> = case
                .samples
                .iter()
                .map(|sample| sample["fusion"].as_str().unwrap_or("not reported"))
                .collect();
            fusion.sort_unstable();
            fusion.dedup();
            let fusion = fusion.join(", ");
            println!(
                "| {workload} | {environments} | {backend} / {device} | {runner} | {} | {} | {} | {speedup_text} | {fusion} |",
                case.samples.len(),
                times.display(),
                sps.display()
            );
            result["summary"] = json!({
                "seconds": times, "transitions_per_second": sps, "modurl_speedup": speedup,
            });
        }
        if options.phases {
            result["profile"] = case.profile.clone().unwrap_or_else(|| json!({
                "skip_reason": if options.phase_mode == PhaseMode::GpuTimeline && case.target != Target::Cuda {
                    "gpu-timeline phase mode requires CUDA"
                } else {
                    case.skip_reason.as_deref().unwrap_or("build does not support phase profiling")
                }
            }));
        }
        results.push(result);
    }
    if options.phases && options.phase_mode == PhaseMode::GpuTimeline {
        println!("\nGPU timeline diagnostic pass (not included in headline timings)");
        println!(
            "| Run | Envs | Backend / device | Runner | Wall (s) | GPU busy (s) | GPU/wall | GPU overlap (s) | CPU/GPU overlap (s) | Dropped CUPTI events |"
        );
        println!("| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |");
        for result in &results {
            let profile = &result["profile"];
            let timeline = &profile["gpu_timeline"];
            let pct = timeline["gpu_busy_share"].as_f64().unwrap_or_default() * 100.0;
            let run = result["run"].as_str().unwrap();
            let envs = &result["environments"];
            let backend = result["backend"].as_str().unwrap();
            let device = result["device"].as_str().unwrap();
            let runner = result["runner"].as_str().unwrap();
            if let Some(reason) = profile["skip_reason"].as_str() {
                println!(
                    "| {run} | {envs} | {backend} / {device} | {runner} | skipped: {reason} | — | — | — | — | — |"
                );
            } else {
                let number = |key: &str| timeline[key].as_f64().unwrap();
                println!(
                    "| {run} | {envs} | {backend} / {device} | {runner} | {:.6} | {:.6} | {pct:.1}% | {:.6} | {:.6} | {} |",
                    number("wall_seconds"),
                    number("gpu_busy_seconds"),
                    number("gpu_overlap_seconds"),
                    number("cpu_gpu_overlap_seconds"),
                    timeline["dropped_cupti_events"],
                );
            }
        }
        println!(
            "\n| Run | Envs | Runner | Phase | GPU busy (s) | CPU span (s) | CPU/GPU overlap (s) |"
        );
        println!("| --- | ---: | --- | --- | ---: | ---: | ---: |");
        for (case, result) in cases.iter().zip(&results) {
            let Some(phases) = result["profile"]["gpu_timeline"]["phases"].as_object() else {
                continue;
            };
            let run = case.workload.name;
            let envs = &result["environments"];
            let runner = case.worker.name();
            for (phase, stats) in phases {
                let number = |key: &str| stats[key].as_f64().unwrap();
                println!(
                    "| {run} | {envs} | {runner} | {phase} | {:.6} | {:.6} | {:.6} |",
                    number("gpu_busy_seconds"),
                    number("cpu_span_seconds"),
                    number("overlap_seconds")
                );
            }
        }
    } else if options.phases {
        println!("\nSynchronized diagnostic pass (not included in headline timings)");
        println!("| Run | Envs | Backend / device | Runner | Phase | Seconds | Share |");
        println!("| --- | ---: | --- | --- | --- | ---: | ---: |");
        for (case, result) in cases.iter().zip(&results) {
            let run = case.workload.name;
            let envs = &result["environments"];
            let backend = result["backend"].as_str().unwrap();
            let device = case.target.device();
            let runner = case.worker.name();
            let profile = &result["profile"];
            if let Some(phases) = profile["phases"].as_object() {
                for (phase, stats) in phases {
                    let seconds = stats["seconds"].as_f64().unwrap();
                    let percent = stats["share"].as_f64().unwrap() * 100.0;
                    println!(
                        "| {run} | {envs} | {backend} / {device} | {runner} | {phase} | {seconds:.6} | {percent:.1}% |"
                    );
                }
            } else {
                let reason = profile["skip_reason"].as_str().unwrap();
                println!(
                    "| {run} | {envs} | {backend} / {device} | {runner} | skipped: {reason} | — | — |"
                );
            }
        }
    }
    let rom_sha256 = options
        .rom
        .as_ref()
        .map(|rom| fs::read(rom).map(|bytes| format!("{:x}", Sha256::digest(bytes))))
        .transpose()?;
    let montezuma_rom_sha256 = options
        .montezuma_rom
        .as_ref()
        .map(|rom| fs::read(rom).map(|bytes| format!("{:x}", Sha256::digest(bytes))))
        .transpose()?;
    let build_paths: Vec<_> = builds
        .iter()
        .map(|build| {
            json!({
                "label": build.label, "path": build.path, "capabilities": build.capabilities,
            })
        })
        .collect();
    let report = json!({
        "schema_version": 6,
        "generated_at": now.to_rfc3339(),
        "git_revision": git(&["rev-parse", "HEAD"]),
        "dirty_worktree": git(&["status", "--porcelain"]).map(|status| !status.is_empty()),
        "system": {
            "os": env::consts::OS, "arch": env::consts::ARCH,
            "logical_cpus": std::thread::available_parallelism().ok().map(usize::from),
            "cpu": cpu_name(),
        },
        "threads": options.threads, "repeats": options.repeats, "rom_sha256": rom_sha256,
        "serial_worker_seconds": cases.iter()
            .flat_map(|case| case.samples.iter().chain(case.profile.iter()))
            .filter_map(|sample| sample["worker_wall_seconds"].as_f64())
            .sum::<f64>(),
        "montezuma_rom_sha256": montezuma_rom_sha256,
        "builds": build_paths, "results": results,
    });
    let output = options
        .output
        .clone()
        .unwrap_or_else(|| Path::new("target/benchmark-results").join(format!("{batch}.json")));
    if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    fs::write(&output, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("\nRaw results: {}", output.display());
    Ok(())
}

fn elapsed_times<'a>(case: &'a Case<'_>) -> impl Iterator<Item = f64> + 'a {
    case.samples.iter().map(|sample| {
        sample["elapsed_seconds"]
            .as_f64()
            .expect("validated elapsed time")
    })
}

fn cpu_name() -> Option<String> {
    if cfg!(target_os = "linux") {
        let info = fs::read_to_string("/proc/cpuinfo").ok()?;
        return info
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(key, _)| key.trim() == "model name")
            .map(|(_, value)| value.trim().to_owned());
    }
    env::var("PROCESSOR_IDENTIFIER").ok()
}

pub(crate) fn run(options: Options) -> Result<()> {
    let mut builds = Vec::new();
    if options.frameworks.contains(&Framework::Modurl) {
        builds.push(Build {
            label: "modurl".into(),
            path: env::current_exe()?,
            capabilities: Capabilities::local(),
        });
        for (label, path) in &options.compare {
            builds.push(Build::compare(label.clone(), path)?);
        }
    }
    let mut groups = Vec::new();
    for &workload in &options.workloads {
        for count in workload.env_counts(&options) {
            let workload = workload.with_num_envs(count)?;
            let steps = workload.measured_steps(options.steps)?;
            let config = workload.config()?;
            for &target in &options.targets {
                let reference = comparison_build(&builds, &workload, target, &options);
                let cuda_matmul_tf32 = reference
                    .and_then(|build| build.capabilities.cuda_matmul_tf32)
                    .unwrap_or(true);
                if target == Target::Cuda
                    && let Some(reference) = reference
                {
                    for build in builds.iter().filter(|build| {
                        build
                            .capabilities
                            .skip_reason(&workload, target, &options)
                            .is_none()
                            && build
                                .capabilities
                                .cuda_matmul_tf32
                                .is_some_and(|tf32| tf32 != cuda_matmul_tf32)
                    }) {
                        eprintln!(
                            "CUDA matmul TF32 differs for {} ({}); Python matches {}",
                            build.label, workload.name, reference.label
                        );
                    }
                }
                let mut group = Vec::new();
                let workers = builds.iter().map(Worker::Rust).chain(
                    options
                        .frameworks
                        .iter()
                        .copied()
                        .filter(|&framework| framework != Framework::Modurl)
                        .map(Worker::Python),
                );
                for worker in workers {
                    let mut case = Case {
                        workload,
                        target,
                        worker,
                        steps,
                        config: config.clone(),
                        samples: Vec::new(),
                        profile: None,
                        skip_reason: None,
                        cache: None,
                        cuda_matmul_tf32,
                    };
                    case.skip_reason = case.worker.skip_reason(&case, &options, &builds);
                    group.push(case);
                }
                groups.push(group);
            }
        }
    }
    let mut caches = HashMap::new();
    for case in groups
        .iter_mut()
        .flatten()
        .filter(|case| case.skip_reason.is_none())
    {
        if let Worker::Rust(build) = &case.worker {
            let key = (build.label.as_str(), case.target.device());
            if let std::collections::hash_map::Entry::Vacant(entry) = caches.entry(key) {
                let cache = Cache::prepare(
                    options.cache_dir.as_deref(),
                    key.0,
                    case.target,
                    build.capabilities.gpu_cache_identity.as_ref(),
                )?;
                cache.report.announce(key.0, case.target);
                entry.insert(cache);
            }
            case.cache = Some(caches[&key].report.clone());
        }
    }
    let now = Utc::now();
    let batch = format!(
        "{}-{}",
        now.format("%Y%m%dT%H%M%S%.9fZ"),
        std::process::id()
    );
    let directory = Path::new("target/benchmark-logs").join(&batch);
    if groups
        .iter()
        .flatten()
        .any(|case| case.skip_reason.is_none())
    {
        fs::create_dir_all(&directory)?;
    }
    for repeat in 1..=options.repeats {
        for index in repeat_order(groups.len(), repeat) {
            let group = &mut groups[index];
            for index in repeat_order(group.len(), repeat) {
                let case = &mut group[index];
                if case.skip_reason.is_none() {
                    case.sample(&options, repeat, options.repeats, false, &directory, &batch)?;
                }
            }
        }
    }
    let mut cases: Vec<_> = groups.into_iter().flatten().collect();
    if options.phases {
        for case in &mut cases {
            if case.skip_reason.is_none()
                && (options.phase_mode != PhaseMode::GpuTimeline || case.target == Target::Cuda)
                && !matches!(case.worker, Worker::Rust(build) if !build.capabilities.phases)
            {
                case.sample(&options, 0, 0, true, &directory, &batch)?;
            }
        }
    }
    write_report(&cases, &options, &builds, now, &batch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_runs_when_only_the_alternate_build_supports_the_target() {
        let workload = WORKLOADS
            .iter()
            .find(|run| run.name == "ppo-cartpole")
            .unwrap();
        let options = Options {
            workloads: vec![workload],
            targets: vec![Target::Cuda],
            frameworks: vec![Framework::Modurl, Framework::Sb3, Framework::Cleanrl],
            rom: None,
            montezuma_rom: None,
            num_envs: vec![],
            repeats: 1,
            steps: None,
            threads: 1,
            python: "python".into(),
            python_compile: false,
            compare: vec![],
            cache_dir: None,
            trace_dir: None,
            trace_sync: false,
            phases: false,
            phase_mode: PhaseMode::default(),
            output: None,
        };
        let builds = [
            Build {
                label: "modurl".into(),
                path: "primary".into(),
                capabilities: Capabilities {
                    devices: vec!["cpu".into()],
                    ..Capabilities::local()
                },
            },
            Build {
                label: "alternate".into(),
                path: "alternate".into(),
                capabilities: Capabilities {
                    devices: vec!["cuda".into()],
                    cuda_matmul_tf32: Some(false),
                    ..Capabilities::local()
                },
            },
        ];
        for framework in [Framework::Sb3, Framework::Cleanrl] {
            let case = Case {
                workload: *workload,
                target: Target::Cuda,
                worker: Worker::Python(framework),
                steps: 512,
                config: workload.config().unwrap(),
                samples: vec![],
                profile: None,
                skip_reason: None,
                cache: None,
                cuda_matmul_tf32: false,
            };
            assert!(
                case.worker
                    .skip_reason(&case, &options, &builds[..1])
                    .is_some()
            );
            assert_eq!(case.worker.skip_reason(&case, &options, &builds), None);
        }
        let reference = comparison_build(&builds, workload, Target::Cuda, &options).unwrap();
        assert_eq!(reference.label, "alternate");
        assert_eq!(reference.capabilities.cuda_matmul_tf32, Some(false));
    }

    #[test]
    fn update_expectations_follow_the_workload_config() {
        let ppo = WORKLOADS
            .iter()
            .find(|workload| workload.algorithm == "ppo")
            .unwrap();
        let dqn = WORKLOADS
            .iter()
            .find(|workload| workload.algorithm == "dqn")
            .unwrap();
        assert_eq!(
            ppo.expected_updates(&json!({"mini_batch_size": 64, "ppo_epochs": 3}), 128),
            Some(6)
        );
        assert_eq!(
            dqn.expected_updates(
                &json!({"update_frequency": 8, "training_start": dqn.warmup_steps + 8}),
                24
            ),
            Some(2)
        );
    }

    #[test]
    fn phase_report_uses_profiled_wall_time_and_accounts_for_unclassified_work() {
        let report = phase_report(&json!({
            "elapsed_seconds": 4.0,
            "phase_seconds": {"env_step": 1.0, "learner": 2.0},
            "log": "profile.log",
        }))
        .unwrap();
        assert_eq!(report["phases"]["learner"]["share"], 0.5);
        assert_eq!(
            report["phases"]["other"],
            json!({"seconds": 1.0, "share": 0.25})
        );
        assert!(
            phase_report(&json!({"elapsed_seconds": 1, "phase_seconds": {"learner": 2}})).is_err()
        );
    }

    #[test]
    fn rotate_cases_across_repeats() {
        assert_eq!(repeat_order(3, 1).collect::<Vec<_>>(), [0, 1, 2]);
        assert_eq!(repeat_order(3, 2).collect::<Vec<_>>(), [1, 2, 0]);
        assert_eq!(repeat_order(3, 3).collect::<Vec<_>>(), [2, 0, 1]);
    }

    #[test]
    fn sample_standard_deviation_and_median() {
        let stats = Stats::from_values([5.0, 1.0, 3.0]);
        assert_eq!(stats.mean, 3.0);
        assert_eq!(stats.median, 3.0);
        assert_eq!(stats.stddev, Some(2.0));
        assert_eq!(Stats::from_values([2.0, 4.0]).median, 3.0);
        assert_eq!(Stats::from_values([1.0]).stddev, None);
    }
}
