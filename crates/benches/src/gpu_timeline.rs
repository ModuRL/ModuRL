use crate::Result;
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, HashMap},
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const PREFIX: &str = "modurl.phase.";
const MEASURED: &str = "modurl.phase.measured";
const SPARK_NSYS: &str = "/workspace/tools/sysroot/opt/nvidia/nsight-systems";

pub(crate) struct Nsys {
    bin: PathBuf,
    libraries: Option<PathBuf>,
}

impl Nsys {
    pub(crate) fn find() -> Result<Self> {
        let bin = if let Some(bin) = env::var_os("NSYS_BIN") {
            let bin = PathBuf::from(bin);
            if !bin.is_file() {
                return Err(format!("NSYS_BIN does not point to a file: {}", bin.display()).into());
            }
            bin
        } else {
            env::var_os("PATH")
                .and_then(|paths| {
                    env::split_paths(&paths)
                        .map(|path| path.join("nsys"))
                        .find(|path| path.is_file())
                })
                .or_else(|| {
                    fs::read_dir(SPARK_NSYS)
                        .ok()?
                        .filter_map(|entry| {
                            let entry = entry.ok()?;
                            let version = entry
                                .file_name()
                                .to_str()?
                                .split('.')
                                .map(str::parse::<u32>)
                                .collect::<std::result::Result<Vec<_>, _>>()
                                .ok()?;
                            let path = entry.path().join("bin/nsys");
                            path.is_file().then_some((version, path))
                        })
                        .max()
                        .map(|(_, path)| path)
                })
                .ok_or("nsys not found; install Nsight Systems or set NSYS_BIN")?
        };
        let bin = bin.canonicalize()?;
        let libraries = bin
            .ancestors()
            .map(|path| path.join("target-linux-sbsa-armv8"))
            .find(|path| path.is_dir());
        Ok(Self { bin, libraries })
    }

    fn command(&self) -> Result<Command> {
        let mut command = Command::new(&self.bin);
        if let Some(libraries) = &self.libraries {
            let old = env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
            let paths = std::iter::once(libraries.clone())
                .chain(env::split_paths(&old).filter(|path| !path.as_os_str().is_empty()));
            command.env("LD_LIBRARY_PATH", env::join_paths(paths)?);
        }
        Ok(command)
    }

    pub(crate) fn profile(&self, worker: &Command, prefix: &Path) -> Result<Command> {
        let mut command = self.command()?;
        command
            .args([
                "profile",
                "--trace=cuda,nvtx",
                "--sample=none",
                "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                "--stats=false",
                "--force-overwrite=true",
                "-o",
            ])
            .arg(prefix)
            .arg(worker.get_program())
            .args(worker.get_args())
            .envs(
                worker
                    .get_envs()
                    .filter_map(|(key, value)| Some((key, value?))),
            );
        for (key, _) in worker.get_envs().filter(|(_, value)| value.is_none()) {
            command.env_remove(key);
        }
        if let Some(dir) = worker.get_current_dir() {
            command.current_dir(dir);
        }
        Ok(command)
    }

    pub(crate) fn report(&self, prefix: &Path, wall_seconds: f64) -> Result<GpuTimelineReport> {
        let sqlite = prefix.with_extension("sqlite");
        let result = self
            .command()?
            .args(["export", "--type=sqlite", "--force-overwrite=true", "-o"])
            .arg(&sqlite)
            .arg(prefix.with_extension("nsys-rep"))
            .output()?;
        if !result.status.success() {
            return Err(format!(
                "nsys export failed ({}): {}{}",
                result.status,
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr)
            )
            .into());
        }
        let result = Command::new("python3")
            .arg("-c")
            .arg(include_str!("../python/nsys_sqlite.py"))
            .arg(sqlite)
            .output()
            .map_err(|error| {
                format!("could not start python3 for the Nsight SQLite export: {error}")
            })?;
        if !result.status.success() {
            return Err(format!(
                "could not read Nsight SQLite export: {}",
                String::from_utf8_lossy(&result.stderr)
            )
            .into());
        }
        let data: TimelineData = serde_json::from_slice(&result.stdout)?;
        let report = analyze_timeline(&data, wall_seconds);
        if !data
            .nvtx
            .iter()
            .any(|event| event.3 == MEASURED && event.1 > event.0)
        {
            return Err("nsys did not capture the measured NVTX range".into());
        }
        if report.gpu_busy_seconds == 0.0 {
            return Err(format!("nsys did not capture GPU activity in the measured window ({} dropped CUPTI events)", report.dropped_cupti_events).into());
        }
        Ok(report)
    }
}

type Interval = (u64, u64);
type PhaseSpans<'a> = Vec<(Interval, &'a str)>;

#[derive(Deserialize)]
struct Nvtx(u64, u64, u64, String);

#[derive(Deserialize)]
struct ApiCall(u64, u64, u64, u64);

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum GpuKind {
    Kernel,
    Memcpy,
    Memset,
}

#[derive(Deserialize)]
struct GpuOp(u64, u64, Option<u64>, Option<u64>, GpuKind);

#[derive(Default, Deserialize)]
struct TimelineData {
    nvtx: Vec<Nvtx>,
    calls: Vec<ApiCall>,
    gpu: Vec<GpuOp>,
    diagnostics: Vec<String>,
}

#[derive(Default, Serialize)]
struct PhaseStats {
    cpu_span_seconds: f64,
    cpu_wall_share: f64,
    gpu_busy_seconds: f64,
    gpu_busy_share: f64,
    gpu_wall_share: f64,
    overlap_seconds: f64,
    kernel_count: u64,
    memcpy_count: u64,
    memset_count: u64,
}

#[derive(Serialize)]
pub(crate) struct GpuTimelineReport {
    attribution: &'static str,
    wall_seconds: f64,
    gpu_busy_seconds: f64,
    gpu_busy_share: f64,
    gpu_sum_seconds: f64,
    gpu_overlap_seconds: f64,
    cpu_gpu_overlap_seconds: f64,
    pub(crate) dropped_cupti_events: u64,
    phases: BTreeMap<String, PhaseStats>,
}

fn seconds(ns: u64) -> f64 {
    ns as f64 * 1e-9
}

fn share(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

fn clip((start, end): Interval, (left, right): Interval) -> Option<Interval> {
    let (start, end) = (start.max(left), end.min(right));
    (start < end).then_some((start, end))
}

fn union(mut ranges: Vec<Interval>) -> Vec<Interval> {
    ranges.sort_unstable();
    let mut merged: Vec<Interval> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

fn duration(ranges: &[Interval]) -> u64 {
    ranges.iter().map(|&(start, end)| end - start).sum()
}

fn concurrent_duration(ranges: &[Interval]) -> u64 {
    let mut edges: Vec<_> = ranges
        .iter()
        .flat_map(|&(start, end)| [(start, true), (end, false)])
        .collect();
    edges.sort_unstable();
    let (mut active, mut previous, mut overlap) = (0, 0, 0);
    for (time, enter) in edges {
        if active >= 2 {
            overlap += time - previous;
        }
        previous = time;
        if enter {
            active += 1;
        } else {
            active -= 1;
        }
    }
    overlap
}

fn intersection(a: &[Interval], b: &[Interval]) -> u64 {
    let (mut first, mut second, mut total) = (0, 0, 0);
    while first < a.len() && second < b.len() {
        if let Some((start, end)) = clip(a[first], b[second]) {
            total += end - start;
        }
        if a[first].1 < b[second].1 {
            first += 1;
        } else {
            second += 1;
        }
    }
    total
}

fn exclusive<'a>(ranges: PhaseSpans<'a>) -> PhaseSpans<'a> {
    let mut events = Vec::with_capacity(2 * ranges.len());
    for (index, &((start, end), _)) in ranges.iter().enumerate() {
        events.extend([(start, true, index), (end, false, index)]);
    }
    events.sort_unstable();
    let mut active: BTreeSet<(u64, Reverse<u64>, usize)> = BTreeSet::new();
    let mut result = Vec::new();
    let mut previous = 0;
    for (time, enter, index) in events {
        if time > previous
            && let Some(&(_, _, top)) = active.last()
        {
            result.push(((previous, time), ranges[top].1));
        }
        let ((start, end), _) = ranges[index];
        let key = (start, Reverse(end), index);
        if enter {
            active.insert(key);
        } else {
            active.remove(&key);
        }
        previous = time;
    }
    result
}

// Nsight encodes the OS thread ID in the low 24 bits of globalTid.
fn pid(tid: u64) -> u64 {
    tid & !0xff_ffff
}

fn launch_phase<'a>(call: &ApiCall, spans: &BTreeMap<u64, PhaseSpans<'a>>) -> &'a str {
    let &ApiCall(start, end, tid, _) = call;
    let end = end.max(start.saturating_add(1));
    let mut label = None;
    let range = if spans.contains_key(&tid) {
        tid..=tid
    } else {
        pid(tid)..=pid(tid) + 0xff_ffff
    };
    for (_, thread) in spans.range(range) {
        let first = thread.partition_point(|&((_, stop), _)| stop <= start);
        for &(_, phase) in thread[first..]
            .iter()
            .take_while(|&&((begin, _), _)| begin < end)
        {
            if label.is_some_and(|existing| phase != existing) {
                return "mixed";
            }
            label = Some(phase);
        }
    }
    label.unwrap_or("other")
}

fn analyze_timeline(data: &TimelineData, wall_seconds: f64) -> GpuTimelineReport {
    let measured = data
        .nvtx
        .iter()
        .find(|event| event.3 == MEASURED && event.1 > event.0);
    let window = measured.map_or((0, u64::MAX), |event| (event.0, event.1));
    let process = measured.map(|event| pid(event.2));
    let mut spans = BTreeMap::<u64, PhaseSpans<'_>>::new();
    for Nvtx(start, end, tid, label) in &data.nvtx {
        if label != MEASURED
            && process.is_none_or(|process| process == pid(*tid))
            && let Some(label) = label.strip_prefix(PREFIX).filter(|label| !label.is_empty())
            && let Some(range) = clip((*start, *end), window)
        {
            spans.entry(*tid).or_default().push((range, label));
        }
    }
    let spans: BTreeMap<_, _> = spans
        .into_iter()
        .map(|(tid, spans)| (tid, exclusive(spans)))
        .collect();
    let mut calls = HashMap::new();
    for call @ ApiCall(_, _, tid, correlation) in &data.calls {
        calls.entry((pid(*tid), *correlation)).or_insert(call);
    }

    let mut phase_data = BTreeMap::<_, (PhaseStats, Vec<Interval>, Vec<Interval>)>::new();
    let mut cpu = Vec::new();
    for &(interval, phase) in spans.values().flatten() {
        cpu.push(interval);
        phase_data.entry(phase).or_default().1.push(interval);
    }
    let mut gpu = Vec::new();
    for &GpuOp(start, end, gpu_process, correlation, kind) in &data.gpu {
        if let Some(process) = process
            && gpu_process.is_some_and(|p| p != process)
        {
            continue;
        }
        let Some(interval) = clip((start, end), window) else {
            continue;
        };
        let phase = gpu_process
            .or(process)
            .zip(correlation)
            .and_then(|key| calls.get(&key))
            .map_or("other", |call| launch_phase(call, &spans));
        gpu.push(interval);
        let (stats, _, intervals) = phase_data.entry(phase).or_default();
        intervals.push(interval);
        match kind {
            GpuKind::Kernel => stats.kernel_count += 1,
            GpuKind::Memcpy => stats.memcpy_count += 1,
            GpuKind::Memset => stats.memset_count += 1,
        }
    }
    let gpu_sum = duration(&gpu);
    let gpu_overlap = concurrent_duration(&gpu);
    let gpu = union(gpu);
    let gpu_busy = duration(&gpu);
    let gpu_busy_seconds = seconds(gpu_busy);
    let phases = phase_data
        .into_iter()
        .map(|(phase, (mut stats, cpu, gpu))| {
            let cpu = union(cpu);
            let gpu = union(gpu);
            stats.cpu_span_seconds = seconds(duration(&cpu));
            stats.cpu_wall_share = share(stats.cpu_span_seconds, wall_seconds);
            stats.gpu_busy_seconds = seconds(duration(&gpu));
            stats.gpu_busy_share = share(stats.gpu_busy_seconds, gpu_busy_seconds);
            stats.gpu_wall_share = share(stats.gpu_busy_seconds, wall_seconds);
            stats.overlap_seconds = seconds(intersection(&cpu, &gpu));
            (phase.into(), stats)
        })
        .collect();
    let dropped_cupti_events = data
        .diagnostics
        .iter()
        .filter_map(|message| {
            let (label, count) = message.split_once(':')?;
            let label = label.to_ascii_lowercase();
            if label.contains("cupti") && label.contains("dropped") {
                count
                    .trim()
                    .split(|character: char| !character.is_ascii_digit())
                    .next()?
                    .parse::<u64>()
                    .ok()
            } else {
                None
            }
        })
        .sum();
    GpuTimelineReport {
        attribution: "CUDA launch/NVTX overlap; deferred fusion can obscure original op phases. Mixed means the launch overlaps multiple active phases, not that fused op provenance was observed.",
        wall_seconds,
        gpu_busy_seconds,
        gpu_busy_share: share(gpu_busy_seconds, wall_seconds),
        gpu_sum_seconds: seconds(gpu_sum),
        gpu_overlap_seconds: seconds(gpu_overlap),
        cpu_gpu_overlap_seconds: seconds(intersection(&union(cpu), &gpu)),
        dropped_cupti_events,
        phases,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PID: u64 = 12 << 24;
    const MAIN: u64 = PID + 1;
    const SERVER: u64 = PID + 2;
    const OTHER_PROCESS: u64 = PID + (1 << 24) + 1;

    fn span(start: u64, end: u64, tid: u64, phase: &str) -> Nvtx {
        Nvtx(start, end, tid, format!("{PREFIX}{phase}"))
    }

    fn ns(actual: f64, expected: u64) {
        assert!(
            (actual - seconds(expected)).abs() < 1e-17,
            "{actual} != {expected} ns"
        );
    }

    #[test]
    fn nested_spans_launch_into_the_innermost_phase_and_detect_boundary_crossing() {
        let data = TimelineData {
            nvtx: vec![
                span(0, 100, MAIN, "measured"),
                span(0, 80, MAIN, "rollout"),
                span(20, 60, MAIN, "env_step"),
                span(30, 40, MAIN, "env_step"),
                span(0, 100, SERVER, "learner"),
            ],
            calls: vec![
                ApiCall(24, 26, MAIN, 1),
                ApiCall(59, 61, MAIN, 2),
                ApiCall(90, 91, MAIN, 3),
            ],
            gpu: vec![
                GpuOp(25, 45, Some(PID), Some(1), GpuKind::Kernel),
                GpuOp(62, 70, Some(PID), Some(2), GpuKind::Memcpy),
                GpuOp(93, 96, Some(PID), Some(3), GpuKind::Memset),
            ],
            ..Default::default()
        };
        let report = analyze_timeline(&data, seconds(100));
        let env = &report.phases["env_step"];
        assert_eq!(env.kernel_count, 1);
        ns(env.cpu_span_seconds, 40);
        ns(env.overlap_seconds, 20);
        ns(report.phases["rollout"].cpu_span_seconds, 40);
        assert_eq!(report.phases["mixed"].memcpy_count, 1);
        assert_eq!(report.phases["other"].memset_count, 1);
    }

    #[test]
    fn cross_thread_fallback_is_process_local_and_never_guesses_without_an_overlap() {
        let data = TimelineData {
            nvtx: vec![
                span(10, 100, MAIN, "measured"),
                span(0, 25, MAIN, "rollout"),
                span(25, 50, MAIN, "learner"),
                span(20, 30, OTHER_PROCESS, "env_step"),
            ],
            calls: vec![
                ApiCall(20, 21, SERVER, 7),
                ApiCall(23, 27, SERVER, 8),
                ApiCall(51, 51, SERVER, 9),
            ],
            gpu: vec![
                GpuOp(22, 30, Some(PID), Some(7), GpuKind::Kernel),
                GpuOp(26, 40, Some(PID), Some(8), GpuKind::Kernel),
                GpuOp(51, 65, Some(PID), Some(9), GpuKind::Memcpy),
                GpuOp(0, 10, Some(PID), None, GpuKind::Kernel),
                GpuOp(96, 120, Some(PID), None, GpuKind::Memset),
                GpuOp(45, 100, Some(pid(OTHER_PROCESS)), Some(7), GpuKind::Kernel),
            ],
            ..Default::default()
        };
        let report = analyze_timeline(&data, seconds(90));
        ns(report.phases["rollout"].cpu_span_seconds, 15);
        assert_eq!(report.phases["rollout"].kernel_count, 1);
        assert_eq!(report.phases["mixed"].kernel_count, 1);
        assert_eq!(report.phases["other"].memcpy_count, 1);
        assert_eq!(report.phases["other"].memset_count, 1);
        assert_eq!(report.phases["other"].kernel_count, 0);
        ns(report.phases["other"].gpu_busy_seconds, 18);
        assert!(!report.phases.contains_key("env_step"));
    }

    #[test]
    fn concurrent_gpu_work_has_separate_union_sum_and_overlap() {
        let data = TimelineData {
            nvtx: vec![span(0, 50, MAIN, "rollout"), span(50, 80, MAIN, "learner")],
            calls: vec![ApiCall(0, 4, MAIN, 1), ApiCall(50, 54, MAIN, 2)],
            gpu: vec![
                GpuOp(20, 70, Some(PID), Some(1), GpuKind::Kernel),
                GpuOp(55, 90, Some(PID), Some(2), GpuKind::Kernel),
                GpuOp(60, 66, Some(PID), Some(2), GpuKind::Memcpy),
            ],
            diagnostics: vec![
                "Number of incomplete CUPTI events dropped: 50. Incomplete events appear ..."
                    .into(),
                "Number of CUPTI events dropped: 10".into(),
                "Unrelated events dropped: 200".into(),
            ],
        };
        let report = analyze_timeline(&data, seconds(100));
        ns(report.gpu_busy_seconds, 70);
        ns(report.gpu_sum_seconds, 91);
        ns(report.gpu_overlap_seconds, 15);
        ns(report.cpu_gpu_overlap_seconds, 60);
        ns(report.phases["learner"].gpu_busy_seconds, 35);
        ns(report.phases["learner"].overlap_seconds, 25);
        assert!((report.gpu_busy_share - 0.70).abs() < 1e-10);
        assert_eq!(report.dropped_cupti_events, 60);
    }

    #[test]
    fn empty_and_invalid_intervals_are_safe() {
        let report = analyze_timeline(
            &TimelineData {
                nvtx: vec![
                    span(100, 100, MAIN, "measured"),
                    span(30, 20, MAIN, "rollout"),
                ],
                gpu: vec![GpuOp(20, 20, Some(PID), None, GpuKind::Kernel)],
                diagnostics: vec!["Number of CUPTI events dropped: unknown".into()],
                ..Default::default()
            },
            0.0,
        );
        assert_eq!(report.gpu_busy_share, 0.0);
        assert_eq!(report.dropped_cupti_events, 0);
        assert!(report.phases.is_empty());
        assert!(
            serde_json::from_str::<TimelineData>(
                r#"{"nvtx":[],"calls":[],"gpu":[[0,1,0,0,"invalid"]],"diagnostics":[]}"#
            )
            .is_err()
        );
    }
}
