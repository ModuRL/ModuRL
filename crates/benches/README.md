# End-to-end RL benchmarks

The Rust runner compares ModuRL, Stable-Baselines3 (SB3), and adapted CleanRL loops on the same training workloads. Like [Burn's backend comparison suite](https://github.com/tracel-ai/burn-bench/tree/main/crates/backend-comparison), it selects named workloads and backends independently, then reports all selected cases in the same table. Here the unit of work is an environment transition in a full training run, not an isolated tensor operation.

## Quick start

```console
sh crates/benches/setup-python.sh
cargo run --locked --release -p modurl-benches -- --list
cargo run --locked --release -p modurl-benches -- --python crates/benches/.venv/bin/python
```

On Windows, run `crates\benches\setup-python.bat` and pass `--python crates\benches\.venv\Scripts\python.exe`. Both setup scripts look for Python 3.13 through 3.10 and install [pinned Python worker dependencies](requirements.txt). On Linux and Windows, the scripts default to CPU PyTorch; set `PYTORCH_INDEX_URL` to a compatible PyTorch CUDA wheel index before first setup for CUDA. If an existing environment already has the pinned CPU wheel, use a separate CUDA environment and point `--python` at it. No Python installation is needed for `--framework modurl`.

Use repeatable `--run` and `--device` flags to select cases. CPU uses Burn Flex (the pure Rust CPU backend for this Burn version), CUDA uses Burn CUDA, and Metal uses Burn WGPU/MSL. The latter two require Cargo features `cuda` and `metal` respectively. For example:

```console
cargo run --locked --release -p modurl-benches --features cuda -- --run ppo-cartpole --backend cuda --python crates/benches/.venv/bin/python
```

The defaults are CPU and five samples per case. `--repeats N` changes sample count; `--steps N` changes only the measured window and must be a multiple of every selected run's step interval. `--threads N` changes tensor compute threads (default one), not environment count. Use repeated `--framework` flags to select a subset when diagnosing a runner. To compare a prebuilt copy of the suite, pass `--compare baseline=/path/to/modurl-benches`; the manager interleaves it with the current build and Python workers. Build each candidate in release mode before starting the sweep.

### Workloads

| Run | Why it is distinct | Warmup / measured transitions | `--steps` multiple |
| --- | --- | ---: | ---: |
| `ppo-cartpole` | Four synchronous classic-control environments, separate two-layer actor/value MLPs, categorical actions and on-policy GAE | 512 / 2,048 | 512 |
| `td3-pendulum` | Continuous normalized torque, CPU replay, two critics, target smoothing, delayed actor and Polyak updates | 544 / 128 | 2 |
| `ppo-breakout` | Threaded/process vectorization and U8 frame stacks feeding a shared convolutional encoder, rather than the separate MLPs used by CartPole | 40,960 / 40,960 | 4,096 |
| `dqn-breakout` | Single emulator, U8 replay with shared next stacks, discrete Bellman targets and hard target-network copies; opt in because of the memory budget | 80,004 / 4,096 | 4 |
| `rnd-montezuma-128` | 128 emulators, frozen RND target and trainable predictor, discounted novelty normalization and on-policy PPO | 16,384 / 16,384 | 16,384 |

The default sweep includes the first three; Breakout is skipped without `--rom`. Montezuma's Revenge is opt-in and skips without `--montezuma-rom`. The bundled ALE build requires CMake and a C/C++ toolchain. Without them, build with `--no-default-features` to run classic control and skip ModuRL's Atari comparison. The classic workloads do not use external simulators or assets.

### Atari batch sweep

```console
cargo run --locked --release -p modurl-benches --features cuda -- --backend cuda --run ppo-breakout --run rnd-montezuma-128 --num-envs 8,32,128 --repeats 2 --rom roms/breakout.bin --montezuma-rom roms/montezuma_revenge.bin --python crates/benches/.venv/bin/python
```

`--num-envs` changes both the inference batch and PPO minibatch size: each environment contributes 128 steps per rollout, and there are four minibatches per epoch. Each sweep case warms up and measures one rollout by default; `--steps` can extend the measured window if it is a multiple of every selected rollout size. Ratios use the ModuRL sample for the same run, device and environment count. DQN remains single-environment because scaling it would also change replay collection and the update schedule. The legacy Breakout defaults are unchanged without the sweep flag. Swept Python Atari cases and the default RND case use Linux fork workers that run only environments, not Torch operations; other platforms spawn workers, which may use more memory.

The Montezuma CleanRL arm adapts [`ppo_rnd_envpool.py`](https://github.com/vwxyzjn/cleanrl/blob/e421c2e50b81febf639fced51a69e2602593d50d/cleanrl/ppo_rnd_envpool.py). The matched arms keep its 128 × 128 default rollout, RND convolutional towers and 512 features, intrinsic/extrinsic weights, predictor sampling proportion and discounts. Both use the suite's local-ROM Atari pipeline instead of EnvPool, pixel scaling instead of observation-statistics pretraining, a single critic over mixed rewards instead of two critics, and a separate predictor optimizer run every four vector steps. This compares ModuRL's RND wrapper with an adapted CleanRL loop, not the unmodified upstream script. SB3 is explicitly reported as unsupported for this workload.

### Timing and matching

Each sample runs in a fresh process, one sample at a time. Runner order and workload/device order rotate between repeats. Timing excludes process and interpreter startup, imports, environment/model construction, and warmup (including first training updates and any compilation done there). The timed interval includes decisions, environment stepping/resets, storage, and learning. Devices synchronize at both boundaries. No reward, convergence, or sample-efficiency comparison is implied.

The scenarios share [workloads.json](workloads.json). The manager checks the reported configuration, measured/warmup transitions and update counts; TD3 also checks delayed actor updates. Counts are update rounds (one TD3 round optimizes both critics). The table shows arithmetic means and sample standard deviations for elapsed seconds and transitions/s; with one sample SD is unavailable. Speedup is runner median time divided by ModuRL median time for the same workload and target. JSON preserves the individual samples and additional statistics.

The CartPole model and loop adapt [CleanRL's `ppo.py`](https://github.com/vwxyzjn/cleanrl/blob/e421c2e50b81febf639fced51a69e2602593d50d/cleanrl/ppo.py): four environments, 128 steps each, four minibatches and four epochs. We use a constant learning rate, terminal-value bootstrapping, and the same clipped value objective across all three implementations.
Pendulum adapts [CleanRL's `td3_continuous_action.py`](https://github.com/vwxyzjn/cleanrl/blob/e421c2e50b81febf639fced51a69e2602593d50d/cleanrl/td3_continuous_action.py). It keeps the two 256-wide layers, batch size 256 and policy delay two, but shortens replay fill and training. All arms learn in normalized `[-1, 1]` action coordinates (the environment sees torque in `[-2, 2]`), sample without replacement and bootstrap through time limits. The first critic update uses the last random collection action.
Frameworks keep their own environment implementation, RNG, tensor kernels, and optimizer plumbing, so seeded trajectories and model weights need not match.

## Breakout comparison

The legacy `--algorithm ppo|dqn|all` selector still runs the matched Atari workloads and defaults to CUDA. Supply a local Breakout ROM; each emulator loads the same file without copying or installing it.

```console
cargo run --release -p modurl-benches --features cuda -- --algorithm ppo --device cuda --rom roms/breakout.bin --python crates/benches/.venv/bin/python
```

Use `--framework modurl`, `--framework sb3`, or `--framework cleanrl` to select runners. Repeat the flag to select several.
The default runs all three frameworks, with five fresh-process samples each and a rotating order between repeats.
`--algorithm all` runs both workloads sequentially and includes both in the report.
DQN's 1,000,000-transition replay keeps U8 `[4, 84, 84]` frame stacks in CPU memory, about 26 GiB per runner process before other overhead. Make sure that much RAM is free before running `--algorithm dqn` or `--algorithm all`.
All DQN arms copy the target on the configured transition interval. At a transition that also trains, SB3 copies before training via its collection hook; ModuRL and CleanRL copy after training.
`--steps` sets measured transitions, `--repeats` sets samples, and `--threads` sets tensor compute threads.
PPO still uses 32 environment workers when `--threads 1` is selected.
PPO `--steps` must be a positive multiple of 4,096 transitions.
Warmup is fixed per workload: PPO uses 40,960 transitions, and DQN uses 80,004.
The default PPO warmup is ten rollouts: 40,960 transitions and 160 optimizer updates.
Use `--steps 4096` to measure one rollout after warmup.

CUDA requires an NVIDIA driver and a CUDA-enabled PyTorch installation.
CUDA is the default benchmark target for all three frameworks.
Metal requires macOS and PyTorch MPS support.
Enable the matching Cargo feature (`cuda` or `metal`). The manager reports a skip for a backend that was not compiled in. Runtime accelerator errors fail the worker rather than falling back to CPU.
Both accelerator features enable Burn operation fusion and CubeCL kernel autotuning.
The Metal arm uses WGPU pinned to Metal/MSL; there is no separate generic WGPU arm.
CubeCL defaults to balanced tuning effort. CPU Flex does not use CubeCL fusion or autotuning.

SB3 and CleanRL default to PyTorch Inductor for the policy, value, Q and RND networks
used by each workload, including PPO loss, DQN loss and targets, and TD3 actor
and critic losses and targets. Forward and backward graphs
are warmed up outside timing. PPO uses fixed-size training minibatches; variable-size
CleanRL terminal-value inference stays eager. If compilation fails (for example, no
C++ compiler or CUDA-compatible Triton), or a new graph is requested after warmup,
the worker starts over eagerly and reports `eager (compile unavailable)` with the
reason in JSON. Use `--python-compile off` to request eager explicitly.

JSON records each sample's fusion, autotuning and TF32 settings. CUDA permits TF32
convolution in both implementations; PyTorch CUDA matmul follows the local worker's
CubeK matmul setting advertised by the primary ModuRL build, or the first eligible
`--compare` build when the primary cannot run that case (allowed by default).
The speedup column still uses the primary build only. Other builds may use a different setting. These flags permit reduced precision where
supported; they do not guarantee identical kernel choices.

### Persistent ModuRL GPU cache

CUDA and Metal workers share CubeCL's autotuning cache across fresh processes
and benchmark invocations. CUDA also persists compiled PTX. The benchmark's
WGPU/MSL path does not persist compiled Metal shaders through CubeCL. The
default cache parent is `target/benchmark-cache` relative to the run directory.
Use `--cache-dir /path/to/cache` to change it or `--cache-dir off` to disable
CubeCL environment persistence for these workers. This does not change Python
or GPU driver caches.

The manager owns only the `modurl-cubecl/<build-label>/<backend>` directories
under that parent. An incompatible, missing, or unreadable stamp causes the
corresponding directory to be deleted and recreated. The stamp records the
resolved Burn, CubeCL, and CubeK package versions and sources (including Git
revisions or local source fingerprints); CubeCL keys its entries by hardware
and compiler. A matching stamp is reported as a cache hit, not a guarantee
that every kernel or tuning key is already cached. Older comparison binaries
without cache support are reported as unmanaged.

Warmup still runs before the timed window. JSON reports cache status and path
for each ModuRL case, `worker_wall_seconds` for each worker including warmup, and
`serial_worker_seconds` summed across headline and diagnostic workers.

### LibTorch comparison

Burn 0.23 removed the LibTorch backend. Use a ModuRL revision pinned to Burn 0.22 to reproduce
older LibTorch comparisons. SB3 and CleanRL still use their installed PyTorch version.

### PPO performance tracing

Use `--phases` for a synchronized diagnostic pass across the selected frameworks. Build with `--features tracing` when including ModuRL:

```console
cargo run --locked --release -p modurl-benches --features tracing -- --run ppo-cartpole --run td3-pendulum --repeats 1 --phases --python crates/benches/.venv/bin/python
```

The manager runs one additional fresh-process profile per case **after** the headline throughput samples. Phase shares use that profile's elapsed time, not the unfenced benchmark time. The phase rows are exclusive; `other` is unclassified time, including overhead from synchronization and the profiler itself. The JSON report stores the profile separately from ordinary samples. `--trace-dir` and `--phases` cannot be combined.

Use `--phase-mode gpu-timeline` on CUDA to collect GPU activity without waiting at phase boundaries. It requires Nsight Systems (`nsys` on `PATH` or `NSYS_BIN`) and a `python3` with SQLite support. ModuRL still requires `--features cuda,tracing`. `--phase-mode synchronized` is equivalent to `--phases`.

The JSON `profile.gpu_timeline` reports wall time, GPU busy time (the union of kernel and memory operation intervals), the sum of those intervals, and time with concurrent GPU work separately. Phase rows report exclusive CPU spans and attributed GPU activity, which can overlap and should not be added into a wall-time total. Launches are matched to the active phase on their CUDA API thread, or to overlapping phase spans on other threads of the same process if the launch thread has no phase spans. Multiple matching phases are `mixed`; no match is `other`. These are launch-time labels: deferred Burn fusion can obscure the original phases of the operations in a kernel. If Nsight reports dropped CUPTI events, the GPU totals are incomplete.

PPO reports `env_step`, `rollout` (policy inference plus collection bookkeeping), `advantage`, `learner_forward`, `learner_backward_optimizer`, and remaining learner work in `learner_other`. Montezuma also reports `rnd` (intrinsic reward plus predictor update). DQN and TD3 report `env_step` and `learner`; the existing ModuRL spans do not separate replay sampling, backward or the optimizer inside that update. In all arms, `env_step` measures CPU environment stepping, including reset and vectorization work, but excludes transfers between the environment and learner devices. Diagnostic shares are not suitable for comparing headline throughput.

Use `--trace-dir` to record ModuRL's measured PPO interval after warmup:

```console
cargo run --release -p modurl-benches --features cuda,tracing -- --algorithm ppo --device cuda --framework modurl --rom roms/breakout.bin --repeats 1 --trace-dir target/ppo-traces --output target/ppo-traced.json
```

The `tracing` Cargo feature enables profiling. The manager creates a separate trace file per sample.
Open the JSON trace in Perfetto to inspect nested spans. Each file also contains a `summary` array.
`inclusive_seconds` includes child spans. `self_seconds` excludes their durations. Do not sum nested inclusive times.
The runner prints the largest self times in its captured log under `target/benchmark-logs`.
The report records trace paths and timing mode.

Normal traces measure host elapsed time. GPU work can complete during a later span that waits for results.
Add `--trace-sync` for a diagnostic run that waits for the device at each span boundary.
Synchronization reduces overlap and changes throughput. Compare synchronized traces only as diagnostic measurements.
Neither trace mode records individual GPU kernel events.

## Shared workload

| Setting | PPO | DQN |
| --- | --- | --- |
| Environments | 32 parallel workers | One synchronous environment |
| Model | Shared Nature CNN, actor and critic heads | Nature CNN, four-action Q head |
| Trainable parameters | 1,686,693 | 1,686,180 online parameters |
| Observations | U8 `[batch_size, 4, 84, 84]` | U8 `[batch_size, 4, 84, 84]` |
| Collection | 128 steps per worker; 4,096-transition rollout | One transition per step |
| Updates | Four epochs; four 1,024-transition minibatches per epoch | One 32-transition update per four steps |
| Replay | Not applicable | 1M transitions on CPU; sampled batches move to the training device |
| Adam | Rate `2.5e-4`, epsilon `1e-5` | Rate `1e-4`, epsilon `1e-8` |
| Warmup | Ten complete rollouts and updates by default | 80,000 collection steps, then four steps and one update |
| Measured sample | 40,960 transitions; 160 optimizer steps | 4,096 transitions; 1,024 optimizer steps |

Environment output, rollout storage, and replay samples remain U8.
Models convert observations to F32 and divide by 255 inside their forward methods.
The DQN replay shares each next observation stack with the next transition's current stack.
Its stack storage needs about 26.3 GiB at capacity, plus metadata and saved truncation observations.
It does not deduplicate individual overlapping frames.

All environments use minimal actions, no sticky actions, up to 30 initial no-ops, action repeat four, and two-frame max pooling.
They also use episodic lives, FIRE reset, clipped rewards, 84-by-84 grayscale frames, and four-frame stacks.
PPO limits games to 400,000 emulator frames; DQN uses 108,000 frames.
These limits count emulator frames, rather than repeated agent actions.

PPO uses gamma 0.99, GAE lambda 0.95, clip range 0.1, entropy coefficient 0.01, and gradient norm limit 0.5.
Advantages use sample standard deviation within each minibatch.
The value objective is the maximum of clipped and unclipped squared errors, with total-loss coefficient 0.25.
DQN uses vanilla one-step targets, MSE without gradient clipping, gamma 0.99, and a hard target copy every 1,000 transitions.
Its epsilon decreases from 1.0 to 0.01 over 1M absolute transitions, including warmup.
Learning rates remain constant during both benchmarks.

## Atari timing and framework adaptations

Timing includes inference, stepping and resets, worker communication, storage, targets, losses, gradients, optimizer steps, and target updates.
It excludes process startup, compilation, construction, and warmup. Devices synchronize at the timing boundaries.
DQN warmup includes one update to initialize training kernels before timing.
Measured DQN transitions continue from warmup without resetting the environments.

ModuRL uses worker threads. SB3 uses `SubprocVecEnv`; CleanRL uses Gymnasium `AsyncVectorEnv`.
ModuRL initializes native environments serially before starting parallel reset and step commands, because ALE constructors change shared process data.
The Python workers use the spawn start method. Reports record thread or process workers and emulator versions.
ModuRL links bundled ALE 0.6; Python uses ALE 0.11.2. These versions and their random-number generators can produce different trajectories.
The suite matches preprocessing settings and training work, but does not claim identical emulator frames or rewards.

SB3 retains its policy, collection, rollout, replay, and scheduling machinery.
Its adapted PPO training method uses the shared value objective; its adapted DQN method uses MSE without gradient clipping.
Policy adapters pass byte observations directly into the feature model, including terminal-value prediction.
The replay adapter preserves truncated terminal observations and samples distinct transition rows.

CleanRL runners adapt [ppo_atari.py](https://github.com/vwxyzjn/cleanrl/blob/e421c2e50b81febf639fced51a69e2602593d50d/cleanrl/ppo_atari.py)
and [dqn_atari.py](https://github.com/vwxyzjn/cleanrl/blob/e421c2e50b81febf639fced51a69e2602593d50d/cleanrl/dqn_atari.py).
They use parallel PPO workers, U8 storage, constant learning rates, and terminal-value bootstrapping for truncations.
They retain the shared clipped value objective and use the same replay adapter as SB3.
Logging, evaluation, checkpointing, and learning-rate annealing are excluded.

The suite measures throughput, not final reward or sample efficiency.
`requirements-cpu-windows.txt` records the historical Python environment and is not the Atari installation list.

## Results and checks

The Rust manager writes every timing sample, versions, worker details, configuration, ROM SHA-256, and system metadata to JSON.
Complete runner output is saved under `target/benchmark-logs`; failed runs point to the affected log.
Timestamped filenames under `target/benchmark-results` keep reports separate.
Use `--output <path>` to select a report path.

```console
cargo test --locked -p modurl-benches
cargo clippy --locked -p modurl-benches --all-targets --no-deps -- -D warnings
crates/benches/.venv/bin/python -m unittest discover -s crates/benches/python
```

Unit tests use small synthetic byte observations and require no ROM.
