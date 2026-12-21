# Contributing to ModuRL

Base your branch and pull request on `master`. Open an [issue](https://github.com/ModuRL/ModuRL/issues) before starting a large API change.

## Setup and checks

Use stable Rust (1.96 or newer) with `rustfmt` and `clippy`. Run these [CI checks](.github/workflows/rust.yml) from the repository root:

```sh
cargo fmt --all --check
cargo test --locked --verbose -p modurl -p modurl_gym
cargo test --locked --verbose --all-targets -p examples
```

Run Clippy on the whole workspace:

```sh
cargo clippy --workspace --all-targets -- -D warnings
```

For native changes, see the [ALE](crates/modurl_ale/README.md) or [MuJoCo](crates/modurl_mujoco/README.md) setup and run the relevant jobs from the workflow. For accelerator or performance changes, see the [CUDA and Metal guide](docs/src/run-on-cuda-or-metal.md) or the [benchmark runner](crates/benches/README.md).

## Before opening a PR

- Reproduce bugs with a regression test first: verify it fails without the fix and passes with it.
- Keep safe APIs sound for every safe caller. Check any preconditions that unsafe code relies on; documenting them does not make a safe call sound.
- Write Rustdoc in plain language. Specify required shapes, dtypes, devices, or value ranges instead of saying “valid input.” Explain the behavior without making the reader consult a paper.
- Add caller-visible changes to the unreleased section of [CHANGELOG.md](CHANGELOG.md). For breaking changes, say what callers need to change. Update the [book](docs/src) and [examples](crates/examples) where affected.
