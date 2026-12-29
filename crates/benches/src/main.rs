use burn::tensor::Device;
use std::{env, error::Error, process::ExitCode};

#[cfg(feature = "atari")]
mod atari_worker;
mod cache;
mod classic_worker;
mod cli;
mod gpu_timeline;
#[cfg(feature = "tracing")]
mod nvtx;
mod optimization;
mod phases;
#[cfg(all(feature = "atari", feature = "tracing"))]
mod profile;
mod runner;
#[cfg(feature = "atari")]
mod support;
mod worker;

const RESULT_PREFIX: &str = "BENCH_RESULT=";
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn debug_error(error: impl std::fmt::Debug) -> Box<dyn Error> {
    format!("{error:?}").into()
}

fn main() -> ExitCode {
    match entry() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn entry() -> Result<()> {
    let mut arguments = env::args().skip(1).peekable();
    match arguments.peek().map(String::as_str) {
        Some("__worker-capabilities") => {
            println!("{}", serde_json::to_string(&runner::Capabilities::local())?);
            Ok(())
        }
        Some("__worker-atari") => {
            arguments.next();
            #[cfg(all(feature = "atari", any(feature = "cuda", feature = "metal")))]
            cache::configure_worker();
            #[cfg(feature = "atari")]
            let result = atari_worker::run(arguments);
            #[cfg(not(feature = "atari"))]
            let result = Err("Atari requires --features atari".into());
            result
        }
        Some("__worker-classic") => {
            #[cfg(any(feature = "cuda", feature = "metal"))]
            cache::configure_worker();
            classic_worker::run(arguments.skip(1))
        }
        _ => cli::run(arguments),
    }
}

fn select_device(name: &str, backend: &str) -> std::result::Result<Device, String> {
    if backend == "libtorch" {
        return Err("Burn 0.23 removed the LibTorch backend; use --backend native".to_owned());
    }
    if backend != "native" {
        return Err(format!("unsupported backend: {backend}"));
    }
    match name {
        "cpu" => Ok(Device::flex()),
        #[cfg(feature = "cuda")]
        "cuda" => Ok(Device::cuda(0)),
        #[cfg(feature = "metal")]
        "metal" => Ok(Device::wgpu_msl(burn::tensor::DeviceKind::DefaultDevice)),
        #[cfg(not(feature = "cuda"))]
        "cuda" => Err(format!("device {name} requires --features {name}")),
        #[cfg(not(feature = "metal"))]
        "metal" => Err(format!("device {name} requires --features {name}")),
        _ => Err(format!("unsupported device: {name}")),
    }
}
