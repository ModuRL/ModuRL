use serde::Serialize;
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::ErrorKind,
    path::{Path, PathBuf},
    process::Command,
};

use crate::{Result, cli::Target};

const WORKER_CACHE_DIR: &str = "MODURL_BENCH_WORKER_CACHE_DIR";
const WORKER_CACHE_OFF: &str = "MODURL_BENCH_WORKER_CACHE_OFF";

#[derive(Clone, Serialize)]
pub(crate) struct Status {
    status: &'static str,
    path: Option<PathBuf>,
    reason: Option<&'static str>,
}

pub(crate) struct Cache {
    pub(crate) report: Status,
    _lock: Option<File>,
}

impl Cache {
    pub(crate) fn prepare(
        root: Option<&Path>,
        label: &str,
        target: Target,
        dependencies: Option<&Value>,
    ) -> Result<Self> {
        if target == Target::Cpu {
            return Ok(Self::without_path("not_applicable"));
        }
        let Some(dependencies) = dependencies else {
            return Ok(Self::without_path("unmanaged_legacy_worker"));
        };
        let Some(root) = root else {
            return Ok(Self::without_path("disabled"));
        };
        fs::create_dir_all(root)?;
        let namespace = root.canonicalize()?.join("modurl-cubecl");
        real_directory(&namespace)?;
        let build = namespace.join(label);
        real_directory(&build)?;
        let path = build.join(target.backend());
        let lock_path = build.join(format!("{}.lock", target.backend()));
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)?;
        lock.try_lock()
            .map_err(|error| format!("could not lock {}: {error}", lock_path.display()))?;
        let stamp = json!({
            "schema": 1, "backend": target.backend(), "device": target.device(),
            "platform": [std::env::consts::OS, std::env::consts::ARCH],
            "dependencies": dependencies,
        });
        let (status, reason) = prepare_directory(&path, &stamp)
            .map_err(|error| format!("preparing benchmark cache {}: {error}", path.display()))?;
        Ok(Self {
            report: Status {
                status,
                path: Some(path),
                reason,
            },
            _lock: Some(lock),
        })
    }

    fn without_path(status: &'static str) -> Self {
        Self {
            report: Status {
                status,
                path: None,
                reason: None,
            },
            _lock: None,
        }
    }
}

impl Status {
    pub(crate) fn announce(&self, label: &str, target: Target) {
        let path = self
            .path
            .as_ref()
            .map_or_else(String::new, |path| format!(": {}", path.display()));
        let reason = self
            .reason
            .map_or_else(String::new, |reason| format!(" ({reason})"));
        eprintln!(
            "CubeCL cache [{label}/{}]: {}{path}{reason}",
            target.backend(),
            self.status
        );
    }

    pub(crate) fn configure(&self, command: &mut Command) {
        if let Some(path) = &self.path {
            command
                .env(WORKER_CACHE_DIR, path)
                .env_remove(WORKER_CACHE_OFF);
        } else if self.status == "disabled" {
            command
                .env(WORKER_CACHE_OFF, "1")
                .env_remove(WORKER_CACHE_DIR);
        }
    }
}

fn real_directory(path: &Path) -> std::io::Result<()> {
    match fs::create_dir(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            if fs::symlink_metadata(path)?.is_dir() {
                Ok(())
            } else {
                Err(std::io::Error::other(format!(
                    "not a real directory: {}",
                    path.display()
                )))
            }
        }
        Err(error) => Err(error),
    }
}

fn prepare_directory(path: &Path, stamp: &Value) -> Result<(&'static str, Option<&'static str>)> {
    let stamp_path = path.join("stamp.json");
    let outcome = match fs::symlink_metadata(path) {
        Err(error) if error.kind() == ErrorKind::NotFound => ("fresh", None),
        Err(error) => return Err(error.into()),
        Ok(metadata) if !metadata.is_dir() => {
            return Err("cache path is not a real directory".into());
        }
        Ok(_) => {
            let cached = fs::read(&stamp_path)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
            if cached.as_ref() == Some(stamp) {
                return Ok(("hit", None));
            }
            fs::remove_dir_all(path)?;
            (
                "invalidated",
                Some(if cached.is_some() {
                    "stamp changed"
                } else {
                    "stamp missing or unreadable"
                }),
            )
        }
    };
    fs::create_dir(path)?;
    fs::write(stamp_path, serde_json::to_vec_pretty(stamp)?)?;
    Ok(outcome)
}

#[cfg(any(feature = "cuda", feature = "metal"))]
pub(crate) fn configure_worker() {
    use burn_cubecl::cubecl::{
        config::{CacheConfig, CubeClRuntimeConfig, RuntimeConfig},
        records::RecordLevel,
    };
    let path = std::env::var_os(WORKER_CACHE_DIR);
    if path.is_none() && std::env::var_os(WORKER_CACHE_OFF).is_none() {
        return;
    }
    let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
    config.autotune.disable_cache = path.is_none();
    config.compilation.cache = path.is_some();
    if let Some(path) = path {
        config.environment.path = CacheConfig::Directory(path.into());
    } else {
        config.throughput.disable_cache = true;
        config.environment.records.level = RecordLevel::Off;
    }
    CubeClRuntimeConfig::set(config);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_is_kept_on_match_and_deleted_on_version_change() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("cache");
        let before = json!({"burn": {"version": "1", "source": "git#first"}});
        let after = json!({"burn": {"version": "1", "source": "git#second"}});
        assert_eq!(prepare_directory(&path, &before).unwrap(), ("fresh", None));
        fs::write(path.join("artifact"), "cached").unwrap();
        assert_eq!(prepare_directory(&path, &before).unwrap(), ("hit", None));
        assert!(path.join("artifact").exists());
        assert_eq!(
            prepare_directory(&path, &after).unwrap(),
            ("invalidated", Some("stamp changed"))
        );
        assert!(!path.join("artifact").exists());
        assert_eq!(prepare_directory(&path, &after).unwrap(), ("hit", None));
    }

    #[test]
    fn cache_with_missing_or_unreadable_stamp_is_deleted() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("cache");
        for malformed in [false, true] {
            fs::create_dir(&path).unwrap();
            if malformed {
                fs::write(path.join("stamp.json"), "not JSON").unwrap();
            }
            fs::write(path.join("artifact"), "stale").unwrap();
            assert_eq!(
                prepare_directory(&path, &json!({})).unwrap(),
                ("invalidated", Some("stamp missing or unreadable"))
            );
            assert!(!path.join("artifact").exists());
            fs::remove_dir_all(&path).unwrap();
        }
    }
}
