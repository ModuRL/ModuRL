use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

fn main() {
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    println!("cargo:rerun-if-changed=Cargo.toml");
    let mut features = Vec::new();
    for feature in ["cuda", "metal"] {
        if env::var_os(format!("CARGO_FEATURE_{}", feature.to_ascii_uppercase())).is_some() {
            features.push(feature);
        }
    }
    if features.is_empty() {
        println!("cargo:rustc-env=MODURL_GPU_CACHE_IDENTITY=[]");
        return;
    }
    let lock = fs::read_to_string("../../Cargo.lock").expect("read Cargo.lock for benchmark cache");
    let lock: toml::Table = toml::from_str(&lock).expect("parse Cargo.lock for benchmark cache");
    let mut identity = Vec::new();
    let mut local_packages = false;
    for package in lock["package"].as_array().expect("Cargo.lock packages") {
        let name = package["name"].as_str().expect("package name");
        if !cache_dependency(name) {
            continue;
        }
        if let Some(source) = package.get("source").and_then(toml::Value::as_str) {
            let version = package["version"].as_str().expect("package version");
            identity.push(json!({"name": name, "version": version, "source": source}));
        } else {
            local_packages = true;
        }
    }
    if local_packages {
        identity.extend(local_dependencies(&features));
    }
    identity.sort_by_cached_key(Value::to_string);
    println!(
        "cargo:rustc-env=MODURL_GPU_CACHE_IDENTITY={}",
        json!(identity)
    );
}

fn cache_dependency(name: &str) -> bool {
    ["burn", "cubecl", "cubek"].iter().any(|prefix| {
        name == *prefix
            || name
                .strip_prefix(prefix)
                .is_some_and(|tail| tail.starts_with('-'))
    })
}

fn local_dependencies(features: &[&str]) -> Vec<Value> {
    let output = Command::new(env::var_os("CARGO").expect("CARGO"))
        .args([
            "metadata",
            "--format-version",
            "1",
            "--locked",
            "--offline",
            "--no-default-features",
            "--features",
            &features.join(","),
            "--filter-platform",
            &env::var("TARGET").expect("TARGET"),
        ])
        .output()
        .expect("run cargo metadata for benchmark cache");
    assert!(
        output.status.success(),
        "benchmark cache cargo metadata: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: Value = serde_json::from_slice(&output.stdout).expect("Cargo metadata JSON");
    metadata["packages"].as_array().expect("Cargo packages").iter()
        .filter_map(|package| {
            let name = package["name"].as_str().expect("package name");
            (cache_dependency(name) && package["source"].is_null()).then(|| {
                json!({"name": name, "version": package["version"], "source": path_identity(package)})
            })
        }).collect()
}

fn path_identity(package: &Value) -> Value {
    let manifest = Path::new(
        package["manifest_path"]
            .as_str()
            .expect("path dependency manifest"),
    );
    let root = manifest.parent().expect("path dependency root");
    let mut paths = BTreeSet::from([manifest.to_path_buf()]);
    for target in package["targets"]
        .as_array()
        .expect("Cargo package targets")
    {
        let source = PathBuf::from(target["src_path"].as_str().expect("target source path"));
        let base = source.parent().expect("target source directory");
        paths.insert(if base == root {
            source
        } else {
            base.to_path_buf()
        });
    }
    let mut digest = Sha256::new();
    for path in &paths {
        if !path
            .ancestors()
            .skip(1)
            .any(|parent| paths.contains(parent))
        {
            hash_path(root, path, &mut digest);
        }
    }
    let revision = git_output(root, &["rev-parse", "HEAD"]);
    if revision.is_some() {
        let mut refs = vec!["HEAD".to_owned(), "packed-refs".to_owned()];
        refs.extend(git_output(root, &["symbolic-ref", "HEAD"]));
        for reference in refs {
            if let Some(path) = git_output(
                root,
                &[
                    "rev-parse",
                    "--path-format=absolute",
                    "--git-path",
                    &reference,
                ],
            ) && Path::new(&path).exists()
            {
                println!("cargo:rerun-if-changed={path}");
            }
        }
    }
    json!({"path": root, "git_revision": revision, "sha256": format!("{:x}", digest.finalize())})
}

fn git_output(root: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn hash_path(root: &Path, path: &Path, digest: &mut Sha256) {
    println!("cargo:rerun-if-changed={}", path.display());
    if path.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(path)
            .expect("read dependency source directory")
            .map(|entry| entry.expect("dependency source entry").path())
            .collect();
        entries.sort();
        for entry in entries {
            hash_path(root, &entry, digest);
        }
    } else {
        let data = fs::read(path).expect("read dependency source");
        let relative = path
            .strip_prefix(root)
            .unwrap_or(path)
            .as_os_str()
            .as_encoded_bytes();
        digest.update(relative.len().to_le_bytes());
        digest.update(relative);
        digest.update(data.len().to_le_bytes());
        digest.update(data);
    }
}
