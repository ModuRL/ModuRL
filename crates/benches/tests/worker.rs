use serde_json::Value;
use std::process::Command;

#[test]
fn list_and_help_work_with_other_options() {
    let list = Command::new(env!("CARGO_BIN_EXE_modurl-benches"))
        .args(["--device", "cpu", "--list"])
        .output()
        .unwrap();
    assert!(list.status.success());
    let stdout = String::from_utf8(list.stdout).unwrap();
    assert!(
        stdout
            .lines()
            .any(|line| line.starts_with("rnd-montezuma-128  ")
                && line.ends_with("(requires --montezuma-rom)"))
    );
    let help = Command::new(env!("CARGO_BIN_EXE_modurl-benches"))
        .args(["--device", "cpu", "--help"])
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8(help.stdout).unwrap().contains("Usage:"));
}

#[test]
fn rnd_reports_swept_batches_and_unsupported_arms_without_a_rom() {
    let output = Command::new(env!("CARGO_BIN_EXE_modurl-benches"))
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
        .args([
            "--run",
            "rnd-montezuma-128",
            "--num-envs",
            "8,128",
            "--repeats",
            "1",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains(
        "| rnd-montezuma-128 | 8 | flex / cpu | modurl | 0 | skipped: supply --montezuma-rom"
    ));
    assert!(stdout.contains(
        "| rnd-montezuma-128 | 128 | torch / cpu | sb3 | 0 | skipped: SB3 has no matched PPO + RND"
    ));
}

#[test]
fn classic_cpu_workers_complete_training() {
    for (run, steps, updates, actor_updates) in [
        ("ppo-cartpole", 512, 16, None),
        ("td3-pendulum", 2, 2, Some(1)),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_modurl-benches"))
            .args([
                "__worker-classic",
                "--run",
                run,
                "--device",
                "cpu",
                "--steps",
                &steps.to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{run}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        let result: Value = serde_json::from_str(
            stdout
                .lines()
                .find_map(|line| line.strip_prefix("BENCH_RESULT="))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(result["run"], run);
        assert_eq!(result["measured_steps"], steps);
        assert_eq!(result["optimizer_steps"], updates);
        assert_eq!(result["actor_updates"].as_u64(), actor_updates);
    }
}
