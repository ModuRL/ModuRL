use serde_json::Value;
use std::process::Command;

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
