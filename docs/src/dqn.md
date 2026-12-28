# DQN

This page builds a DQN agent for CartPole. It uses one vectorized CartPole
environment, an owned Q-network, an epsilon schedule, and an
experience replay buffer. You need Rust, Cargo, and the dependencies from
[Getting Started](./getting-started.md).

The program trains for 500,000 environment transitions, so the first complete
run takes longer than the PPO quick-start. Lower `training_horizon` and the
argument to `learn` together when you only want to check that the program runs.

## The Q-Networks

Create an online Q-network. The agent creates its detached target copy.
CartPole has four observation values and two discrete actions, so the network reads the environment's observation shape and produces
two Q-values.

`DQNAgent` needs a `Discrete` action space. `CartPoleV1` supplies that concrete type through `env.action_space()`.
The Q-network's output dtype must match the environment reward dtype. Replay stores rewards without casting them.
For an F64 Q-network, use an environment with F64 rewards or explicitly convert its reward tensor with an output wrapper.

## Complete Program

Enable Burn `0.23.0-pre.4` features `std`, `optim`, `flex`, and `autodiff` in the application.

```rust,ignore
use burn::{optim::AdamWConfig, tensor::{DType, Device}};
use modurl::prelude::*;
use modurl_gym::classic_control::cartpole::CartPoleV1;

fn main() {
    let device = Device::flex().autodiff();

    let environment_device = Device::flex();
    let envs = vec![CartPoleV1::builder().seed(42).build().unwrap()];
    let env = VectorizedGymWrapper::new(envs).unwrap();
    let mut env = DeviceMultiGymWrapper::new(env, environment_device, device.clone());
    let observation_space = env.observation_space();
    let mut q_network = OnlineTarget::new(
        MLP::builder()
            .input_size(observation_space.shape().as_leaf().unwrap()[0])
            .output_size(env.action_space().get_possible_values())
            .options((&device, DType::F32))
            .hidden_layer_sizes(vec![64, 64])
            .build()
            .expect("failed to build the online Q-network"),
    );
    let mut optimizer = AdamWConfig::new().init();

    let mut agent = DQNAgent::builder()
        .action_space(env.action_space())
        .observation_space(observation_space)
        .learning_rate(2.5e-4)
        .replay_capacity(10_000)
        .batch_size(128)
        .training_start(10_000)
        .update_frequency(10)
        .target_update_interval(500)
        .training_horizon(500_000)
        .epsilon_schedule(|progress: f64| {
            let exploration_progress = (progress / 0.5).min(1.0);
            1.0 + (0.05 - 1.0) * exploration_progress
        })
        .build()
        .expect("DQN configuration should be valid");

    let models = QModels::builder()
        .network(&mut q_network)
        .optimizer(&mut optimizer)
        .build();
    agent
        .learn(models, &mut env, 500_000)
        .expect("DQN learning failed");
    println!("Training complete.");
}
```

The Burn optimizer updates the owned online model. The target model has no gradient graph.
The agent copies the online model at construction and every 500 transitions.

DQN and DDQN accept a constant `f64` or a `ParameterSchedule` in
`.learning_rate(...)`. For example, use `LinearSchedule::new(2.5e-4, 1e-5)`
to decay the rate over `training_horizon`. Each optimizer update uses its
collection timestep; rates must stay finite and positive.

The epsilon schedule decreases exploration from `1.0` to `0.05` during the
first half of the 500,000-transition horizon. The agent collects 10,000
transitions before its first update, then samples 128 replay entries every 10
transitions.

Run the program with:

```sh
cargo run
```

When training finishes, it prints `Training complete.`. Read [Value-Based
Training](./q-learning.md) for the DQN and DDQN distinction, or [Double
DQN](./ddqn.md) to use the alternative target calculation. To record and
interpret training metrics, read [Understand a Q-Learning Training
Run](./understand-q-learning-training.md).

## Save and Load Weights

Because your program owns `q_network: OnlineTarget<M>` directly, you can save
both the online and target Q-networks together (or just `q_network.online()`)
between `learn` calls using Burn's `Module` persistence methods:

```rust,ignore
use burn::module::Module;

q_network.save_file("dqn-cartpole.bpk").unwrap();
```

To reload, construct an `OnlineTarget` with the same architecture and load the
file before passing it to `QModels`:

```rust,ignore
let mut q_network = q_network
    .try_load_file("dqn-cartpole.bpk")
    .unwrap();
// Pass &mut q_network to QModels::builder().network(&mut q_network).
```

`DDQNAgent` follows the same pattern. Saving `OnlineTarget<M>` preserves both
online and target weights; for greedy evaluation, pass `q_network.online()` to
`agent.act(...)` with `.epsilon_schedule(0.0)`.

## Graph a Training Run

Run the repository example when you want terminal graphs instead of the minimal
program above:

```sh
cargo run --example dqn_cartpole
```

The example prints each completed CartPole episode's collection step, length,
and return during training. After its 500,000-transition run, it plots DQN loss,
exploration epsilon, mean selected Q-values, episode returns, and episode
lengths. The update metrics come from replay batches; the episode graphs come
from the current collection stream. Read [Understand a Q-Learning Training
Run](./understand-q-learning-training.md) for the distinction.
