use crate::Result;
use burn::tensor::Device;
use modurl::{
    gym::{MultiGym, MultiGymStepInfo},
    spaces::ObservationSpace,
    tensor_rank::TensorBatchTypes,
};
use std::collections::BTreeMap;

pub(crate) enum EnvironmentPhase {
    Step,
    #[cfg(feature = "atari")]
    Rnd,
}

pub(crate) struct Environment<G>(pub G, pub EnvironmentPhase, pub bool);

impl<G, I, const A: usize> MultiGym<I, A> for Environment<G>
where
    G: MultiGym<I, A>,
{
    type Error = G::Error;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    fn step(
        &mut self,
        action: <Self::ActionSpace as TensorBatchTypes>::Batch,
    ) -> std::result::Result<
        MultiGymStepInfo<I, <Self::ObservationSpace as ObservationSpace>::Batch>,
        Self::Error,
    > {
        #[cfg(feature = "tracing")]
        if self.2 {
            return match self.1 {
                EnvironmentPhase::Step => {
                    tracing::trace_span!(target: "modurl::performance", "bench.env_step")
                        .in_scope(|| self.0.step(action))
                }
                #[cfg(feature = "atari")]
                EnvironmentPhase::Rnd => {
                    tracing::trace_span!(target: "modurl::performance", "bench.rnd")
                        .in_scope(|| self.0.step(action))
                }
            };
        }
        #[cfg(not(feature = "tracing"))]
        let _ = (&self.1, self.2);
        self.0.step(action)
    }

    fn reset(
        &mut self,
    ) -> std::result::Result<<Self::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        self.0.reset()
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.0.action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.0.observation_space()
    }

    fn num_envs(&self) -> usize {
        self.0.num_envs()
    }
}

pub(crate) type Times = BTreeMap<&'static str, f64>;

pub(crate) fn run<T>(
    enabled: bool,
    device: &Device,
    workload: impl FnOnce() -> Result<T>,
) -> Result<(T, Option<Times>)> {
    if !enabled {
        return Ok((workload()?, None));
    }
    #[cfg(feature = "tracing")]
    return capture::run(device, workload);
    #[cfg(not(feature = "tracing"))]
    {
        let _ = device;
        Err("--phases requires a build with --features tracing".into())
    }
}

pub(crate) fn start() {
    #[cfg(feature = "tracing")]
    capture::start();
}

#[cfg(feature = "tracing")]
mod capture {
    use super::*;
    use std::{
        cell::RefCell,
        time::{Duration, Instant},
    };
    use tracing::{Id, Subscriber};
    use tracing_subscriber::{Layer, layer::Context, prelude::*, registry::LookupSpan};

    struct Collector {
        device: Device,
        active: bool,
        stack: Vec<(u64, &'static str, Instant, Duration)>,
        times: Times,
        error: Option<burn::tensor::ExecutionError>,
    }

    thread_local! {
        static COLLECTOR: RefCell<Option<Collector>> = const { RefCell::new(None) };
    }

    impl Collector {
        fn synchronize(&mut self) {
            if let Err(error) = self.device.sync() {
                self.error.get_or_insert(error);
            }
        }
    }

    struct PhasesLayer;

    fn phase(name: &str) -> Option<&'static str> {
        Some(match name {
            "bench.env_step" => "env_step",
            "bench.rnd" => "rnd",
            "ppo.prepare_rollout" => "advantage",
            "ppo.collect_rollout" => "rollout",
            "ppo.compute_loss" => "learner_forward",
            "ppo.backpropagate" => "learner_backward_optimizer",
            "ppo.optimize" => "learner_other",
            "q_learning.optimize" | "deterministic_actor_critic.optimize" => "learner",
            _ => return None,
        })
    }

    impl<S: Subscriber + for<'span> LookupSpan<'span>> Layer<S> for PhasesLayer {
        fn on_enter(&self, id: &Id, context: Context<'_, S>) {
            let Some(name) = context.span(id).and_then(|span| phase(span.name())) else {
                return;
            };
            COLLECTOR.with_borrow_mut(|slot| {
                if let Some(collector) = slot.as_mut().filter(|collector| collector.active) {
                    collector.synchronize();
                    collector
                        .stack
                        .push((id.into_u64(), name, Instant::now(), Duration::ZERO));
                }
            });
        }

        fn on_exit(&self, id: &Id, _: Context<'_, S>) {
            COLLECTOR.with_borrow_mut(|slot| {
                let Some(collector) = slot.as_mut() else {
                    return;
                };
                if collector.stack.last().map(|frame| frame.0) != Some(id.into_u64()) {
                    return;
                }
                collector.synchronize();
                let (_, name, start, children) = collector.stack.pop().unwrap();
                let elapsed = start.elapsed();
                if let Some(parent) = collector.stack.last_mut() {
                    parent.3 += elapsed;
                }
                *collector.times.entry(name).or_default() +=
                    elapsed.saturating_sub(children).as_secs_f64();
            });
        }
    }

    pub(super) fn start() {
        COLLECTOR.with_borrow_mut(|slot| {
            if let Some(collector) = slot {
                collector.active = true;
            }
        });
    }

    pub(super) fn run<T>(
        device: &Device,
        workload: impl FnOnce() -> Result<T>,
    ) -> Result<(T, Option<Times>)> {
        COLLECTOR.with_borrow_mut(|slot| {
            *slot = Some(Collector {
                device: device.clone(),
                active: false,
                stack: Vec::new(),
                times: Times::new(),
                error: None,
            });
        });
        let subscriber = tracing_subscriber::registry().with(PhasesLayer);
        let result = tracing::subscriber::with_default(subscriber, workload);
        let collector = COLLECTOR
            .with_borrow_mut(Option::take)
            .expect("phase collector");
        let result = result?;
        if let Some(error) = collector.error {
            return Err(error.into());
        }
        if !collector.active || !collector.stack.is_empty() || collector.times.is_empty() {
            return Err("phase capture did not complete the measured window".into());
        }
        Ok((result, Some(collector.times)))
    }
}
