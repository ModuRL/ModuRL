use modurl::prelude::{PPOLogEntry, PPOLogger};

use crate::Result;

pub(crate) struct PpoUpdates {
    warmup_steps: usize,
    warmup: usize,
    measured: usize,
}

impl PpoUpdates {
    pub(crate) fn new(warmup_steps: usize) -> Self {
        Self {
            warmup_steps,
            warmup: 0,
            measured: 0,
        }
    }

    pub(crate) fn finish(
        self,
        steps: usize,
        mini_batch_size: usize,
        epochs: usize,
    ) -> Result<usize> {
        let warmup = (self.warmup_steps / mini_batch_size)
            .checked_mul(epochs)
            .ok_or("too many warmup PPO updates")?;
        let measured = (steps / mini_batch_size)
            .checked_mul(epochs)
            .ok_or("too many measured PPO updates")?;
        if (self.warmup, self.measured) != (warmup, measured) {
            return Err(format!(
                "PPO performed {} warmup and {} measured updates, expected {warmup} and {measured}",
                self.warmup, self.measured
            )
            .into());
        }
        Ok(self.measured)
    }
}

impl<I> PPOLogger<I> for PpoUpdates {
    fn log(&mut self, entry: &PPOLogEntry) {
        if entry.timestep <= self.warmup_steps {
            self.warmup += 1;
        } else {
            self.measured += 1;
        }
    }

    fn log_collections(&self) -> bool {
        false
    }
}
