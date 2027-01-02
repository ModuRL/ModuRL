use std::collections::HashMap;

use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId},
    optim::{GradientsParams, ModuleOptimizer},
    tensor::{DType, Device, Tensor},
};
use thiserror::Error;

/// Errors returned when constructing or updating an [`OnlineTarget`].
#[derive(Debug, Error)]
pub enum OnlineTargetError {
    #[error("tau must be finite and within 0..=1, got {tau}")]
    InvalidPolyakCoefficient { tau: f64 },
    #[error("online and target models do not have matching parameter IDs")]
    ParameterMismatch,
    #[error("online and target parameter shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("online and target parameter dtype mismatch: expected {expected:?}, got {actual:?}")]
    DTypeMismatch { expected: DType, actual: DType },
    #[error("online and target models must be on the same device")]
    DeviceMismatch,
}

/// Pairs an online Burn [`Module`] with a detached target copy initialized by cloning.
/// Both models are exposed as named module children (`online` and `target`) so Burn's
/// `save_file` / `try_load_file` persist and restore them together.
#[derive(Clone, Debug)]
pub struct OnlineTarget<M: Module> {
    online: M,
    target: M,
}

impl<M: Module> Module for OnlineTarget<M> {
    fn collect_devices(&self, devices: Vec<Device>) -> Vec<Device> {
        let devices = self.online.collect_devices(devices);
        self.target.collect_devices(devices)
    }

    fn fork(self, device: &Device) -> Self {
        Self {
            online: self.online.fork(device),
            target: self.target.fork(device),
        }
    }

    fn to_device(self, device: &Device) -> Self {
        Self {
            online: self.online.to_device(device),
            target: self.target.to_device(device),
        }
    }

    fn visit<V: ModuleVisitor>(&self, visitor: &mut V) {
        visitor.enter_module("online", "OnlineTarget");
        self.online.visit(visitor);
        visitor.exit_module("online", "OnlineTarget");
        visitor.enter_module("target", "OnlineTarget");
        self.target.visit(visitor);
        visitor.exit_module("target", "OnlineTarget");
    }

    fn map<T: ModuleMapper>(self, mapper: &mut T) -> Self {
        mapper.enter_module("online", "OnlineTarget");
        let online = self.online.map(mapper);
        mapper.exit_module("online", "OnlineTarget");
        mapper.enter_module("target", "OnlineTarget");
        let target = self.target.map(mapper);
        mapper.exit_module("target", "OnlineTarget");
        Self { online, target }
    }

    fn train(self) -> Self {
        Self {
            online: self.online.train(),
            target: self.target.valid(),
        }
    }

    fn valid(&self) -> Self {
        Self {
            online: self.online.valid(),
            target: self.target.valid(),
        }
    }

    fn materialize(self) -> Self {
        Self {
            online: self.online.materialize(),
            target: self.target.materialize(),
        }
    }
}

impl<M: Module> OnlineTarget<M> {
    /// Enables training mode on `online` and initializes `target` as a detached clone.
    pub fn new(online: M) -> Self {
        let online = online.train();
        let target = online.clone().valid();
        Self { online, target }
    }

    /// Combines an existing online model and target model after verifying that all float parameters
    /// have identical IDs, shapes, dtypes, and devices.
    pub fn from_parts(online: M, target: M) -> Result<Self, OnlineTargetError> {
        validate_online_target_pair(&online, &target)?;
        Ok(Self {
            online: online.train(),
            target: target.valid(),
        })
    }

    /// Returns a reference to the online model.
    pub fn online(&self) -> &M {
        &self.online
    }

    /// Returns a mutable reference to the online model.
    ///
    /// Mutating parameters in place keeps online and target parameter IDs aligned.
    /// To swap in a newly constructed model with fresh parameter IDs, use [`Self::replace_online`]
    /// or call [`Self::hard_update`] afterward.
    pub fn online_mut(&mut self) -> &mut M {
        &mut self.online
    }

    /// Replaces the online model with `online` in training mode and re-syncs the target snapshot.
    pub fn replace_online(&mut self, online: M) {
        self.online = online.train();
        self.target = self.online.clone().valid();
    }

    /// Returns a reference to the detached target model.
    pub fn target(&self) -> &M {
        &self.target
    }

    /// Consumes the pair and returns `(online, target)`.
    pub fn into_parts(self) -> (M, M) {
        (self.online, self.target)
    }

    /// Copies online parameters into a detached target snapshot, preserving parameter IDs and layouts.
    pub fn hard_update(&mut self) {
        self.target = self.online.clone().valid();
    }

    /// Verifies that online and target float parameters have identical IDs, shapes, dtypes, and devices.
    pub fn validate(&self) -> Result<(), OnlineTargetError> {
        validate_online_target_pair(&self.online, &self.target)
    }

    /// Updates target parameters to `tau * online + (1 - tau) * target` and detaches them.
    /// Rejects a non-finite `tau`, a `tau` outside `0..=1`, or mismatched online/target parameter layouts.
    pub fn polyak_update(&mut self, tau: f64) -> Result<(), OnlineTargetError> {
        if !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
            return Err(OnlineTargetError::InvalidPolyakCoefficient { tau });
        }
        if tau == 0.0 {
            return Ok(());
        }
        if tau == 1.0 {
            self.hard_update();
            return Ok(());
        }
        validate_online_target_pair(&self.online, &self.target)?;
        self.target = interpolate_target_model(&self.online, self.target.clone(), tau);
        Ok(())
    }

    /// Applies one optimizer step to the online model in training mode, leaving the target unchanged.
    pub(crate) fn step_optimizer(
        &mut self,
        optimizer: &mut ModuleOptimizer,
        learning_rate: f64,
        gradients: GradientsParams,
    ) {
        self.online = optimizer.step(learning_rate, self.online.clone().train(), gradients);
    }

    /// Ensures the online model is in training mode.
    pub(crate) fn ensure_train(&mut self) {
        self.online = self.online.clone().train();
    }
}

struct ParamMeta {
    shape: Vec<usize>,
    dtype: DType,
    device: Device,
}

struct ParamMetaCollector {
    params: HashMap<ParamId, ParamMeta>,
}

impl ModuleVisitor for ParamMetaCollector {
    /// Records the shape, dtype, and device of a rank-D Float parameter.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let tensor = param.val();
        self.params.insert(
            param.id,
            ParamMeta {
                shape: tensor.dims().to_vec(),
                dtype: tensor.dtype(),
                device: tensor.device(),
            },
        );
    }
}

pub(crate) fn validate_online_target_pair<M: Module>(
    online: &M,
    target: &M,
) -> Result<(), OnlineTargetError> {
    let mut online_collector = ParamMetaCollector {
        params: HashMap::new(),
    };
    online.visit(&mut online_collector);

    let mut target_collector = ParamMetaCollector {
        params: HashMap::new(),
    };
    target.visit(&mut target_collector);

    if online_collector.params.len() != target_collector.params.len() {
        return Err(OnlineTargetError::ParameterMismatch);
    }

    for (id, online_meta) in &online_collector.params {
        let Some(target_meta) = target_collector.params.get(id) else {
            return Err(OnlineTargetError::ParameterMismatch);
        };
        if online_meta.shape != target_meta.shape {
            return Err(OnlineTargetError::ShapeMismatch {
                expected: online_meta.shape.clone(),
                actual: target_meta.shape.clone(),
            });
        }
        if online_meta.dtype != target_meta.dtype {
            return Err(OnlineTargetError::DTypeMismatch {
                expected: online_meta.dtype,
                actual: target_meta.dtype,
            });
        }
        if online_meta.device != target_meta.device {
            return Err(OnlineTargetError::DeviceMismatch);
        }
    }

    Ok(())
}

/// Updates a cloned target model with `tau * online + (1 - tau) * target` and disables target gradients.
/// Callers must validate matching parameter IDs, shapes, dtypes, and devices beforehand.
pub(crate) fn interpolate_target_model<N: Module>(online: &N, target: N, tau: f64) -> N {
    if tau == 0.0 {
        return target;
    }
    if tau == 1.0 {
        return online.clone().valid();
    }
    let mut values = ParameterValues {
        values: GradientsParams::new(),
    };
    online.visit(&mut values);
    let mut mapper = TargetUpdateMapper {
        values: values.values,
        tau,
    };
    target.map(&mut mapper).valid()
}

struct ParameterValues {
    values: GradientsParams,
}

impl ModuleVisitor for ParameterValues {
    /// Captures a detached copy of a rank-D Float parameter preserving its shape.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.values.register(param.id, param.val().detach());
    }
}

struct TargetUpdateMapper {
    values: GradientsParams,
    tau: f64,
}

impl ModuleMapper for TargetUpdateMapper {
    /// Polyak-averages a rank-D Float target parameter with its matching online parameter shape.
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let Some(online) = self.values.get::<D>(param.id) else {
            unreachable!("validated online and target parameter IDs must match");
        };
        param.map(|target| online * self.tau + target.detach() * (1.0 - self.tau))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::MLP;

    fn make_mlp(device: &Device) -> MLP {
        MLP::builder()
            .input_size(4)
            .output_size(2)
            .hidden_layer_sizes(vec![8])
            .options(device)
            .build()
            .unwrap()
    }

    #[test]
    fn new_clones_target_and_polyak_interpolates() {
        let _guard = crate::sampling::tests::lock_rng();
        let device = Device::flex().autodiff();
        let mut pair = OnlineTarget::new(make_mlp(&device));
        pair.polyak_update(0.5).unwrap();
        pair.hard_update();

        assert!(matches!(
            pair.polyak_update(-0.1),
            Err(OnlineTargetError::InvalidPolyakCoefficient { .. })
        ));
        assert!(matches!(
            pair.polyak_update(1.5),
            Err(OnlineTargetError::InvalidPolyakCoefficient { .. })
        ));
        assert!(matches!(
            pair.polyak_update(f64::NAN),
            Err(OnlineTargetError::InvalidPolyakCoefficient { .. })
        ));
    }

    #[test]
    fn from_parts_rejects_mismatched_param_ids_and_devices() {
        let _guard = crate::sampling::tests::lock_rng();
        let device = Device::flex().autodiff();
        let online = make_mlp(&device);
        let different = make_mlp(&device);
        assert!(matches!(
            OnlineTarget::from_parts(online.clone(), different),
            Err(OnlineTargetError::ParameterMismatch)
        ));

        let other_device = Device::cpu();
        let moved_target = online.clone().to_device(&other_device);
        assert!(matches!(
            OnlineTarget::from_parts(online.clone(), moved_target),
            Err(OnlineTargetError::DeviceMismatch)
        ));

        let cloned_target = online.clone().valid();
        let pair = OnlineTarget::from_parts(online, cloned_target).unwrap();
        assert_eq!(pair.devices(), vec![device]);
    }

    #[test]
    fn polyak_update_returns_error_if_online_mut_replaced_with_different_model() {
        let _guard = crate::sampling::tests::lock_rng();
        let device = Device::flex().autodiff();
        let mut pair = OnlineTarget::new(make_mlp(&device));
        *pair.online_mut() = make_mlp(&device);
        assert!(matches!(
            pair.polyak_update(0.5),
            Err(OnlineTargetError::ParameterMismatch)
        ));
    }

    #[test]
    fn save_and_load_preserves_distinct_online_and_target_weights() {
        use crate::models::Forward;
        use burn::optim::SgdConfig;

        let _guard = crate::sampling::tests::lock_rng();
        let device = Device::flex().autodiff();
        let mut pair = OnlineTarget::new(make_mlp(&device));
        let mut optimizer = SgdConfig::new().init();
        let input = Tensor::<2>::ones([2, 4], &device);

        let loss = pair
            .online()
            .forward(input.clone())
            .unwrap()
            .square()
            .mean();
        let grads = GradientsParams::from_grads(loss.backward(), pair.online());
        pair.step_optimizer(&mut optimizer, 0.5, grads);
        pair.polyak_update(0.25).unwrap();

        let expected_online: Vec<f32> = pair
            .online()
            .forward(input.clone())
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        let expected_target: Vec<f32> = pair
            .target()
            .forward(input.clone())
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        assert_ne!(expected_online, expected_target);

        let path = std::env::temp_dir().join(format!(
            "modurl_online_target_test_{}.bpk",
            std::process::id()
        ));
        pair.save_file(&path).unwrap();

        let mut restored = OnlineTarget::new(make_mlp(&device));
        restored = restored.try_load_file(&path).unwrap();

        let actual_online: Vec<f32> = restored
            .online()
            .forward(input.clone())
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        let actual_target: Vec<f32> = restored
            .target()
            .forward(input)
            .unwrap()
            .into_data()
            .try_to_vec()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(actual_online, expected_online);
        assert_eq!(actual_target, expected_target);
    }

    #[test]
    fn replace_online_resyncs_target_and_keeps_pair_valid() {
        let _guard = crate::sampling::tests::lock_rng();
        let device = Device::flex().autodiff();
        let mut pair = OnlineTarget::new(make_mlp(&device));
        pair.replace_online(make_mlp(&device));
        assert!(pair.validate().is_ok());
        assert!(pair.polyak_update(0.5).is_ok());
    }
}
