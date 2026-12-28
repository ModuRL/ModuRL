use burn::{
    module::{Module, ModuleVisitor, Param, ParamId},
    optim::GradientsParams,
    tensor::{Bool, DType, Device, FloatDType, IntDType, Tensor},
};
use std::collections::HashSet;

/// Transfers Bool tensors of rank D, preserving shape and values with the destination's Boolean storage dtype.
/// Replay flags such as [batch_size, 1] remain Bool before and after transfer.
/// Integer transport avoids incompatible Boolean data representations between execution backends.
pub(crate) fn transfer_bool_tensor<const D: usize>(
    tensor: Tensor<D, Bool>,
    device: &Device,
) -> Tensor<D, Bool> {
    if tensor.device() == *device {
        tensor
    } else {
        tensor.int().to_device(device).bool()
    }
}

/// Clamps rank-D Float values to `[min, max]`, preserving shape, dtype, and device.
/// Splits gradients equally with each bound at equality; coincident bounds therefore retain one quarter of the input gradient.
pub(crate) fn clamp_with_boundary_gradients<const D: usize>(
    values: Tensor<D>,
    min: f64,
    max: f64,
) -> Tensor<D> {
    let at_min = values.clone().equal_elem(min);
    let lower = values
        .clone()
        .clamp_min(min)
        .mask_where(at_min, values * 0.5 + min * 0.5);
    let at_max = lower.clone().equal_elem(max);
    lower
        .clone()
        .clamp_max(max)
        .mask_where(at_max, lower * 0.5 + max * 0.5)
}

/// Invalid input to [`clip_gradients`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ClipGradientsError {
    #[error("max_norm must be finite and nonnegative")]
    InvalidMaxNorm,
}

/// Scales the model's parameter gradients in place if their global L2 norm exceeds `max_norm`.
///
/// A tuple of models shares one norm. Missing gradients are skipped, shared
/// parameters count once, and gradients outside the model are left unchanged.
///
/// Returns an error without changing any gradients if `max_norm` is negative or non-finite.
pub fn clip_gradients<M: Module>(
    model: &M,
    gradients: &mut GradientsParams,
    max_norm: f64,
) -> Result<(), ClipGradientsError> {
    if !max_norm.is_finite() || max_norm < 0.0 {
        return Err(ClipGradientsError::InvalidMaxNorm);
    }
    let mut norms = GradientNorms {
        gradients,
        visited: HashSet::new(),
        groups: Vec::new(),
    };
    model.visit(&mut norms);
    let Some(first) = norms.groups.first() else {
        return Ok(());
    };
    // If any gradient is F64, reduce on a device that already uses it.
    let reduction = norms
        .groups
        .iter()
        .map(|group| &group[0])
        .find(|norm| norm.dtype() == DType::F64)
        .unwrap_or(&first[0]);
    let device = reduction.device();
    let dtype = reduction.dtype();
    let destinations = norms
        .groups
        .iter()
        .map(|group| (group[0].device(), group[0].dtype()))
        .collect::<Vec<_>>();
    let contributions = norms
        .groups
        .into_iter()
        .map(|group| Tensor::<1>::cat(group, 0).to_device(&device).cast(dtype))
        .collect();

    let total_norm = deterministic_gradient_norm(Tensor::<1>::cat(contributions, 0));
    let scale = total_norm.ones_like();
    let clipped_scale = scale.clone() * max_norm / (total_norm.clone() + 1e-6);
    let scale = scale.mask_where(total_norm.greater_elem(max_norm), clipped_scale);
    let scales = destinations
        .iter()
        .map(|(device, dtype)| scale.clone().cast(*dtype).to_device(device))
        .collect();
    model.visit(&mut GradientScale {
        gradients,
        visited: HashSet::new(),
        scales,
    });
    Ok(())
}

/// Reduces squared norms `[parameter_count]` to a global norm `[1]` on the same device.
fn deterministic_gradient_norm(contributions: Tensor<1>) -> Tensor<1> {
    let [count] = contributions.dims();
    let contributions = contributions.abs();
    if count == 1 {
        return contributions.sqrt();
    }

    let device = contributions.device();
    let nan = contributions.clone().is_nan();
    let contributions = contributions.mask_fill(nan.clone(), 0.0);
    if !device.supports_dtype(DType::I64) || !device.supports_dtype(DType::F64) {
        return contributions
            .topk(count, 0)
            .sum()
            .sqrt()
            .mask_fill(nan.any(), f64::NAN);
    }

    let dtype = contributions.dtype();
    let contributions = contributions.cast(FloatDType::F64);
    let infinite = contributions.clone().is_inf();
    let finite = contributions.mask_fill(infinite.clone(), 0.0);
    let peak = finite.clone().max();
    let divisor = peak.clone().mask_fill(peak.clone().equal_elem(0.0), 1.0);
    // Leave enough bits for the sum of all rounded contributions to fit in 52 bits.
    let bins = 2.0f64.powi(52 - (count - 1).ilog2() as i32 - 1);
    let units = ((finite / divisor) * bins).round().cast(IntDType::I64);
    let normalized_sum = units.sum().cast(FloatDType::F64) * bins.recip();
    (normalized_sum * peak)
        .sqrt()
        .cast(dtype)
        .mask_fill(infinite.any(), f64::INFINITY)
        .mask_fill(nan.any(), f64::NAN)
}

struct GradientNorms<'a> {
    gradients: &'a GradientsParams,
    visited: HashSet<ParamId>,
    groups: Vec<Vec<Tensor<1>>>,
}

fn gradient_norm_dtype(dtype: DType) -> DType {
    if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

impl ModuleVisitor for GradientNorms<'_> {
    /// Reduces a rank-`D` gradient to a squared norm `[1]` on its device, widening half precision first.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if !self.visited.insert(param.id) {
            return;
        }
        let Some(gradient) = self.gradients.get::<D>(param.id) else {
            return;
        };
        let dtype = gradient_norm_dtype(gradient.dtype());
        let norm_sq = gradient.cast(dtype).square().sum();
        if let Some(group) = self
            .groups
            .iter_mut()
            .find(|group| group[0].dtype() == dtype && group[0].device() == norm_sq.device())
        {
            group.push(norm_sq);
        } else {
            self.groups.push(vec![norm_sq]);
        }
    }
}

struct GradientScale<'a> {
    gradients: &'a mut GradientsParams,
    visited: HashSet<ParamId>,
    scales: Vec<Tensor<1>>,
}

impl ModuleVisitor for GradientScale<'_> {
    /// Broadcasts a clipping factor `[1]` over a rank-D gradient, preserving its shape, dtype, and device.
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if !self.visited.insert(param.id) {
            return;
        }
        if let Some(gradient) = self.gradients.remove::<D>(param.id) {
            let dtype = gradient_norm_dtype(gradient.dtype());
            let Some(scale) = self
                .scales
                .iter()
                .find(|scale| scale.dtype() == dtype && scale.device() == gradient.device())
            else {
                unreachable!("each gradient device has a clipping factor");
            };
            let scale = scale.clone().cast(gradient.dtype()).reshape([1; D]);
            self.gradients.register(param.id, gradient * scale);
        }
    }
}

/// Normalizes all elements of a rank-`D` Float tensor, preserving every axis, dtype, device, and gradient path.
/// PPO inputs such as `[batch_size, 1]` or `[time, num_envs, 1]` use one mean and standard deviation across all entries.
/// Uses the sample standard deviation with denominator `max(element_count, 2) - 1` and adds `1e-8` after the square root.
pub(crate) fn normalize_tensor<const D: usize>(t: &Tensor<D>) -> Tensor<D> {
    let mean = t.clone().mean().reshape([1; D]);
    let diff = t.clone() - mean;
    let n = t.shape().num_elements().max(2) as f64;
    let std = (diff.clone().square().sum() / (n - 1.0)).sqrt();
    diff / (std + 1e-8).reshape([1; D])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    #[test]
    fn clamp_splits_boundary_gradients_and_preserves_precision() {
        let device = Device::flex().autodiff();
        for dtype in [DType::F32, DType::F64] {
            for (min, max, expected, expected_gradients) in [
                (
                    -1.0,
                    1.0,
                    [-1.0, -1.0, 0.0, 1.0, 1.0],
                    [0.0, 0.5, 1.0, 0.5, 0.0],
                ),
                (0.0, 0.0, [0.0; 5], [0.0, 0.0, 0.25, 0.0, 0.0]),
            ] {
                let input =
                    Tensor::<1>::from_data([-2.0f64, -1.0, 0.0, 1.0, 2.0], (&device, dtype))
                        .require_grad();
                let output = clamp_with_boundary_gradients(input.clone(), min, max);
                assert_eq!(output.dtype(), dtype);
                assert_eq!(output.device(), device);
                assert_eq!(output.dims(), [5]);
                assert_eq!(
                    output
                        .clone()
                        .into_data()
                        .convert::<f64>()
                        .try_to_vec::<f64>()
                        .unwrap(),
                    expected
                );
                let gradients = output.sum().backward();
                assert_eq!(
                    input
                        .grad(&gradients)
                        .unwrap()
                        .into_data()
                        .convert::<f64>()
                        .try_to_vec::<f64>()
                        .unwrap(),
                    expected_gradients
                );
            }
        }
    }

    #[test]
    fn normalization_preserves_shape_precision_and_sample_variance() {
        let device = Device::flex();
        for dtype in [DType::F32, DType::F64] {
            let input = Tensor::<2>::from_data([[1.0, 2.0], [3.0, 4.0]], (&device, dtype));
            let output = normalize_tensor(&input);
            assert_eq!(output.dims(), [2, 2]);
            assert_eq!(output.dtype(), dtype);
            assert_eq!(output.device(), device);
            let actual = output
                .cast(DType::F64)
                .into_data()
                .try_to_vec::<f64>()
                .unwrap();
            let denominator = (5.0f64 / 3.0).sqrt() + 1e-8;
            for (actual, centered) in actual.into_iter().zip([-1.5, -0.5, 0.5, 1.5]) {
                assert!((actual - centered / denominator).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn normalization_handles_singletons_constants_and_empty_tensors() {
        let device = Device::flex();
        for values in [vec![4.0f32], vec![4.0; 3], vec![]] {
            let size = values.len();
            let input = Tensor::<1>::from_data(TensorData::new(values, [size]), &device);
            let output = normalize_tensor(&input);
            assert_eq!(output.dims(), [size]);
            assert_eq!(
                output.into_data().try_to_vec::<f32>().unwrap(),
                vec![0.0; size]
            );
        }
    }

    #[test]
    fn normalization_preserves_gradients() {
        let device = Device::flex().autodiff();
        let input =
            Tensor::<1>::from_data([1.0f64, 2.0, 4.0], (&device, DType::F64)).require_grad();
        let weights = Tensor::<1>::from_data([1.0f64, 0.0, 0.0], (&device, DType::F64));
        let gradients = (normalize_tensor(&input) * weights).sum().backward();
        let actual = input
            .grad(&gradients)
            .unwrap()
            .into_data()
            .try_to_vec::<f64>()
            .unwrap();
        let step = 1e-5;
        for index in 0..3 {
            let evaluate = |offset: f64| {
                let mut values = [1.0, 2.0, 4.0];
                values[index] += offset;
                let mean = values.iter().sum::<f64>() / 3.0;
                let variance = values
                    .iter()
                    .map(|value| (value - mean).powi(2))
                    .sum::<f64>()
                    / 2.0;
                (values[0] - mean) / (variance.sqrt() + 1e-8)
            };
            let expected = (evaluate(step) - evaluate(-step)) / (2.0 * step);
            assert!((actual[index] - expected).abs() < 1e-8);
        }
    }

    #[test]
    fn gradient_clipping_rejects_invalid_limits_without_mutating_gradients() {
        let device = Device::flex().autodiff();
        let parameter = Param::from_tensor(Tensor::<1>::ones([2], &device));
        let loss = (parameter.val() * 3.0).sum();
        let mut gradients = GradientsParams::from_grads(loss.backward(), &parameter);
        let before = gradients.get::<1>(parameter.id).unwrap().into_data();

        for max_norm in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                crate::prelude::clip_gradients(&parameter, &mut gradients, max_norm),
                Err(crate::prelude::ClipGradientsError::InvalidMaxNorm)
            );
            assert_eq!(
                gradients.get::<1>(parameter.id).unwrap().into_data(),
                before
            );
        }
    }

    #[test]
    fn gradient_clipping_matches_pytorch_epsilon() {
        let device = Device::flex().autodiff();
        for dtype in [DType::F32, DType::F64] {
            let variable =
                Param::from_tensor(Tensor::<1>::from_data([3.0f64, 4.0], (&device, dtype)));
            let loss = variable.val().square().sum();
            let mut gradients = GradientsParams::from_grads(loss.backward(), &variable);
            let gradient_device = gradients.get::<1>(variable.id).unwrap().device();
            let (max_norm, tolerance) = if dtype == DType::F64 {
                (5.000_000_2, 1e-12)
            } else {
                (5.0, 1e-6)
            };
            clip_gradients(&variable, &mut gradients, max_norm).unwrap();
            let clipped = gradients.get::<1>(variable.id).unwrap();
            assert_eq!(clipped.dims(), [2]);
            assert_eq!(clipped.dtype(), dtype);
            assert_eq!(clipped.device(), gradient_device);
            let clipped = clipped
                .cast(DType::F64)
                .into_data()
                .try_to_vec::<f64>()
                .unwrap();
            let expected_scale = max_norm / (10.0 + 1e-6);
            assert!((clipped[0] - 6.0 * expected_scale).abs() < tolerance);
            assert!((clipped[1] - 8.0 * expected_scale).abs() < tolerance);
        }
    }

    #[test]
    fn gradient_clipping_accumulates_only_f64_gradients_in_f64() {
        let device = Device::flex().autodiff();
        for (dtype, expected) in [
            (DType::F32, DType::F32),
            (DType::F16, DType::F32),
            (DType::BF16, DType::F32),
            (DType::F64, DType::F64),
        ] {
            let parameter = Param::from_tensor(Tensor::<1>::ones([1], (&device, dtype)));
            let mut gradients = GradientsParams::new();
            gradients.register(parameter.id, parameter.val());
            let mut norms = GradientNorms {
                gradients: &gradients,
                visited: HashSet::new(),
                groups: Vec::new(),
            };
            parameter.visit(&mut norms);
            assert_eq!(norms.groups[0][0].dtype(), expected, "{dtype:?}");
        }
    }

    #[test]
    fn gradient_clipping_shares_norm_across_dtypes_and_devices() {
        let flex = Device::flex().autodiff();
        let low = Param::from_tensor(Tensor::<1>::full([1], 3.0, (&flex, DType::F32)));
        let high = Param::from_tensor(Tensor::<1>::full([1], 4.0, (&flex, DType::F64)));
        let other = Param::from_tensor(Tensor::<1>::full(
            [1],
            12.0,
            (&Device::cpu().autodiff(), DType::F32),
        ));
        let mut gradients = GradientsParams::new();
        gradients.register(low.id, low.val());
        gradients.register(high.id, high.val());
        gradients.register(other.id, other.val());

        clip_gradients(
            &(other.clone(), low.clone(), high.clone()),
            &mut gradients,
            6.5,
        )
        .unwrap();

        let scale = 6.5 / (13.0 + 1e-6);
        for (parameter, original) in [(low, 3.0), (high, 4.0), (other, 12.0)] {
            let gradient = gradients.get::<1>(parameter.id).unwrap();
            assert_eq!(gradient.dtype(), parameter.val().dtype());
            assert_eq!(gradient.device(), parameter.val().device());
            let tolerance = if gradient.dtype() == DType::F64 {
                1e-12
            } else {
                1e-6
            };
            assert!((gradient.into_scalar::<f64>() - original * scale).abs() < tolerance);
        }
    }

    #[test]
    fn gradient_clipping_preserves_f16_norm_range() {
        let device = Device::flex().autodiff();
        let cases = [(2.0f32.powi(-14), 0.0), (512.0, 64.0)];
        let clipped = cases.map(|(value, max_norm)| {
            let parameter = Param::from_tensor(Tensor::<1>::ones([1], (&device, DType::F16)));
            let loss = (parameter.val() * value).sum();
            let mut gradients = GradientsParams::from_grads(loss.backward(), &parameter);
            let before = gradients.get::<1>(parameter.id).unwrap();
            assert_eq!(before.dtype(), DType::F16);
            assert_eq!(before.cast(DType::F32).into_scalar::<f32>(), value);
            clip_gradients(&parameter, &mut gradients, max_norm).unwrap();
            let after = gradients.get::<1>(parameter.id).unwrap();
            assert_eq!(after.dtype(), DType::F16);
            after.cast(DType::F32).into_scalar::<f32>()
        });
        assert_eq!(clipped, [0.0, 64.0]);
    }

    #[test]
    fn gradient_clipping_preserves_gradients_at_or_below_the_limit() {
        let device = Device::flex().autodiff();
        for dtype in [DType::F32, DType::F64] {
            for coefficients in [[0.0f64, 0.0], [1.0, 2.0], [3.0, 4.0]] {
                let parameter = Param::from_tensor(Tensor::<1>::ones([2], (&device, dtype)));
                let loss =
                    (parameter.val() * Tensor::from_data(coefficients, (&device, dtype))).sum();
                let mut gradients = GradientsParams::from_grads(loss.backward(), &parameter);
                let before = gradients.get::<1>(parameter.id).unwrap().into_data();

                clip_gradients(&parameter, &mut gradients, 5.0).unwrap();

                assert_eq!(
                    gradients.get::<1>(parameter.id).unwrap().into_data(),
                    before
                );
            }
        }
    }

    #[test]
    fn gradient_clipping_ignores_detached_operand_gradients() {
        let device = Device::flex().autodiff();
        let parameter = Param::from_tensor(Tensor::<1>::from_data([1000.0f32, 1000.0], &device));
        let operand = Tensor::<1>::ones([2], &device).require_grad().detach();
        let loss = (parameter.val() * operand).sum();
        let mut gradients = GradientsParams::from_grads(loss.backward(), &parameter);
        clip_gradients(&parameter, &mut gradients, 1.0).unwrap();
        let clipped = gradients
            .get::<1>(parameter.id)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let expected_norm = 2.0f32.sqrt();
        let expected_scale = 1.0 / (expected_norm + 1e-6);

        assert!((clipped[0] - expected_scale).abs() < 1e-6);
        assert!((clipped[1] - expected_scale).abs() < 1e-6);
    }

    #[test]
    fn gradient_clipping_uses_one_norm_for_multiple_models_and_shared_parameters() {
        let device = Device::flex().autodiff();
        let first = Param::from_tensor(Tensor::<1>::ones([1], &device));
        let second = Param::from_tensor(Tensor::<2>::ones([1, 1], &device));
        let models = (first.clone(), second.clone(), first.clone());
        let loss = first.val().sum() * 3.0 + second.val().sum() * 4.0;
        let mut gradients = GradientsParams::from_grads(loss.backward(), &models);
        clip_gradients(&models, &mut gradients, 4.0).unwrap();
        let scale = 4.0 / (5.0 + 1e-6);
        assert!(
            (gradients.get::<1>(first.id).unwrap().into_scalar::<f64>() - 3.0 * scale).abs() < 1e-6
        );
        assert!(
            (gradients.get::<2>(second.id).unwrap().into_scalar::<f64>() - 4.0 * scale).abs()
                < 1e-6
        );
    }

    #[test]
    fn deterministic_gradient_norm_handles_scaling_and_nonfinite_values() {
        let device = Device::flex();
        let norm = |values: [f64; 3]| {
            deterministic_gradient_norm(Tensor::from_data(values, (&device, DType::F64)))
                .into_scalar::<f64>()
        };
        assert_eq!(norm([9.0, 16.0, 0.0]).to_bits(), 5.0f64.to_bits());
        assert_eq!(norm([-0.0, 0.0, -0.0]).to_bits(), 0.0f64.to_bits());
        let smallest = f64::from_bits(1);
        assert_eq!(
            norm([smallest, 0.0, smallest]).to_bits(),
            (2.0 * smallest).sqrt().to_bits()
        );
        assert_eq!(norm([f64::INFINITY, 1.0, 0.0]), f64::INFINITY);
        assert!(norm([f64::INFINITY, f64::NAN, 0.0]).is_nan());
    }

    #[test]
    fn gradient_clipping_is_deterministic_across_traversal_order_and_parameter_ids() {
        let device = Device::flex().autodiff();
        let mut coefficients = vec![1e8f64];
        coefficients.extend([1.0; 32]);

        // A large contribution followed by small ones loses precision unless accumulation order is fixed.
        let forward_sum = coefficients.iter().map(|value| value * value).sum::<f64>();
        let reverse_sum = coefficients
            .iter()
            .rev()
            .map(|value| value * value)
            .sum::<f64>();
        assert_ne!(forward_sum.to_bits(), reverse_sum.to_bits());

        let evaluate = |order: usize| {
            let parameters = coefficients
                .iter()
                .map(|_| Param::from_tensor(Tensor::<1>::ones([1], (&device, DType::F64))))
                .collect::<Vec<_>>();
            let loss = parameters.iter().zip(&coefficients).fold(
                Tensor::<1>::zeros([1], (&device, DType::F64)),
                |sum, (parameter, coefficient)| sum + parameter.val().sum() * *coefficient,
            );
            let mut models = parameters.clone();
            match order {
                0 => {}
                1 => models.reverse(),
                2 => models.rotate_left(9),
                3 => models.extend(parameters.iter().rev().cloned()),
                _ => unreachable!(),
            }
            let mut gradients = GradientsParams::from_grads(loss.backward(), &models);
            clip_gradients(&models, &mut gradients, 0.5).unwrap();
            parameters
                .iter()
                .map(|parameter| {
                    gradients
                        .get::<1>(parameter.id)
                        .unwrap()
                        .into_scalar::<f64>()
                        .to_bits()
                })
                .collect::<Vec<_>>()
        };

        let expected = evaluate(0);
        for _ in 0..3 {
            for order in 0..4 {
                assert_eq!(evaluate(order), expected);
            }
        }
    }

    #[test]
    fn gradient_clipping_skips_missing_gradients_and_leaves_other_parameters_unchanged() {
        let device = Device::flex().autodiff();
        let selected = Param::from_tensor(Tensor::<1>::ones([1], &device));
        let unused = Param::from_tensor(Tensor::<1>::ones([1], &device));
        let other = Param::from_tensor(Tensor::<1>::ones([1], &device));
        let loss = selected.val().sum() * 3.0 + other.val().sum() * 100.0;
        let mut gradients = GradientsParams::from_grads(
            loss.backward(),
            &(selected.clone(), unused.clone(), other.clone()),
        );
        clip_gradients(&(selected.clone(), unused.clone()), &mut gradients, 2.0).unwrap();
        assert!(gradients.get::<1>(unused.id).is_none());
        assert_eq!(
            gradients.get::<1>(other.id).unwrap().into_scalar::<f32>(),
            100.0
        );
        clip_gradients(&unused, &mut gradients, 2.0).unwrap();
        let before = gradients.get::<1>(selected.id).unwrap().into_data();
        clip_gradients(&selected, &mut gradients, 10.0).unwrap();
        assert_eq!(gradients.get::<1>(selected.id).unwrap().into_data(), before);
    }
}
