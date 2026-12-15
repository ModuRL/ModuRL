use crate::observation_batch::{LegalActionMaskedObservation, ObservationBatch};
use crate::tensor_rank::{PrevRank, TensorBatchTypes};
use burn::tensor::{Bool, DType, Device, Distribution, Float, Int, Tensor};

/// Shape of one environment value, excluding the batch axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Shape {
    Leaf(Vec<usize>),
    Tuple(Vec<Shape>),
}

impl Shape {
    /// Returns tensor axes for a leaf.
    pub fn as_leaf(&self) -> Option<&[usize]> {
        match self {
            Self::Leaf(axes) => Some(axes),
            Self::Tuple(_) => None,
        }
    }

    /// Returns child shapes for a tuple.
    pub fn as_tuple(&self) -> Option<&[Shape]> {
        match self {
            Self::Leaf(_) => None,
            Self::Tuple(shapes) => Some(shapes),
        }
    }
}

/// Checks which observation batches belong to an environment's observation space.
/// Single environments use [`ObservationBatch::Item`]; batched environments use [`Self::Batch`].
pub trait ObservationSpace {
    type Batch: ObservationBatch;

    /// Checks observations matching `self.shape()` against the shape and bounds.
    fn contains(&self, values: &Self::Batch) -> bool;

    /// Returns the shape of one environment value, excluding the batch axis.
    fn shape(&self) -> Shape;
}

macro_rules! impl_tuple_observation_space {
    ($head_ty:ident : $head_idx:tt, $($tail_ty:ident : $tail_idx:tt),+ $(,)?) => {
        impl<$head_ty, $($tail_ty),+> ObservationSpace for ($head_ty, $($tail_ty),+)
        where
            $head_ty: ObservationSpace,
            $($tail_ty: ObservationSpace),+
        {
            type Batch = ($head_ty::Batch, $($tail_ty::Batch),+);

            fn contains(&self, values: &Self::Batch) -> bool {
                let batch_size = values.$head_idx.batch_size();
                let device = values.$head_idx.device();
                if !values.is_on_device(&device) {
                    return false;
                }
                $(
                    if values.$tail_idx.batch_size() != batch_size {
                        return false;
                    }
                )+
                self.$head_idx.contains(&values.$head_idx)
                    $(&& self.$tail_idx.contains(&values.$tail_idx))+
            }

            fn shape(&self) -> Shape {
                Shape::Tuple(vec![
                    self.$head_idx.shape(),
                    $(self.$tail_idx.shape()),+
                ])
            }
        }
    };
}

impl_tuple_observation_space!(S0: 0, S1: 1);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2, S3: 3);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2, S3: 3, S4: 4);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2, S3: 3, S4: 4, S5: 5);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2, S3: 3, S4: 4, S5: 5, S6: 6);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2, S3: 3, S4: 4, S5: 5, S6: 6, S7: 7);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2, S3: 3, S4: 4, S5: 5, S6: 6, S7: 7, S8: 8);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2, S3: 3, S4: 4, S5: 5, S6: 6, S7: 7, S8: 8, S9: 9);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2, S3: 3, S4: 4, S5: 5, S6: 6, S7: 7, S8: 8, S9: 9, S10: 10);
impl_tuple_observation_space!(S0: 0, S1: 1, S2: 2, S3: 3, S4: 4, S5: 5, S6: 6, S7: 7, S8: 8, S9: 9, S10: 10, S11: 11);

/// Observation space pairing an inner observation space `S` with a `[action_count]` Bool legal-action mask.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LegalActionMaskedObservationSpace<S> {
    observation_space: S,
    action_count: usize,
}

impl<S> LegalActionMaskedObservationSpace<S> {
    pub fn new(observation_space: S, action_count: usize) -> Self {
        Self {
            observation_space,
            action_count,
        }
    }

    pub fn observation_space(&self) -> &S {
        &self.observation_space
    }

    pub fn action_count(&self) -> usize {
        self.action_count
    }
}

impl<S: ObservationSpace> ObservationSpace for LegalActionMaskedObservationSpace<S> {
    type Batch = LegalActionMaskedObservation<S::Batch>;

    fn contains(&self, values: &Self::Batch) -> bool {
        let batch_size = values.observation.batch_size();
        let device = values.observation.device();
        values.is_on_device(&device)
            && values.legal_action_mask.dims() == [batch_size, self.action_count]
            && self.observation_space.contains(&values.observation)
    }

    fn shape(&self) -> Shape {
        Shape::Tuple(vec![
            self.observation_space.shape(),
            Shape::Leaf(vec![self.action_count]),
        ])
    }
}

/// Checks valid environment actions and supplies random action batches.
/// A single environment uses a batch of one.
/// The associated action tensor omits the batch axis and preserves the tensor kind.
///
/// An action type with the batch rank is rejected:
///
/// ```compile_fail
/// use burn::tensor::{Int, Tensor};
/// use modurl::spaces::{ActionSpace, BoxSpace, Discrete};
///
/// fn invalid_rank<S: ActionSpace<2, Kind = Int, Item = Tensor<2, Int>>>() {}
/// invalid_rank::<Discrete>();
/// ```
///
/// An action type with a different tensor kind is rejected:
///
/// ```compile_fail
/// use burn::tensor::{Float, Int, Tensor};
/// use modurl::spaces::{ActionSpace, BoxSpace, Discrete};
///
/// fn invalid_kind<S: ActionSpace<2, Kind = Float, Item = Tensor<1, Int>>>() {}
/// invalid_kind::<BoxSpace<2>>();
/// ```
pub trait ActionSpace<const A: usize>:
    TensorBatchTypes<Batch = Tensor<A, <Self as TensorBatchTypes>::Kind>>
{
    type Error;

    /// Checks actions `[batch, ...self.shape()]` against the shape and bounds.
    fn contains(&self, values: &Self::Batch) -> bool;

    /// Returns the shape of one environment action, excluding the batch axis.
    fn shape(&self) -> Shape;

    /// Samples actions `[batch_size, ...self.shape()]` using the device RNG.
    fn sample_batch(&self, batch_size: usize, device: &Device) -> Result<Self::Batch, Self::Error>;
}

/// Converts original policy samples of rank `L` into environment actions of rank `A`.
pub trait ActionMap<const L: usize, const A: usize>: ActionSpace<A> {
    /// Returns the shape of one policy sample, excluding the batch axis.
    fn policy_shape(&self) -> Vec<usize>;
    /// Converts policy samples `[batch, ...self.policy_shape()]` of rank `L`
    /// into environment actions `[batch, ...self.shape()]` of rank `A`.
    /// Continuous actions are clamped; callers retain original samples separately
    /// for probability calculations.
    fn tensor_from_neurons(&self, neurons: Tensor<L>) -> Result<Self::Batch, Self::Error>;
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceError {
    #[error("discrete spaces require 1..=2^24 categories, got {0}")]
    InvalidCategoryCount(usize),
    #[error("invalid policy output shape: expected {expected:?}, got {actual:?}")]
    InvalidPolicyShape {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("discrete action mask has {actual} columns, expected {expected}")]
    MaskWidthMismatch { expected: usize, actual: usize },
    #[error("discrete action mask row {row} has no legal actions")]
    EmptyLegalActionMask { row: usize },
}

/// Integer actions in `0..possible_values` with rank-2 category logits.
#[derive(Clone)]
pub struct Discrete {
    possible_values: usize,
}

impl Discrete {
    /// Checks that indices have shape `[batch, 1]` and are in `0..possible_values`.
    pub fn contains(&self, values: &Tensor<2, Int>) -> bool {
        values.dims()[1] == 1
            && values
                .clone()
                .greater_equal_scalar(0)
                .bool_and(values.clone().lower_elem(self.possible_values as i64))
                .all()
                .into_scalar::<bool>()
    }

    /// Returns the scalar item shape `[1]`, excluding the batch axis.
    pub fn shape(&self) -> Shape {
        Shape::Leaf(vec![1])
    }

    /// Samples U32 actions `[batch_size, 1]` uniformly among `true` columns in a Bool mask `[batch_size, n]`.
    /// Rows with no legal column sample uniformly over all actions.
    pub fn sample_batch_masked(
        &self,
        mask: &Tensor<2, Bool>,
    ) -> Result<Tensor<2, Int>, SpaceError> {
        let [_, width] = mask.dims();
        if width != self.possible_values {
            return Err(SpaceError::MaskWidthMismatch {
                expected: self.possible_values,
                actual: width,
            });
        }
        let float_mask = mask.clone().float();
        let noise = float_mask.random_like(Distribution::Uniform(0.0, 1.0));
        Ok(noise.add(float_mask).argmax(1).cast(DType::U32))
    }
}

impl TensorBatchTypes for Discrete {
    type Kind = Int;
    type Item = Tensor<1, Int>;
    type Batch = Tensor<2, Int>;
}

impl ObservationSpace for Discrete {
    type Batch = Tensor<2, Int>;

    /// Checks integer indices shaped `[batch_size, 1]` without changing the input.
    fn contains(&self, values: &Tensor<2, Int>) -> bool {
        self.contains(values)
    }

    fn shape(&self) -> Shape {
        self.shape()
    }
}

impl ActionSpace<2> for Discrete {
    type Error = SpaceError;

    /// Checks integer indices shaped `[batch_size, 1]` without changing the input.
    fn contains(&self, values: &Tensor<2, Int>) -> bool {
        self.contains(values)
    }

    fn shape(&self) -> Shape {
        self.shape()
    }

    /// Samples integer action indices shaped `[batch_size, 1]`.
    fn sample_batch(
        &self,
        batch_size: usize,
        device: &Device,
    ) -> Result<Tensor<2, Int>, Self::Error> {
        Ok(Tensor::random(
            [batch_size, 1],
            Distribution::Uniform(0.0, self.possible_values as f64),
            (device, DType::I32),
        ))
    }
}

impl ActionMap<2, 2> for Discrete {
    /// Returns `[action_count]`, including `[1]` for a one-action space.
    fn policy_shape(&self) -> Vec<usize> {
        vec![self.possible_values]
    }

    /// Converts `[batch_size, action_count]` logits to `[batch_size, 1]` indices.
    fn tensor_from_neurons(&self, neurons: Tensor<2>) -> Result<Tensor<2, Int>, Self::Error> {
        let [batch_size, categories] = neurons.dims();
        if categories != self.possible_values {
            return Err(SpaceError::InvalidPolicyShape {
                expected: vec![batch_size, self.possible_values],
                actual: neurons.dims().to_vec(),
            });
        }
        Ok(neurons.argmax(1))
    }
}

impl Discrete {
    /// Creates a space with `possible_values` actions, which must be in `1..=2^24`.
    pub fn new(possible_values: usize) -> Result<Self, SpaceError> {
        if possible_values == 0 || possible_values > (1 << 24) {
            return Err(SpaceError::InvalidCategoryCount(possible_values));
        }
        Ok(Self { possible_values })
    }
    pub fn get_possible_values(&self) -> usize {
        self.possible_values
    }
}

/// Inclusive component bounds for rank-`R` continuous batches. Bounds have a
/// leading batch axis of length one: vector bounds are `[1, features]`, and image
/// bounds are `[1, channels, height, width]`.
#[derive(Clone)]
pub struct BoxSpace<const R: usize = 2> {
    low: Tensor<R>,
    high: Tensor<R>,
}

impl<const R: usize> BoxSpace<R> {
    /// Returns true when every value has the expected action/observation shape
    /// and lies within bounds. Inputs are `[batch, ...self.shape()]`.
    pub fn contains(&self, values: &Tensor<R>) -> bool {
        if values.dims()[1..] != self.low.dims()[1..] {
            return false;
        }
        let dtype = if values.dtype() == DType::F64 || self.low.dtype() == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        let device = values.device();
        let low = self.low.clone().to_device(&device).cast(dtype);
        let high = self.high.clone().to_device(&device).cast(dtype);
        let values = values.clone().cast(dtype);
        values
            .clone()
            .greater_equal(low)
            .bool_and(values.lower_equal(high))
            .all()
            .into_scalar::<bool>()
    }

    /// Returns the action/observation shape, excluding the leading batch axis.
    pub fn shape(&self) -> Shape {
        Shape::Leaf(self.low.dims()[1..].to_vec())
    }
}

impl<const R: usize> TensorBatchTypes for BoxSpace<R>
where
    Tensor<R>: PrevRank,
{
    type Kind = Float;
    type Item = <Tensor<R> as PrevRank>::Prev;
    type Batch = Tensor<R>;
}

impl<const R: usize> ObservationSpace for BoxSpace<R>
where
    Tensor<R>: ObservationBatch,
{
    type Batch = Tensor<R>;

    /// Checks rank-R values `[batch_size, ...self.shape()]` without changing the input.
    fn contains(&self, values: &Tensor<R>) -> bool {
        self.contains(values)
    }

    fn shape(&self) -> Shape {
        self.shape()
    }
}

impl<const R: usize> ActionSpace<R> for BoxSpace<R>
where
    Tensor<R>: PrevRank,
{
    type Error = SpaceError;

    /// Checks rank-R values `[batch_size, ...self.shape()]` without changing the input.
    fn contains(&self, values: &Tensor<R>) -> bool {
        self.contains(values)
    }

    fn shape(&self) -> Shape {
        self.shape()
    }

    /// Samples `[batch_size, ...self.shape()]` in the bounds' dtype.
    /// Infinite endpoints use finite substitutes of half the dtype's maximum.
    fn sample_batch(&self, batch_size: usize, device: &Device) -> Result<Tensor<R>, Self::Error> {
        let dtype = self.low.dtype();
        let prepare = |bounds: &Tensor<R>| {
            let bounds = bounds.clone().to_device(device);
            let positive = bounds.clone().equal_elem(f64::INFINITY);
            let negative = bounds.clone().equal_elem(f64::NEG_INFINITY);
            let limit = finite_limit(dtype);
            bounds
                .mask_fill(positive, limit)
                .mask_fill(negative, -limit)
        };
        let low = prepare(&self.low);
        let high = prepare(&self.high);
        let mut shape = self.low.dims();
        shape[0] = batch_size;
        let random = Tensor::<R>::random(shape, Distribution::Uniform(0.0, 1.0), (device, dtype));
        // A weighted average of the bounds avoids overflowing high - low.
        let samples: Tensor<R> = low.clone() * (1.0 - random.clone()) + high.clone() * random;
        Ok(samples.max_pair(low).min_pair(high))
    }
}

impl<const R: usize> ActionMap<R, R> for BoxSpace<R>
where
    Tensor<R>: PrevRank,
{
    fn policy_shape(&self) -> Vec<usize> {
        self.low.dims()[1..].to_vec()
    }

    /// Clips `[batch_size, ...self.shape()]` in the policy output's dtype.
    fn tensor_from_neurons(&self, neurons: Tensor<R>) -> Result<Tensor<R>, Self::Error> {
        let actual = neurons.dims();
        if actual[1..] != self.low.dims()[1..] {
            let mut expected = vec![actual[0]];
            expected.extend_from_slice(&self.low.dims()[1..]);
            return Err(SpaceError::InvalidPolicyShape {
                expected,
                actual: actual.to_vec(),
            });
        }
        let device = neurons.device();
        let low = self.low.clone().to_device(&device).cast(neurons.dtype());
        let high = self.high.clone().to_device(&device).cast(neurons.dtype());
        Ok(neurons.max_pair(low).min_pair(high))
    }
}

impl<const R: usize> BoxSpace<R> {
    /// Creates bounds `low` and `high`, both rank `R` and shaped
    /// `[1, ...action_shape]`, with matching dtypes and devices.
    pub fn new(low: Tensor<R>, high: Tensor<R>) -> Self {
        const {
            assert!(R >= 2, "box bounds require batch and item axes");
        }
        assert_eq!(
            low.dims()[0],
            1,
            "box bounds require a singleton batch axis"
        );
        assert_eq!(
            low.dims(),
            high.dims(),
            "box bounds must have matching shapes"
        );
        assert_eq!(
            low.dtype(),
            high.dtype(),
            "box bounds must have matching dtypes"
        );
        assert_eq!(
            low.device(),
            high.device(),
            "box bounds must share a device"
        );
        Self { low, high }
    }

    /// Creates `f32` bounds of the requested shape.
    pub fn new_with_universal_bounds(
        shape: [usize; R],
        low: f32,
        high: f32,
        device: &Device,
    ) -> Self {
        Self::new(
            Tensor::full(shape, low, (device, DType::F32)),
            Tensor::full(shape, high, (device, DType::F32)),
        )
    }

    pub fn new_unbounded(shape: [usize; R], device: &Device) -> Self {
        Self::new_with_universal_bounds(shape, f32::NEG_INFINITY, f32::INFINITY, device)
    }
}

fn finite_limit(dtype: DType) -> f64 {
    match dtype {
        DType::F64 => f64::MAX / 2.0,
        DType::F16 => 65_504.0 / 2.0,
        DType::BF16 => 3.389_531_389_251_535_5e38 / 2.0,
        _ => f64::from(f32::MAX / 2.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::tests::RNG_LOCK;
    use burn::tensor::TensorData;

    #[test]
    fn shape_tree_preserves_structure_and_leaf_axes() {
        assert_eq!(Shape::Leaf(vec![2, 3]).as_leaf(), Some([2, 3].as_slice()));
        assert_eq!(Shape::Leaf(vec![]).as_leaf(), Some([].as_slice()));
        assert_eq!(Shape::Leaf(vec![2, 3]).as_tuple(), None);
        assert_eq!(Shape::Tuple(vec![]).as_tuple(), Some([].as_slice()));
        let tree = Shape::Tuple(vec![Shape::Leaf(vec![2]), Shape::Tuple(vec![])]);
        assert_eq!(tree.as_leaf(), None);
        assert_eq!(
            tree.as_tuple(),
            Some([Shape::Leaf(vec![2]), Shape::Tuple(vec![])].as_slice())
        );
        assert_eq!(tree, tree.clone());
        assert_ne!(tree, Shape::Tuple(vec![Shape::Leaf(vec![2])]));
        assert_ne!(Shape::Leaf(vec![]), Shape::Tuple(vec![]));
    }

    #[test]
    fn discrete_samples_indices_and_decodes_logits() {
        let _guard = RNG_LOCK.lock().unwrap();
        let device = Device::flex();
        let space = Discrete::new(3).unwrap();
        let actions = space.sample_batch(128, &device).unwrap();
        assert_eq!(actions.dims(), [128, 1]);
        assert_eq!(actions.dtype(), DType::I32);
        assert!(
            actions
                .into_data()
                .try_to_vec::<i32>()
                .unwrap()
                .iter()
                .all(|&value| (0..3).contains(&value))
        );
        let neurons = Tensor::from_floats([[1.0, 3.0, 2.0], [5.0, 0.0, 1.0]], &device);
        assert_eq!(
            space
                .tensor_from_neurons(neurons)
                .unwrap()
                .into_data()
                .try_to_vec::<i32>()
                .unwrap(),
            vec![1, 0]
        );
        assert!(space.contains(&Tensor::from_data([[2i32]], &device)));
        assert!(!space.contains(&Tensor::from_data([[-1i32]], &device)));
        assert!(!space.contains(&Tensor::from_data([[3i32]], &device)));
        assert!(space.contains(&Tensor::from_data([[0i32], [1]], &device)));
        assert!(!space.contains(&Tensor::from_data([[0i32], [3]], &device)));
        assert!(!space.contains(&Tensor::from_data([[0i32, 1]], &device)));
        assert!(matches!(
            Discrete::new(0),
            Err(SpaceError::InvalidCategoryCount(0))
        ));
        assert!(matches!(
            Discrete::new((1 << 24) + 1),
            Err(SpaceError::InvalidCategoryCount(16_777_217))
        ));
        assert!(Discrete::new(1 << 24).is_ok());
        assert!(
            space
                .tensor_from_neurons(Tensor::zeros([1, 2], &device))
                .is_err()
        );
        let single = Discrete::new(1).unwrap();
        assert_eq!(single.shape().as_leaf().unwrap(), vec![1]);
        assert_eq!(single.policy_shape(), vec![1]);
        assert_eq!(
            single
                .tensor_from_neurons(Tensor::from_floats([[5.0], [-2.0]], &device))
                .unwrap()
                .into_data()
                .try_to_vec::<i32>()
                .unwrap(),
            vec![0, 0]
        );
    }

    #[test]
    fn discrete_masked_batch_sampling_respects_legal_actions_and_falls_back() {
        let _guard = RNG_LOCK.lock().unwrap();
        let device = Device::flex();
        device.seed(7);
        let space = Discrete::new(4).unwrap();
        let mut mask_values = Vec::with_capacity(200 * 8);
        for _ in 0..200 {
            mask_values.extend([false, true, false, true]);
            mask_values.extend([true, false, false, false]);
        }
        let mask = Tensor::<2, Bool>::from_data(TensorData::new(mask_values, [400, 4]), &device);
        let actions = space
            .sample_batch_masked(&mask)
            .unwrap()
            .into_data()
            .try_to_vec::<u32>()
            .unwrap();
        for rows in actions.as_chunks::<2>().0 {
            assert!([1, 3].contains(&rows[0]));
            assert_eq!(rows[1], 0);
        }

        device.seed(11);
        let all_illegal =
            Tensor::<2, Bool>::from_data(TensorData::new(vec![false; 800], [200, 4]), &device);
        let actions = space
            .sample_batch_masked(&all_illegal)
            .unwrap()
            .into_data()
            .try_to_vec::<u32>()
            .unwrap();
        assert!(actions.iter().all(|&action| action < 4));
        let mut distinct_actions = actions;
        distinct_actions.sort_unstable();
        distinct_actions.dedup();
        assert!(distinct_actions.len() >= 2);
    }

    #[test]
    fn discrete_masked_batch_sampling_rejects_wrong_mask_width() {
        let device = Device::flex();
        let space = Discrete::new(4).unwrap();
        assert!(matches!(
            space.sample_batch_masked(&Tensor::<2, Bool>::from_data(
                TensorData::new(vec![false; 6], [2, 3]),
                &device,
            )),
            Err(SpaceError::MaskWidthMismatch {
                expected: 4,
                actual: 3
            })
        ));
    }

    #[test]
    fn box_sampling_preserves_bounds_ranks_and_dtypes() {
        let _guard = RNG_LOCK.lock().unwrap();
        let device = Device::flex();
        for dtype in [DType::F32, DType::F64] {
            let low = Tensor::<3>::from_data([[[-2.0f64, 3.0], [7.0, -1.0]]], &device).cast(dtype);
            let high = Tensor::<3>::from_data([[[2.0f64, 3.0], [8.0, 0.0]]], &device).cast(dtype);
            let space = BoxSpace::<3>::new(low, high);
            let samples = space.sample_batch(32, &device).unwrap();
            assert_eq!(samples.dims(), [32, 2, 2]);
            assert_eq!(samples.dtype(), dtype);
            for row in 0..32 {
                assert!(space.contains(&samples.clone().slice([row..row + 1, 0..2, 0..2])));
            }
            assert!(space.contains(&samples));
            assert_eq!(space.shape().as_leaf().unwrap(), vec![2, 2]);
            let unbounded = BoxSpace::<2>::new(
                Tensor::<2>::from_data([[f64::NEG_INFINITY]], &device).cast(dtype),
                Tensor::<2>::from_data([[f64::INFINITY]], &device).cast(dtype),
            );
            assert!(
                unbounded
                    .sample_batch(32, &device)
                    .unwrap()
                    .cast(DType::F64)
                    .into_data()
                    .try_to_vec::<f64>()
                    .unwrap()
                    .iter()
                    .all(|value| value.is_finite())
            );
        }
    }

    #[test]
    fn box_clamps_in_policy_dtype_and_checks_shape() {
        let device = Device::flex();
        let space = BoxSpace::<2>::new_with_universal_bounds([1, 3], -1.0, 1.0, &device);
        for dtype in [DType::F32, DType::F64] {
            let neurons =
                Tensor::from_floats([[-2.0, -0.5, 0.25], [0.75, 1.5, 3.0]], &device).cast(dtype);
            let actions = space.tensor_from_neurons(neurons).unwrap();
            assert_eq!(actions.dims(), [2, 3]);
            assert_eq!(actions.dtype(), dtype);
            assert_eq!(
                actions
                    .cast(DType::F64)
                    .into_data()
                    .try_to_vec::<f64>()
                    .unwrap(),
                vec![-1.0, -0.5, 0.25, 0.75, 1.0, 1.0]
            );
        }
        assert!(
            space
                .tensor_from_neurons(Tensor::zeros([2, 1], &device))
                .is_err()
        );
    }

    #[test]
    fn box_membership_preserves_f64_precision_and_rejects_nan() {
        let device = Device::flex();
        let space = BoxSpace::<2>::new(
            Tensor::from_data([[0.0f64]], (&device, DType::F64)),
            Tensor::from_data([[1.0f64]], (&device, DType::F64)),
        );
        assert!(space.contains(&Tensor::from_data([[1.0f64]], (&device, DType::F64))));
        assert!(!space.contains(&Tensor::from_data(
            [[1.0f64 + 1e-12]],
            (&device, DType::F64)
        )));
        assert!(!space.contains(&Tensor::from_data([[f64::NAN]], (&device, DType::F64))));
        assert!(!space.contains(&Tensor::from_data([[0.0f64, 0.0]], &device)));
        assert!(!space.contains(&Tensor::from_data(
            [[0.0f64], [1.0 + 1e-12]],
            (&device, DType::F64)
        )));
    }

    #[test]
    fn box_sampling_and_clipping_work_through_a_trait_object() {
        let _guard = RNG_LOCK.lock().unwrap();
        let device = Device::flex();
        let space: Box<
            dyn ActionMap<
                    2,
                    2,
                    Error = SpaceError,
                    Kind = Float,
                    Item = Tensor<1>,
                    Batch = Tensor<2>,
                >,
        > = Box::new(BoxSpace::<2>::new_with_universal_bounds(
            [1, 2],
            -1.0,
            1.0,
            &device,
        ));
        assert_eq!(space.sample_batch(4, &device).unwrap().dims(), [4, 2]);
        let actions = space
            .tensor_from_neurons(Tensor::from_floats([[-2.0, 2.0]], &device))
            .unwrap();
        assert_eq!(
            actions.into_data().try_to_vec::<f32>().unwrap(),
            vec![-1.0, 1.0]
        );
    }

    #[test]
    fn reseeding_reproduces_space_samples() {
        let _guard = RNG_LOCK.lock().unwrap();
        let device = Device::flex();
        let space = BoxSpace::<2>::new_unbounded([1, 3], &device);
        let discrete = Discrete::new(5).unwrap();
        let draw = || {
            device.seed(123);
            let continuous = space.sample_batch(16, &device).unwrap().into_data();
            let categorical = discrete.sample_batch(16, &device).unwrap().into_data();
            (continuous, categorical)
        };
        assert_eq!(draw(), draw());
    }

    #[test]
    fn empty_batches_preserve_rank() {
        let _guard = RNG_LOCK.lock().unwrap();
        let device = Device::flex();
        assert_eq!(
            Discrete::new(3)
                .unwrap()
                .sample_batch(0, &device)
                .unwrap()
                .dims(),
            [0, 1]
        );
        let space = BoxSpace::<2>::new_with_universal_bounds([1, 3], -1.0, 1.0, &device);
        assert_eq!(space.sample_batch(0, &device).unwrap().dims(), [0, 3]);
    }

    #[test]
    fn observation_and_action_roles_use_independent_ranks() {
        let _guard = RNG_LOCK.lock().unwrap();
        let device = Device::flex();
        let observations: Box<dyn ObservationSpace<Batch = Tensor<4>>> = Box::new(
            BoxSpace::<4>::new_with_universal_bounds([1, 2, 3, 4], 0.0, 255.0, &device),
        );
        let actions: Box<
            dyn ActionSpace<
                    2,
                    Kind = Int,
                    Error = SpaceError,
                    Item = Tensor<1, Int>,
                    Batch = Tensor<2, Int>,
                >,
        > = Box::new(Discrete::new(3).unwrap());
        assert_eq!(observations.shape().as_leaf().unwrap(), vec![2, 3, 4]);
        assert!(observations.contains(&Tensor::zeros([5, 2, 3, 4], &device)));
        assert!(!observations.contains(&Tensor::zeros([5, 2, 4, 3], &device)));
        assert!(!observations.contains(&Tensor::full([5, 2, 3, 4], 256.0, &device)));
        assert_eq!(actions.sample_batch(5, &device).unwrap().dims(), [5, 1]);
        assert!(actions.contains(&Tensor::from_data([[0i32], [1], [2]], &device)));
    }

    #[test]
    #[allow(deprecated)]
    fn tuple_observation_spaces_check_shape_bounds_batch_size_and_device() {
        let flex = Device::flex();
        let ndarray = Device::ndarray();

        let image_space = BoxSpace::<4>::new_with_universal_bounds([1, 1, 2, 2], 0.0, 255.0, &flex);
        let state_space = BoxSpace::<2>::new_with_universal_bounds([1, 2], -1.0, 1.0, &flex);
        let lives_space = Discrete::new(4).unwrap();
        let pair_space = (image_space.clone(), lives_space.clone());

        assert_eq!(
            pair_space.shape(),
            Shape::Tuple(vec![Shape::Leaf(vec![1, 2, 2]), Shape::Leaf(vec![1])])
        );
        let valid_pair = (
            Tensor::<4>::zeros([2, 1, 2, 2], &flex),
            Tensor::<2, Int>::from_data([[0u8], [3]], (&flex, DType::U8)),
        );
        assert!(pair_space.contains(&valid_pair));

        // Out-of-bounds second field
        let oob_lives = (
            Tensor::<4>::zeros([2, 1, 2, 2], &flex),
            Tensor::<2, Int>::from_data([[0u8], [4]], (&flex, DType::U8)),
        );
        assert!(!pair_space.contains(&oob_lives));

        // Out-of-bounds first field
        let oob_image = (
            Tensor::<4>::full([2, 1, 2, 2], 256.0, &flex),
            Tensor::<2, Int>::from_data([[0u8], [1]], (&flex, DType::U8)),
        );
        assert!(!pair_space.contains(&oob_image));

        // Mismatched batch sizes across fields
        let mismatched_batch = (
            Tensor::<4>::zeros([2, 1, 2, 2], &flex),
            Tensor::<2, Int>::from_data([[0u8], [1], [2]], (&flex, DType::U8)),
        );
        assert!(!pair_space.contains(&mismatched_batch));

        // Mismatched devices across fields
        let mismatched_device = (
            Tensor::<4>::zeros([2, 1, 2, 2], &flex),
            Tensor::<2, Int>::from_data([[0u8], [1]], (&ndarray, DType::U8)),
        );
        assert!(!pair_space.contains(&mismatched_device));

        // 3-tuple, 4-tuple, and nested tuple shapes + contains
        let triple_space = (
            image_space.clone(),
            state_space.clone(),
            lives_space.clone(),
        );
        assert_eq!(
            triple_space.shape(),
            Shape::Tuple(vec![
                Shape::Leaf(vec![1, 2, 2]),
                Shape::Leaf(vec![2]),
                Shape::Leaf(vec![1]),
            ])
        );
        assert!(triple_space.contains(&(
            Tensor::<4>::zeros([2, 1, 2, 2], &flex),
            Tensor::<2>::zeros([2, 2], &flex),
            Tensor::<2, Int>::from_data([[1i32], [2]], &flex),
        )));

        let quad_space = (
            image_space.clone(),
            state_space.clone(),
            lives_space.clone(),
            Discrete::new(2).unwrap(),
        );
        assert_eq!(
            quad_space.shape(),
            Shape::Tuple(vec![
                Shape::Leaf(vec![1, 2, 2]),
                Shape::Leaf(vec![2]),
                Shape::Leaf(vec![1]),
                Shape::Leaf(vec![1]),
            ])
        );
        assert!(quad_space.contains(&(
            Tensor::<4>::zeros([2, 1, 2, 2], &flex),
            Tensor::<2>::zeros([2, 2], &flex),
            Tensor::<2, Int>::from_data([[1i32], [2]], &flex),
            Tensor::<2, Int>::from_data([[0u8], [1]], (&flex, DType::U8)),
        )));

        let nested_space = ((image_space, lives_space), state_space);
        assert_eq!(
            nested_space.shape(),
            Shape::Tuple(vec![
                Shape::Tuple(vec![Shape::Leaf(vec![1, 2, 2]), Shape::Leaf(vec![1])]),
                Shape::Leaf(vec![2]),
            ])
        );
        assert!(nested_space.contains(&(valid_pair, Tensor::<2>::zeros([2, 2], &flex))));

        let d = Discrete::new(3).unwrap();
        let tuple12_space = (
            d.clone(),
            d.clone(),
            d.clone(),
            d.clone(),
            d.clone(),
            d.clone(),
            d.clone(),
            d.clone(),
            d.clone(),
            d.clone(),
            d.clone(),
            d,
        );
        assert_eq!(tuple12_space.shape().as_tuple().unwrap().len(), 12);
        let t = Tensor::<2, Int>::from_data([[0i32], [2]], &flex);
        assert!(tuple12_space.contains(&(
            t.clone(),
            t.clone(),
            t.clone(),
            t.clone(),
            t.clone(),
            t.clone(),
            t.clone(),
            t.clone(),
            t.clone(),
            t.clone(),
            t.clone(),
            t,
        )));
    }
}
