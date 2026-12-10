//! Operations on observation batches (tensors and tuples) with a leading environment batch axis.

use crate::spaces::Shape;
use crate::tensor_rank::PrevRank;
use burn::tensor::{
    Bool, DType, Device, IndexingUpdateOp, Int, IntDType, Slice, Tensor, TensorData,
    TensorReadError,
    kind::{Autodiff, Kind},
};
use std::collections::HashSet;
use std::fmt::Debug;
use std::ops::Range;

/// Observation batches shaped `[batch_size, ...item_shape]`.
/// Nonempty batching and indexing preserve gradients until `without_autodiff` is called;
/// empty slices and empty selections do not preserve gradients.
/// Tuple batches require every field to share the same batch size and device;
/// `batch_size()` and `device()` inspect the first field, while `is_on_device()` and
/// `item_is_on_device()` check every field recursively.
pub trait ObservationBatch: Clone + Debug + Send + Sized {
    /// One environment's observation, without the batch axis.
    type Item: Clone + Debug + Send;

    /// Stacks nonempty items with matching shapes, dtypes, and devices.
    fn stack(items: Vec<Self::Item>) -> Result<Self, ObservationBatchError>;
    /// Concatenates nonempty batches with matching item shapes, dtypes, and devices.
    fn cat(batches: Vec<Self>) -> Result<Self, ObservationBatchError>;
    /// Selects `[selection_size, ...item_shape]` using in-range indices on the batch's device.
    /// Reads indices to check their bounds; an empty selection returns an empty batch,
    /// or `UnsupportedDType` for quantized tensors.
    fn select(self, indices: Tensor<1, Int>) -> Result<Self, ObservationBatchError>;
    /// Returns a contiguous row slice `[range.len(), ...item_shape]` without host readback.
    /// An empty in-range slice returns an empty batch preserving item shape, dtype, and device,
    /// or `UnsupportedDType` for quantized tensors.
    fn slice_rows(&self, range: Range<usize>) -> Result<Self, ObservationBatchError>;
    /// Returns one item at an in-range batch index.
    fn row(&self, index: usize) -> Result<Self::Item, ObservationBatchError>;
    /// Replaces rows at the given unique `(row_index, item)` pairs, preserving shape, kind, dtype, device, and gradients.
    fn replace_rows(
        self,
        replacements: Vec<(usize, Self::Item)>,
    ) -> Result<Self, ObservationBatchError>;
    /// Allocates a zeroed batch of `batch_size` rows matching `self`'s item shapes and dtypes on `device`, without autodiff.
    fn zeros_like(&self, batch_size: usize, device: &Device)
    -> Result<Self, ObservationBatchError>;
    /// Overwrites contiguous rows `range` in place with `values`, validating shapes, dtypes, and devices.
    /// Validation completes across all fields before any mutation so failed assignments leave `self` unchanged.
    fn assign_rows(
        &mut self,
        range: Range<usize>,
        values: Self,
    ) -> Result<(), ObservationBatchError>;
    /// Validates that `assign_rows(range.clone(), values)` would succeed without mutating `self`.
    ///
    /// Implementations must detect every error that an immediately following `assign_rows` call
    /// could return so composite batches (such as tuples) can pre-validate every field before
    /// mutating any of them.
    fn validate_assign_rows(
        &self,
        range: &Range<usize>,
        values: &Self,
    ) -> Result<(), ObservationBatchError>;
    /// Validates that every leaf tensor in `other` has the same dtype as the corresponding leaf
    /// tensor in `self`, without transferring devices or checking row ranges.
    fn validate_dtypes_match(&self, other: &Self) -> Result<(), ObservationBatchError>;
    /// Validates internal consistency across composite fields (matching batch sizes and devices).
    ///
    /// Leaf batches are always internally consistent and may rely on this default implementation.
    /// Custom composite batches holding multiple tensors or sub-batches must override this method
    /// to verify that every inner field agrees on batch size and device.
    fn validate(&self) -> Result<(), ObservationBatchError> {
        Ok(())
    }
    /// Returns the number of environment rows.
    fn batch_size(&self) -> usize;
    /// Returns the unbatched item shape tree (without the leading batch axis).
    fn item_shape(&self) -> Shape;
    /// Returns the device holding this batch.
    fn device(&self) -> Device;
    /// Returns whether every tensor in this batch resides on `device`.
    fn is_on_device(&self, device: &Device) -> bool {
        self.device() == *device
    }
    /// Returns whether every tensor in a single unbatched observation item resides on `device`.
    fn item_is_on_device(item: &Self::Item, device: &Device) -> bool;
    /// Moves the batch to a device supporting its numeric dtype, preserving shape and kind.
    /// Cross-device Bool transfers use the destination's default Bool storage dtype.
    fn to_device(self, device: &Device) -> Self;
    /// Removes the autodiff association without changing shape, kind, or dtype.
    fn without_autodiff(self) -> Self;
}

/// Observation batch inputs that cannot be stacked, concatenated, or indexed.
#[derive(Debug, thiserror::Error)]
pub enum ObservationBatchError {
    #[error("cannot batch an empty list")]
    EmptyBatch,
    #[error("tensor {index} has shape {actual:?}, expected {expected:?}")]
    ShapeMismatch {
        index: usize,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("tensor {index} has dtype {actual:?}, expected {expected:?}")]
    DTypeMismatch {
        index: usize,
        expected: DType,
        actual: DType,
    },
    #[error("tensors must be on the same device")]
    DeviceMismatch,
    #[error("row index {index} is outside a batch of size {batch_size}")]
    IndexOutOfBounds { index: i128, batch_size: usize },
    #[error("duplicate row index {index}")]
    DuplicateRowIndex { index: usize },
    #[error("expected {expected} observation batch entries, got {actual}")]
    BatchSizeMismatch { expected: usize, actual: usize },
    #[error("observation batch operation is not supported for dtype {dtype:?}")]
    UnsupportedDType { dtype: DType },
    #[error("reading row indices failed: {0}")]
    TensorRead(#[from] TensorReadError),
}

impl<const R: usize, const D: usize, K: Autodiff> ObservationBatch for Tensor<R, K>
where
    Self: PrevRank<Prev = Tensor<D, K>>,
{
    type Item = Tensor<D, K>;

    fn stack(items: Vec<Self::Item>) -> Result<Self, ObservationBatchError> {
        validate_tensors(&items, false)?;
        Ok(Tensor::stack(items, 0))
    }

    fn cat(batches: Vec<Self>) -> Result<Self, ObservationBatchError> {
        validate_tensors(&batches, true)?;
        Ok(Tensor::cat(batches, 0))
    }

    /// Selects `[indices.len(), ...item_shape]`, preserving dtype and gradients.
    fn select(self, indices: Tensor<1, Int>) -> Result<Self, ObservationBatchError> {
        if indices.device() != self.device() {
            return Err(ObservationBatchError::DeviceMismatch);
        }
        let values: Vec<i128> = if indices.dtype().is_uint() {
            indices
                .try_to_vec_as::<u64>()?
                .into_iter()
                .map(i128::from)
                .collect()
        } else {
            indices
                .try_to_vec_as::<i64>()?
                .into_iter()
                .map(i128::from)
                .collect()
        };
        let batch_size = self.batch_size();
        for &index in &values {
            if index < 0 || index >= batch_size as i128 {
                return Err(ObservationBatchError::IndexOutOfBounds { index, batch_size });
            }
        }
        if values.is_empty() {
            return self.slice_rows(0..0);
        }
        if K::KIND == Kind::Bool || !matches!(indices.dtype(), DType::I32 | DType::I64) {
            let rows = values
                .into_iter()
                .map(|index| {
                    let index = index as usize;
                    self.clone().slice([Slice::from(index..index + 1)])
                })
                .collect();
            return Ok(Tensor::cat(rows, 0));
        }
        Ok(Tensor::select(self, 0, indices))
    }

    fn slice_rows(&self, range: Range<usize>) -> Result<Self, ObservationBatchError> {
        let batch_size = self.batch_size();
        if range.start > range.end || range.end > batch_size {
            return Err(ObservationBatchError::IndexOutOfBounds {
                index: range.end.max(range.start) as i128,
                batch_size,
            });
        }
        if range.is_empty() {
            if matches!(self.dtype(), DType::QFloat(_)) {
                return Err(ObservationBatchError::UnsupportedDType {
                    dtype: self.dtype(),
                });
            }
            let mut shape = self.dims();
            shape[0] = 0;
            return Ok(Tensor::empty(shape, (&self.device(), self.dtype())));
        }
        Ok(self.clone().slice([Slice::from(range)]))
    }

    fn row(&self, index: usize) -> Result<Self::Item, ObservationBatchError> {
        let batch_size = self.batch_size();
        if index >= batch_size {
            return Err(ObservationBatchError::IndexOutOfBounds {
                index: index as i128,
                batch_size,
            });
        }
        Ok(self
            .clone()
            .slice([Slice::from(index..index + 1)])
            .squeeze_dim(0))
    }

    fn replace_rows(
        self,
        replacements: Vec<(usize, Self::Item)>,
    ) -> Result<Self, ObservationBatchError> {
        if replacements.is_empty() {
            return Ok(self);
        }
        let batch_size = self.batch_size();
        let expected_shape = self.dims()[1..].to_vec();
        let expected_dtype = self.dtype();
        let expected_device = self.device();
        let mut seen = HashSet::with_capacity(replacements.len());
        let mut indices = Vec::with_capacity(replacements.len());
        let mut items = Vec::with_capacity(replacements.len());
        for (pos, (row_index, item)) in replacements.into_iter().enumerate() {
            if row_index >= batch_size {
                return Err(ObservationBatchError::IndexOutOfBounds {
                    index: row_index as i128,
                    batch_size,
                });
            }
            if !seen.insert(row_index) {
                return Err(ObservationBatchError::DuplicateRowIndex { index: row_index });
            }
            if item.dims().as_slice() != expected_shape.as_slice() {
                return Err(ObservationBatchError::ShapeMismatch {
                    index: pos,
                    expected: expected_shape,
                    actual: item.dims().to_vec(),
                });
            }
            if item.dtype() != expected_dtype {
                return Err(ObservationBatchError::DTypeMismatch {
                    index: pos,
                    expected: expected_dtype,
                    actual: item.dtype(),
                });
            }
            if item.device() != expected_device {
                return Err(ObservationBatchError::DeviceMismatch);
            }
            indices.push(row_index as i64);
            items.push(item);
        }
        if matches!(expected_dtype, DType::QFloat(_)) {
            return Err(ObservationBatchError::UnsupportedDType {
                dtype: expected_dtype,
            });
        }
        if K::KIND == Kind::Bool {
            let mut observations = self;
            let mut item_batch_shape = observations.dims();
            item_batch_shape[0] = 1;
            for (row_index, item) in indices.into_iter().zip(items) {
                let start = row_index as usize;
                observations = observations.slice_assign(
                    [Slice::from(start..start + 1)],
                    item.reshape(item_batch_shape),
                );
            }
            Ok(observations)
        } else {
            let count = indices.len();
            let rows = Tensor::<1, Int>::from_data(
                TensorData::new(indices, [count]),
                (&expected_device, DType::I64),
            );
            Ok(self.select_assign(0, rows, Tensor::stack(items, 0), IndexingUpdateOp::Assign))
        }
    }

    fn zeros_like(
        &self,
        batch_size: usize,
        device: &Device,
    ) -> Result<Self, ObservationBatchError> {
        let dtype = self.dtype();
        if matches!(dtype, DType::QFloat(_)) {
            return Err(ObservationBatchError::UnsupportedDType { dtype });
        }
        let mut shape = self.dims();
        shape[0] = batch_size;
        let target_device = device.clone().without_autodiff();
        if K::KIND == Kind::Bool {
            Ok(Tensor::zeros(shape, &target_device))
        } else {
            Ok(Tensor::zeros(shape, (&target_device, dtype)))
        }
    }

    fn validate_dtypes_match(&self, other: &Self) -> Result<(), ObservationBatchError> {
        if K::KIND == Kind::Bool {
            return Ok(());
        }
        let expected_dtype = self.dtype();
        let actual_dtype = other.dtype();
        if actual_dtype != expected_dtype {
            return Err(ObservationBatchError::DTypeMismatch {
                index: 0,
                expected: expected_dtype,
                actual: actual_dtype,
            });
        }
        Ok(())
    }

    fn validate_assign_rows(
        &self,
        range: &Range<usize>,
        values: &Self,
    ) -> Result<(), ObservationBatchError> {
        let batch_size = self.batch_size();
        if range.start > range.end || range.end > batch_size {
            return Err(ObservationBatchError::IndexOutOfBounds {
                index: range.end.max(range.start) as i128,
                batch_size,
            });
        }
        let expected_count = range.len();
        let actual_count = values.batch_size();
        if actual_count != expected_count {
            return Err(ObservationBatchError::BatchSizeMismatch {
                expected: expected_count,
                actual: actual_count,
            });
        }
        let expected_shape = self.dims()[1..].to_vec();
        let actual_shape = values.dims()[1..].to_vec();
        if actual_shape != expected_shape {
            return Err(ObservationBatchError::ShapeMismatch {
                index: 0,
                expected: expected_shape,
                actual: actual_shape,
            });
        }
        let expected_dtype = self.dtype();
        let actual_dtype = values.dtype();
        if actual_dtype != expected_dtype {
            return Err(ObservationBatchError::DTypeMismatch {
                index: 0,
                expected: expected_dtype,
                actual: actual_dtype,
            });
        }
        if values.device() != self.device() {
            return Err(ObservationBatchError::DeviceMismatch);
        }
        if matches!(expected_dtype, DType::QFloat(_)) {
            return Err(ObservationBatchError::UnsupportedDType {
                dtype: expected_dtype,
            });
        }
        Ok(())
    }

    fn assign_rows(
        &mut self,
        range: Range<usize>,
        values: Self,
    ) -> Result<(), ObservationBatchError> {
        self.validate_assign_rows(&range, &values)?;
        if range.is_empty() {
            return Ok(());
        }
        self.inplace(|tensor| tensor.slice_assign([Slice::from(range)], values));
        Ok(())
    }

    fn batch_size(&self) -> usize {
        self.dims()[0]
    }

    fn item_shape(&self) -> Shape {
        Shape::Leaf(self.dims()[1..].to_vec())
    }

    fn device(&self) -> Device {
        Tensor::device(self)
    }

    fn item_is_on_device(item: &Self::Item, device: &Device) -> bool {
        Tensor::device(item) == *device
    }

    fn to_device(self, device: &Device) -> Self {
        if K::KIND == Kind::Bool && self.device() != *device {
            let tensor = Tensor::<R, Bool>::from_dispatch(self.into_dispatch());
            let tensor = tensor.cast(IntDType::I32).to_device(device).bool();
            return Tensor::from_dispatch(tensor.into_dispatch());
        }
        Tensor::to_device(self, device)
    }

    fn without_autodiff(self) -> Self {
        Tensor::without_autodiff(self)
    }
}

macro_rules! validate_tuple_fields {
    ($head:expr, $($tail:expr),+ $(,)?) => {{
        let expected_batch_size = $head.batch_size();
        let expected_device = $head.device();
        $(
            let actual_batch_size = $tail.batch_size();
            if actual_batch_size != expected_batch_size {
                return Err(ObservationBatchError::BatchSizeMismatch {
                    expected: expected_batch_size,
                    actual: actual_batch_size,
                });
            }
            if $tail.device() != expected_device {
                return Err(ObservationBatchError::DeviceMismatch);
            }
        )+
    }};
}

macro_rules! impl_tuple_observation_batch {
    ($head_ty:ident : $head_idx:tt : $head_var:ident, $($tail_ty:ident : $tail_idx:tt : $tail_var:ident),+ $(,)?) => {
        impl<$head_ty, $($tail_ty),+> ObservationBatch for ($head_ty, $($tail_ty),+)
        where
            $head_ty: ObservationBatch,
            $($tail_ty: ObservationBatch),+
        {
            type Item = ($head_ty::Item, $($tail_ty::Item),+);

            fn stack(items: Vec<Self::Item>) -> Result<Self, ObservationBatchError> {
                if items.is_empty() {
                    return Err(ObservationBatchError::EmptyBatch);
                }
                let len = items.len();
                let mut $head_var = Vec::with_capacity(len);
                $(let mut $tail_var = Vec::with_capacity(len);)+
                for item in items {
                    $head_var.push(item.$head_idx);
                    $($tail_var.push(item.$tail_idx);)+
                }
                let $head_var = $head_ty::stack($head_var)?;
                $(let $tail_var = $tail_ty::stack($tail_var)?;)+
                validate_tuple_fields!($head_var, $($tail_var),+);
                Ok(($head_var, $($tail_var),+))
            }

            fn cat(batches: Vec<Self>) -> Result<Self, ObservationBatchError> {
                if batches.is_empty() {
                    return Err(ObservationBatchError::EmptyBatch);
                }
                for batch in &batches {
                    validate_tuple_fields!(batch.$head_idx, $(batch.$tail_idx),+);
                }
                let len = batches.len();
                let mut $head_var = Vec::with_capacity(len);
                $(let mut $tail_var = Vec::with_capacity(len);)+
                for batch in batches {
                    $head_var.push(batch.$head_idx);
                    $($tail_var.push(batch.$tail_idx);)+
                }
                Ok(($head_ty::cat($head_var)?, $($tail_ty::cat($tail_var)?),+))
            }

            /// Selects `[indices.len(), ...item_shape]` from each tuple field, preserving dtypes and gradients.
            fn select(self, indices: Tensor<1, Int>) -> Result<Self, ObservationBatchError> {
                validate_tuple_fields!(self.$head_idx, $(self.$tail_idx),+);
                Ok((
                    self.$head_idx.select(indices.clone())?,
                    $(self.$tail_idx.select(indices.clone())?),+
                ))
            }

            fn slice_rows(&self, range: Range<usize>) -> Result<Self, ObservationBatchError> {
                validate_tuple_fields!(self.$head_idx, $(self.$tail_idx),+);
                Ok((
                    self.$head_idx.slice_rows(range.clone())?,
                    $(self.$tail_idx.slice_rows(range.clone())?),+
                ))
            }

            fn row(&self, index: usize) -> Result<Self::Item, ObservationBatchError> {
                validate_tuple_fields!(self.$head_idx, $(self.$tail_idx),+);
                Ok((self.$head_idx.row(index)?, $(self.$tail_idx.row(index)?),+))
            }

            fn replace_rows(
                self,
                replacements: Vec<(usize, Self::Item)>,
            ) -> Result<Self, ObservationBatchError> {
                validate_tuple_fields!(self.$head_idx, $(self.$tail_idx),+);
                let len = replacements.len();
                let mut $head_var = Vec::with_capacity(len);
                $(let mut $tail_var = Vec::with_capacity(len);)+
                for (row_index, item) in replacements {
                    $head_var.push((row_index, item.$head_idx));
                    $($tail_var.push((row_index, item.$tail_idx));)+
                }
                Ok((
                    self.$head_idx.replace_rows($head_var)?,
                    $(self.$tail_idx.replace_rows($tail_var)?),+
                ))
            }

            fn zeros_like(
                &self,
                batch_size: usize,
                device: &Device,
            ) -> Result<Self, ObservationBatchError> {
                validate_tuple_fields!(self.$head_idx, $(self.$tail_idx),+);
                Ok((
                    self.$head_idx.zeros_like(batch_size, device)?,
                    $(self.$tail_idx.zeros_like(batch_size, device)?),+
                ))
            }

            fn validate_dtypes_match(&self, other: &Self) -> Result<(), ObservationBatchError> {
                self.$head_idx.validate_dtypes_match(&other.$head_idx)?;
                $(self.$tail_idx.validate_dtypes_match(&other.$tail_idx)?;)+
                Ok(())
            }

            fn validate_assign_rows(
                &self,
                range: &Range<usize>,
                values: &Self,
            ) -> Result<(), ObservationBatchError> {
                validate_tuple_fields!(self.$head_idx, $(self.$tail_idx),+);
                validate_tuple_fields!(values.$head_idx, $(values.$tail_idx),+);
                self.$head_idx.validate_assign_rows(range, &values.$head_idx)?;
                $(self.$tail_idx.validate_assign_rows(range, &values.$tail_idx)?;)+
                Ok(())
            }

            fn assign_rows(
                &mut self,
                range: Range<usize>,
                values: Self,
            ) -> Result<(), ObservationBatchError> {
                self.validate_assign_rows(&range, &values)?;
                self.$head_idx.assign_rows(range.clone(), values.$head_idx)?;
                $(self.$tail_idx.assign_rows(range.clone(), values.$tail_idx)?;)+
                Ok(())
            }

            fn validate(&self) -> Result<(), ObservationBatchError> {
                self.$head_idx.validate()?;
                $(self.$tail_idx.validate()?;)+
                validate_tuple_fields!(self.$head_idx, $(self.$tail_idx),+);
                Ok(())
            }

            fn batch_size(&self) -> usize {
                self.$head_idx.batch_size()
            }

            fn item_shape(&self) -> Shape {
                Shape::Tuple(vec![
                    self.$head_idx.item_shape(),
                    $(self.$tail_idx.item_shape()),+
                ])
            }

            fn device(&self) -> Device {
                self.$head_idx.device()
            }

            fn is_on_device(&self, device: &Device) -> bool {
                self.$head_idx.is_on_device(device) $(&& self.$tail_idx.is_on_device(device))+
            }

            fn item_is_on_device(item: &Self::Item, device: &Device) -> bool {
                $head_ty::item_is_on_device(&item.$head_idx, device)
                    $(&& $tail_ty::item_is_on_device(&item.$tail_idx, device))+
            }

            fn to_device(self, device: &Device) -> Self {
                (
                    self.$head_idx.to_device(device),
                    $(self.$tail_idx.to_device(device)),+
                )
            }

            fn without_autodiff(self) -> Self {
                (
                    self.$head_idx.without_autodiff(),
                    $(self.$tail_idx.without_autodiff()),+
                )
            }
        }
    };
}

impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2, T3: 3: f3);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2, T3: 3: f3, T4: 4: f4);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2, T3: 3: f3, T4: 4: f4, T5: 5: f5);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2, T3: 3: f3, T4: 4: f4, T5: 5: f5, T6: 6: f6);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2, T3: 3: f3, T4: 4: f4, T5: 5: f5, T6: 6: f6, T7: 7: f7);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2, T3: 3: f3, T4: 4: f4, T5: 5: f5, T6: 6: f6, T7: 7: f7, T8: 8: f8);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2, T3: 3: f3, T4: 4: f4, T5: 5: f5, T6: 6: f6, T7: 7: f7, T8: 8: f8, T9: 9: f9);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2, T3: 3: f3, T4: 4: f4, T5: 5: f5, T6: 6: f6, T7: 7: f7, T8: 8: f8, T9: 9: f9, T10: 10: f10);
impl_tuple_observation_batch!(T0: 0: f0, T1: 1: f1, T2: 2: f2, T3: 3: f3, T4: 4: f4, T5: 5: f5, T6: 6: f6, T7: 7: f7, T8: 8: f8, T9: 9: f9, T10: 10: f10, T11: 11: f11);

/// Observation paired with a discrete legal-action mask (`true` = legal, `false` = illegal).
///
/// Batched observations use the default `M = Tensor<2, Bool>` shaped `[batch_size, action_count]`;
/// unbatched single-environment items use `M = Tensor<1, Bool>` shaped `[action_count]`.
#[derive(Clone, Debug)]
pub struct LegalActionMaskedObservation<O, M = Tensor<2, Bool>> {
    pub observation: O,
    pub legal_action_mask: M,
}

impl<O, M> LegalActionMaskedObservation<O, M> {
    pub fn new(observation: O, legal_action_mask: M) -> Self {
        Self {
            observation,
            legal_action_mask,
        }
    }
}

impl<B: ObservationBatch> ObservationBatch for LegalActionMaskedObservation<B> {
    type Item = LegalActionMaskedObservation<B::Item, Tensor<1, Bool>>;

    fn stack(items: Vec<Self::Item>) -> Result<Self, ObservationBatchError> {
        let pairs = items
            .into_iter()
            .map(|item| (item.observation, item.legal_action_mask))
            .collect();
        let (observation, legal_action_mask) = <(B, Tensor<2, Bool>)>::stack(pairs)?;
        Ok(Self {
            observation,
            legal_action_mask,
        })
    }

    fn cat(batches: Vec<Self>) -> Result<Self, ObservationBatchError> {
        let pairs = batches
            .into_iter()
            .map(|batch| (batch.observation, batch.legal_action_mask))
            .collect();
        let (observation, legal_action_mask) = <(B, Tensor<2, Bool>)>::cat(pairs)?;
        Ok(Self {
            observation,
            legal_action_mask,
        })
    }

    /// Selects rows indexed by rank-1 Int `indices` `[selected_batch]` from both `observation` and `legal_action_mask`.
    fn select(self, indices: Tensor<1, Int>) -> Result<Self, ObservationBatchError> {
        let (observation, legal_action_mask) =
            <(B, Tensor<2, Bool>)>::select((self.observation, self.legal_action_mask), indices)?;
        Ok(Self {
            observation,
            legal_action_mask,
        })
    }

    fn slice_rows(&self, range: Range<usize>) -> Result<Self, ObservationBatchError> {
        validate_tuple_fields!(self.observation, self.legal_action_mask);
        Ok(Self {
            observation: self.observation.slice_rows(range.clone())?,
            legal_action_mask: self.legal_action_mask.slice_rows(range)?,
        })
    }

    fn row(&self, index: usize) -> Result<Self::Item, ObservationBatchError> {
        validate_tuple_fields!(self.observation, self.legal_action_mask);
        Ok(LegalActionMaskedObservation {
            observation: self.observation.row(index)?,
            legal_action_mask: self.legal_action_mask.row(index)?,
        })
    }

    fn replace_rows(
        self,
        replacements: Vec<(usize, Self::Item)>,
    ) -> Result<Self, ObservationBatchError> {
        let pairs = replacements
            .into_iter()
            .map(|(index, item)| (index, (item.observation, item.legal_action_mask)))
            .collect();
        let (observation, legal_action_mask) = <(B, Tensor<2, Bool>)>::replace_rows(
            (self.observation, self.legal_action_mask),
            pairs,
        )?;
        Ok(Self {
            observation,
            legal_action_mask,
        })
    }

    fn zeros_like(
        &self,
        batch_size: usize,
        device: &Device,
    ) -> Result<Self, ObservationBatchError> {
        validate_tuple_fields!(self.observation, self.legal_action_mask);
        Ok(Self {
            observation: self.observation.zeros_like(batch_size, device)?,
            legal_action_mask: ObservationBatch::zeros_like(
                &self.legal_action_mask,
                batch_size,
                device,
            )?,
        })
    }

    fn validate_assign_rows(
        &self,
        range: &Range<usize>,
        values: &Self,
    ) -> Result<(), ObservationBatchError> {
        validate_tuple_fields!(self.observation, self.legal_action_mask);
        validate_tuple_fields!(values.observation, values.legal_action_mask);
        self.observation
            .validate_assign_rows(range, &values.observation)?;
        self.legal_action_mask
            .validate_assign_rows(range, &values.legal_action_mask)?;
        Ok(())
    }

    fn validate_dtypes_match(&self, other: &Self) -> Result<(), ObservationBatchError> {
        self.observation.validate_dtypes_match(&other.observation)?;
        self.legal_action_mask
            .validate_dtypes_match(&other.legal_action_mask)?;
        Ok(())
    }

    fn assign_rows(
        &mut self,
        range: Range<usize>,
        values: Self,
    ) -> Result<(), ObservationBatchError> {
        self.validate_assign_rows(&range, &values)?;
        self.observation
            .assign_rows(range.clone(), values.observation)?;
        self.legal_action_mask
            .assign_rows(range, values.legal_action_mask)?;
        Ok(())
    }

    fn validate(&self) -> Result<(), ObservationBatchError> {
        self.observation.validate()?;
        validate_tuple_fields!(self.observation, self.legal_action_mask);
        Ok(())
    }

    fn batch_size(&self) -> usize {
        self.observation.batch_size()
    }

    fn item_shape(&self) -> Shape {
        Shape::Tuple(vec![
            self.observation.item_shape(),
            self.legal_action_mask.item_shape(),
        ])
    }

    fn device(&self) -> Device {
        self.observation.device()
    }

    fn is_on_device(&self, device: &Device) -> bool {
        self.observation.is_on_device(device) && self.legal_action_mask.is_on_device(device)
    }

    fn item_is_on_device(item: &Self::Item, device: &Device) -> bool {
        B::item_is_on_device(&item.observation, device)
            && Tensor::<2, Bool>::item_is_on_device(&item.legal_action_mask, device)
    }

    fn to_device(self, device: &Device) -> Self {
        Self {
            observation: self.observation.to_device(device),
            legal_action_mask: ObservationBatch::to_device(self.legal_action_mask, device),
        }
    }

    fn without_autodiff(self) -> Self {
        Self {
            observation: self.observation.without_autodiff(),
            legal_action_mask: ObservationBatch::without_autodiff(self.legal_action_mask),
        }
    }
}

/// Checks `[...item_shape]` or `[batch_size, ...item_shape]` tensors before combining them.
fn validate_tensors<const D: usize, K: Autodiff>(
    tensors: &[Tensor<D, K>],
    batched: bool,
) -> Result<(), ObservationBatchError> {
    let first = tensors.first().ok_or(ObservationBatchError::EmptyBatch)?;
    let start = usize::from(batched);
    let expected = first.dims()[start..].to_vec();
    for (index, tensor) in tensors.iter().enumerate().skip(1) {
        let actual = tensor.dims()[start..].to_vec();
        if actual != expected {
            return Err(ObservationBatchError::ShapeMismatch {
                index,
                expected,
                actual,
            });
        }
        if tensor.dtype() != first.dtype() {
            return Err(ObservationBatchError::DTypeMismatch {
                index,
                expected: first.dtype(),
                actual: tensor.dtype(),
            });
        }
        if tensor.device() != first.device() {
            return Err(ObservationBatchError::DeviceMismatch);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Float;

    /// Exercises `[batch_size, 2]` tensors, preserving their values, kind, and dtype.
    #[allow(deprecated)]
    fn exercise_tensor_ops<K: Autodiff>(items: Vec<Tensor<1, K>>, dtype: DType) {
        let batch = <Tensor<2, K> as ObservationBatch>::stack(items).unwrap();
        assert_eq!(batch.dims(), [2, 2]);
        assert_eq!(batch.dtype(), dtype);
        assert_eq!(ObservationBatch::batch_size(&batch), 2);
        assert_eq!(
            batch.try_to_vec_as::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        let row = ObservationBatch::row(&batch, 1).unwrap();
        assert_eq!(row.dims(), [2]);
        assert_eq!(row.dtype(), dtype);
        assert_eq!(row.try_to_vec_as::<f64>().unwrap(), vec![3.0, 4.0]);
        let combined = ObservationBatch::cat(vec![
            batch.clone(),
            batch.clone().slice([Slice::from(0..1)]),
        ])
        .unwrap();
        assert_eq!(combined.dims(), [3, 2]);
        assert_eq!(combined.dtype(), dtype);
        assert_eq!(
            combined.try_to_vec_as::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0]
        );
        let selected =
            ObservationBatch::select(combined, Tensor::from_data([2i32, 1, 1], &batch.device()))
                .unwrap();
        assert_eq!(selected.dims(), [3, 2]);
        assert_eq!(selected.dtype(), dtype);
        assert_eq!(
            selected.try_to_vec_as::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 3.0, 4.0]
        );
        let empty = ObservationBatch::select(
            batch.clone(),
            Tensor::empty([0], (&batch.device(), DType::I64)),
        )
        .unwrap();
        assert_eq!(ObservationBatch::batch_size(&empty), 0);
        assert_eq!(empty.dtype(), dtype);
        assert!(matches!(
            ObservationBatch::row(&empty, 0),
            Err(ObservationBatchError::IndexOutOfBounds { .. })
        ));
        let moved = ObservationBatch::to_device(batch.clone(), &Device::ndarray());
        assert_eq!(moved.device(), Device::ndarray());
        assert_eq!(moved.dtype(), dtype);
        assert_eq!(moved.dims(), batch.dims());
        assert_eq!(
            moved.try_to_vec_as::<f64>().unwrap(),
            batch.try_to_vec_as::<f64>().unwrap()
        );
        let detached = ObservationBatch::without_autodiff(batch.clone().autodiff());
        assert!(!detached.is_autodiff());
        assert_eq!(detached.dtype(), dtype);
        assert_eq!(detached.dims(), batch.dims());
        assert_eq!(detached.device(), batch.device());
        assert_eq!(
            detached.try_to_vec_as::<f64>().unwrap(),
            batch.try_to_vec_as::<f64>().unwrap()
        );
    }

    #[test]
    fn float_operations_preserve_values_and_dtype() {
        let device = Device::flex();
        exercise_tensor_ops::<Float>(
            vec![
                Tensor::from_data([1.0f64, 2.0], (&device, DType::F64)),
                Tensor::from_data([3.0f64, 4.0], (&device, DType::F64)),
            ],
            DType::F64,
        );
    }

    #[test]
    fn u8_operations_preserve_values_and_dtype() {
        let device = Device::flex();
        exercise_tensor_ops::<Int>(
            vec![
                Tensor::from_data([1u8, 2], (&device, DType::U8)),
                Tensor::from_data([3u8, 4], (&device, DType::U8)),
            ],
            DType::U8,
        );
    }

    #[test]
    fn boolean_detachment_preserves_values_and_dtype() {
        let device = Device::flex().autodiff();
        let batch = Tensor::<2, Bool>::from_data([[true, false], [false, true]], &device);
        assert!(batch.is_autodiff());
        let detached = ObservationBatch::without_autodiff(batch.clone());
        assert!(!detached.is_autodiff());
        assert_eq!(detached.dims(), batch.dims());
        assert_eq!(detached.dtype(), batch.dtype());
        assert_eq!(detached.device(), device.without_autodiff());
        assert_eq!(
            detached.try_to_vec_as::<bool>().unwrap(),
            vec![true, false, false, true]
        );
    }

    #[test]
    #[allow(deprecated)]
    fn boolean_selection_preserves_dtype_and_can_be_concatenated() {
        for device in [Device::flex(), Device::ndarray()] {
            let batch = Tensor::<2, Bool>::from_data([[true, false], [false, true]], &device);
            for rows in [vec![1i32], vec![]] {
                let indices = Tensor::from_data(rows.as_slice(), (&device, DType::I32));
                let selected = ObservationBatch::select(batch.clone(), indices).unwrap();
                let combined =
                    ObservationBatch::cat(vec![batch.clone(), selected.clone()]).unwrap();
                assert_eq!(selected.dtype(), batch.dtype());
                assert_eq!(selected.dims(), [rows.len(), 2]);
                assert_eq!(
                    selected.try_to_vec_as::<bool>().unwrap(),
                    if rows.is_empty() {
                        vec![]
                    } else {
                        vec![false, true]
                    }
                );
                assert_eq!(combined.dims(), [2 + rows.len(), 2]);
                let mut expected = vec![true, false, false, true];
                if !rows.is_empty() {
                    expected.extend([false, true]);
                }
                assert_eq!(combined.try_to_vec_as::<bool>().unwrap(), expected);
            }
        }
    }

    #[test]
    #[allow(deprecated)]
    fn boolean_transfer_uses_destination_storage_and_preserves_values() {
        for source in [Device::flex(), Device::ndarray()] {
            for destination in [Device::flex(), Device::ndarray()] {
                let source = source.clone().autodiff();
                let batch = Tensor::<2, Bool>::from_data([[true, false], [false, true]], &source);
                let transferred = ObservationBatch::to_device(batch, &destination);
                assert_eq!(transferred.device(), destination.clone().autodiff());
                assert_eq!(transferred.dims(), [2, 2]);
                assert_eq!(
                    transferred.try_to_vec_as::<bool>().unwrap(),
                    vec![true, false, false, true]
                );
                assert!(transferred.is_autodiff());
                let default = Tensor::<2, Bool>::from_data([[true, false]], &destination);
                assert_eq!(transferred.dtype(), default.dtype());
            }
        }
    }

    #[test]
    #[allow(deprecated)]
    fn selection_accepts_original_integer_index_dtypes() {
        for device in [Device::flex(), Device::ndarray()] {
            for dtype in [DType::I32, DType::I64, DType::U8] {
                let indices = Tensor::<1, Int>::from_data([1i32, 0], (&device, dtype));
                let floats = Tensor::<2>::from_data([[1.0f32], [2.0]], &device);
                let selected = ObservationBatch::select(floats, indices.clone()).unwrap();
                assert_eq!(selected.try_to_vec_as::<f32>().unwrap(), vec![2.0, 1.0]);
                let integers = Tensor::<2, Int>::from_data([[1u8], [2]], (&device, DType::U8));
                let selected = ObservationBatch::select(integers, indices).unwrap();
                assert_eq!(selected.dtype(), DType::U8);
                assert_eq!(selected.try_to_vec_as::<u8>().unwrap(), vec![2, 1]);
            }
        }
    }

    #[test]
    fn float_batching_and_indexing_preserve_gradients_until_detached() {
        let device = Device::flex().autodiff();
        let item = Tensor::<1>::from_data([1.0f32, 2.0], &device).require_grad();
        let batch = <Tensor<2> as ObservationBatch>::stack(vec![item.clone()]).unwrap();
        let combined = ObservationBatch::cat(vec![batch.clone(), batch]).unwrap();
        let selected =
            ObservationBatch::select(combined, Tensor::from_data([1i32, 0], &device)).unwrap();
        let row = ObservationBatch::row(&selected, 0).unwrap();
        let gradients = row.sum().backward();
        assert_eq!(
            item.grad(&gradients)
                .unwrap()
                .try_to_vec_as::<f32>()
                .unwrap(),
            vec![1.0, 1.0]
        );
        let detached = ObservationBatch::without_autodiff(selected);
        assert!(!detached.is_autodiff());
        assert!(!detached.is_require_grad());
    }

    /// Checks errors for combining `[2]` items or `[batch_size, 2]` batches.
    #[allow(deprecated)]
    fn exercise_combination_errors<K: Autodiff>(dtype: DType, other_dtype: DType) {
        let device = Device::flex();
        assert!(matches!(
            <Tensor<2, K> as ObservationBatch>::stack(vec![]),
            Err(ObservationBatchError::EmptyBatch)
        ));
        assert!(matches!(
            <Tensor<2, K> as ObservationBatch>::cat(vec![]),
            Err(ObservationBatchError::EmptyBatch)
        ));
        assert!(matches!(
            <Tensor<2, K> as ObservationBatch>::stack(vec![
                Tensor::empty([2], (&device, dtype)),
                Tensor::empty([3], (&device, dtype))
            ]),
            Err(ObservationBatchError::ShapeMismatch { index: 1, .. })
        ));
        assert!(matches!(
            <Tensor<2, K> as ObservationBatch>::cat(vec![
                Tensor::empty([1, 2], (&device, dtype)),
                Tensor::empty([2, 3], (&device, dtype))
            ]),
            Err(ObservationBatchError::ShapeMismatch { index: 1, .. })
        ));
        assert!(matches!(
            <Tensor<2, K> as ObservationBatch>::stack(vec![
                Tensor::empty([2], (&device, dtype)),
                Tensor::empty([2], (&device, other_dtype))
            ]),
            Err(ObservationBatchError::DTypeMismatch { index: 1, .. })
        ));
        assert!(matches!(
            <Tensor<2, K> as ObservationBatch>::cat(vec![
                Tensor::empty([1, 2], (&device, dtype)),
                Tensor::empty([2, 2], (&device, other_dtype))
            ]),
            Err(ObservationBatchError::DTypeMismatch { index: 1, .. })
        ));
        assert!(matches!(
            <Tensor<2, K> as ObservationBatch>::stack(vec![
                Tensor::empty([2], (&device, dtype)),
                Tensor::empty([2], (&Device::ndarray(), dtype))
            ]),
            Err(ObservationBatchError::DeviceMismatch)
        ));
        assert!(matches!(
            <Tensor<2, K> as ObservationBatch>::cat(vec![
                Tensor::empty([1, 2], (&device, dtype)),
                Tensor::empty([2, 2], (&Device::ndarray(), dtype))
            ]),
            Err(ObservationBatchError::DeviceMismatch)
        ));
    }

    #[test]
    fn combining_float_and_u8_tensors_returns_input_errors() {
        exercise_combination_errors::<Float>(DType::F32, DType::F64);
        exercise_combination_errors::<Int>(DType::U8, DType::I64);
    }

    /// Checks row and select bounds for `[2, 2]` batches without invoking backend indexing.
    #[allow(deprecated)]
    fn exercise_index_errors<K: Autodiff>(batch: Tensor<2, K>) {
        for index in [2, usize::MAX] {
            assert!(matches!(
                ObservationBatch::row(&batch, index),
                Err(ObservationBatchError::IndexOutOfBounds { .. })
            ));
        }
        for indices in [vec![-1i64], vec![2], vec![0, 1, 2], vec![i64::MAX]] {
            assert!(matches!(
                ObservationBatch::select(
                    batch.clone(),
                    Tensor::from_data(indices.as_slice(), (&batch.device(), DType::I64))
                ),
                Err(ObservationBatchError::IndexOutOfBounds { .. })
            ));
        }
        assert!(
            matches!(ObservationBatch::select(batch.clone(), Tensor::from_data([u64::MAX], (&batch.device(), DType::U64))), Err(ObservationBatchError::IndexOutOfBounds { index, .. }) if index == i128::from(u64::MAX))
        );
        assert!(matches!(
            ObservationBatch::select(batch, Tensor::from_data([0i32], &Device::ndarray())),
            Err(ObservationBatchError::DeviceMismatch)
        ));
    }

    #[test]
    fn indexing_float_and_u8_tensors_returns_input_errors() {
        let device = Device::flex();
        exercise_index_errors(Tensor::<2>::zeros([2, 2], &device));
        exercise_index_errors(Tensor::<2, Int>::zeros([2, 2], (&device, DType::U8)));
    }

    #[test]
    fn slice_rows_and_metadata_preserve_layout_for_float_int_and_bool() {
        let device = Device::flex();
        let float_batch = Tensor::<2>::from_data([[1.0f32, 2.0], [3.0, 4.0], [5.0, 6.0]], &device);
        assert_eq!(
            ObservationBatch::item_shape(&float_batch),
            Shape::Leaf(vec![2])
        );
        assert_eq!(ObservationBatch::device(&float_batch), device);
        assert!(<Tensor<2> as ObservationBatch>::item_is_on_device(
            &Tensor::zeros([2], &device),
            &device
        ));
        let sliced = ObservationBatch::slice_rows(&float_batch, 1..3).unwrap();
        assert_eq!(sliced.dims(), [2, 2]);
        assert_eq!(
            sliced.into_data().try_to_vec::<f32>().unwrap(),
            vec![3.0, 4.0, 5.0, 6.0]
        );
        let empty = ObservationBatch::slice_rows(&float_batch, 2..2).unwrap();
        assert_eq!(empty.dims(), [0, 2]);
        assert!(matches!(
            ObservationBatch::slice_rows(&float_batch, 2..4),
            Err(ObservationBatchError::IndexOutOfBounds { .. })
        ));
        assert!(matches!(
            ObservationBatch::slice_rows(&float_batch, Range { start: 2, end: 1 }),
            Err(ObservationBatchError::IndexOutOfBounds { .. })
        ));

        let bool_batch =
            Tensor::<2, Bool>::from_data([[true, false], [false, true], [true, true]], &device);
        let bool_sliced = ObservationBatch::slice_rows(&bool_batch, 0..2).unwrap();
        assert_eq!(bool_sliced.dims(), [2, 2]);
        assert_eq!(
            bool_sliced.into_data().try_to_vec::<bool>().unwrap(),
            vec![true, false, false, true]
        );
    }

    #[test]
    fn empty_slice_rows_on_quantized_tensor_returns_typed_error() {
        use burn::tensor::quantization::QuantScheme;

        let device = Device::flex();
        let tensor = Tensor::<2>::from_data([[1.0f32, 2.0], [3.0, 4.0]], &device);
        let quantized = tensor.quantize_dynamic(&QuantScheme::default());
        assert!(matches!(
            ObservationBatch::slice_rows(&quantized, 1..1),
            Err(ObservationBatchError::UnsupportedDType {
                dtype: DType::QFloat(_)
            })
        ));
    }

    #[test]
    #[allow(deprecated)]
    fn replace_rows_preserves_dtype_gradients_and_validates_inputs() {
        let device = Device::flex().autodiff();
        let batch = Tensor::<2>::from_data([[1.0f64, 2.0], [3.0, 4.0]], (&device, DType::F64))
            .require_grad();
        let replacement =
            Tensor::<1>::from_data([9.0f64, 10.0], (&device, DType::F64)).require_grad();
        let updated =
            ObservationBatch::replace_rows(batch.clone(), vec![(1, replacement.clone())]).unwrap();
        assert_eq!(updated.dtype(), DType::F64);
        assert_eq!(
            updated.clone().into_data().try_to_vec::<f64>().unwrap(),
            vec![1.0, 2.0, 9.0, 10.0]
        );
        let grads = updated.sum().backward();
        assert_eq!(
            batch
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(
            replacement
                .grad(&grads)
                .unwrap()
                .into_data()
                .try_to_vec::<f64>()
                .unwrap(),
            vec![1.0, 1.0]
        );

        let unchanged = ObservationBatch::replace_rows(batch.clone(), vec![]).unwrap();
        assert_eq!(
            unchanged.into_data().try_to_vec::<f64>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        let bool_batch = Tensor::<2, Bool>::from_data([[true, true], [true, false]], &device);
        let bool_updated = ObservationBatch::replace_rows(
            bool_batch,
            vec![(0, Tensor::from_data([false, false], &device))],
        )
        .unwrap();
        assert_eq!(
            bool_updated.into_data().try_to_vec::<bool>().unwrap(),
            vec![false, false, true, false]
        );

        let flex = Device::flex();
        let plain = Tensor::<2>::zeros([2, 2], (&flex, DType::F32));
        assert!(matches!(
            ObservationBatch::replace_rows(plain.clone(), vec![(2, Tensor::zeros([2], &flex))]),
            Err(ObservationBatchError::IndexOutOfBounds {
                index: 2,
                batch_size: 2
            })
        ));
        assert!(matches!(
            ObservationBatch::replace_rows(
                plain.clone(),
                vec![
                    (0, Tensor::zeros([2], &flex)),
                    (0, Tensor::zeros([2], &flex)),
                ]
            ),
            Err(ObservationBatchError::DuplicateRowIndex { index: 0 })
        ));
        assert!(matches!(
            ObservationBatch::replace_rows(plain.clone(), vec![(0, Tensor::zeros([3], &flex))]),
            Err(ObservationBatchError::ShapeMismatch { index: 0, .. })
        ));
        assert!(matches!(
            ObservationBatch::replace_rows(
                plain.clone(),
                vec![(0, Tensor::zeros([2], (&flex, DType::F64)))]
            ),
            Err(ObservationBatchError::DTypeMismatch { index: 0, .. })
        ));
        assert!(matches!(
            ObservationBatch::replace_rows(
                plain,
                vec![(0, Tensor::zeros([2], &Device::ndarray()))]
            ),
            Err(ObservationBatchError::DeviceMismatch)
        ));

        let quantized_batch = Tensor::<2>::from_data([[1.0f32, 2.0], [3.0, 4.0]], &flex)
            .quantize_dynamic(&burn::tensor::quantization::QuantScheme::default());
        let quantized_item = Tensor::<1>::from_data([5.0f32, 6.0], &flex)
            .quantize_dynamic(&burn::tensor::quantization::QuantScheme::default());
        assert!(matches!(
            ObservationBatch::replace_rows(quantized_batch, vec![(0, quantized_item)]),
            Err(ObservationBatchError::UnsupportedDType {
                dtype: DType::QFloat(_)
            })
        ));
    }

    #[test]
    #[allow(deprecated)]
    fn tuple2_mixed_u8_and_float_operations_preserve_values_and_dtypes() {
        type Pair = (Tensor<4, Int>, Tensor<2>);
        let device = Device::flex();
        let items = vec![
            (
                Tensor::<3, Int>::from_data([[[1u8, 2], [3, 4]]], (&device, DType::U8)),
                Tensor::<1>::from_data([10.0f32, 20.0], (&device, DType::F32)),
            ),
            (
                Tensor::<3, Int>::from_data([[[5u8, 6], [7, 8]]], (&device, DType::U8)),
                Tensor::<1>::from_data([30.0f32, 40.0], (&device, DType::F32)),
            ),
        ];

        assert!(Pair::item_is_on_device(&items[0], &device));
        let batch = Pair::stack(items).unwrap();
        assert_eq!(batch.batch_size(), 2);
        assert_eq!(batch.device(), device);
        assert_eq!(
            batch.item_shape(),
            Shape::Tuple(vec![Shape::Leaf(vec![1, 2, 2]), Shape::Leaf(vec![2])])
        );
        assert_eq!(batch.0.dtype(), DType::U8);
        assert_eq!(batch.1.dtype(), DType::F32);

        let row = batch.row(1).unwrap();
        assert_eq!(row.0.dtype(), DType::U8);
        assert_eq!(row.0.try_to_vec_as::<u8>().unwrap(), vec![5, 6, 7, 8]);
        assert_eq!(row.1.try_to_vec_as::<f32>().unwrap(), vec![30.0, 40.0]);

        let sliced = batch.slice_rows(1..2).unwrap();
        assert_eq!(sliced.batch_size(), 1);
        assert_eq!(sliced.0.dtype(), DType::U8);
        assert_eq!(sliced.0.try_to_vec_as::<u8>().unwrap(), vec![5, 6, 7, 8]);
        assert_eq!(sliced.1.try_to_vec_as::<f32>().unwrap(), vec![30.0, 40.0]);

        let empty_slice = batch.slice_rows(1..1).unwrap();
        assert_eq!(empty_slice.batch_size(), 0);
        assert_eq!(empty_slice.0.dtype(), DType::U8);
        assert_eq!(empty_slice.1.dtype(), DType::F32);
        assert_eq!(empty_slice.item_shape(), batch.item_shape());

        let combined = Pair::cat(vec![batch.clone(), sliced]).unwrap();
        assert_eq!(combined.batch_size(), 3);
        assert_eq!(combined.0.dtype(), DType::U8);
        assert_eq!(
            combined.1.try_to_vec_as::<f32>().unwrap(),
            vec![10.0, 20.0, 30.0, 40.0, 30.0, 40.0]
        );

        let selected = combined
            .select(Tensor::from_data([2i32, 0], &device))
            .unwrap();
        assert_eq!(selected.batch_size(), 2);
        assert_eq!(selected.0.dtype(), DType::U8);
        assert_eq!(
            selected.0.try_to_vec_as::<u8>().unwrap(),
            vec![5, 6, 7, 8, 1, 2, 3, 4]
        );
        assert_eq!(
            selected.1.try_to_vec_as::<f32>().unwrap(),
            vec![30.0, 40.0, 10.0, 20.0]
        );

        let empty_selected = batch
            .clone()
            .select(Tensor::empty([0], (&device, DType::I64)))
            .unwrap();
        assert_eq!(empty_selected.batch_size(), 0);
        assert_eq!(empty_selected.0.dtype(), DType::U8);
        assert_eq!(empty_selected.1.dtype(), DType::F32);

        let replaced = batch
            .clone()
            .replace_rows(vec![(
                0,
                (
                    Tensor::<3, Int>::from_data([[[9u8, 10], [11, 12]]], (&device, DType::U8)),
                    Tensor::<1>::from_data([90.0f32, 100.0], (&device, DType::F32)),
                ),
            )])
            .unwrap();
        assert_eq!(replaced.0.dtype(), DType::U8);
        assert_eq!(
            replaced.0.try_to_vec_as::<u8>().unwrap(),
            vec![9, 10, 11, 12, 5, 6, 7, 8]
        );
        assert_eq!(
            replaced.1.try_to_vec_as::<f32>().unwrap(),
            vec![90.0, 100.0, 30.0, 40.0]
        );

        let moved = batch.clone().to_device(&Device::ndarray());
        assert_eq!(moved.device(), Device::ndarray());
        assert_eq!(moved.0.device(), Device::ndarray());
        assert_eq!(moved.1.device(), Device::ndarray());
        assert_eq!(moved.0.dtype(), DType::U8);
        assert_eq!(moved.1.dtype(), DType::F32);

        let detached = (batch.0.clone().autodiff(), batch.1.clone().autodiff()).without_autodiff();
        assert!(!detached.0.is_autodiff());
        assert!(!detached.1.is_autodiff());
    }

    #[test]
    #[allow(deprecated)]
    fn tuple3_and_tuple4_mixed_kinds_work() {
        type Triple = (Tensor<2, Int>, Tensor<2>, Tensor<2, Bool>);
        type Quad = (Tensor<2>, Tensor<2, Int>, Tensor<2, Bool>, Tensor<3>);
        let device = Device::flex();

        let triple = Triple::stack(vec![
            (
                Tensor::from_data([1u8, 2], (&device, DType::U8)),
                Tensor::from_data([1.5f64], (&device, DType::F64)),
                Tensor::from_data([true], &device),
            ),
            (
                Tensor::from_data([3u8, 4], (&device, DType::U8)),
                Tensor::from_data([2.5f64], (&device, DType::F64)),
                Tensor::from_data([false], &device),
            ),
        ])
        .unwrap();
        assert_eq!(
            triple.item_shape(),
            Shape::Tuple(vec![
                Shape::Leaf(vec![2]),
                Shape::Leaf(vec![1]),
                Shape::Leaf(vec![1]),
            ])
        );
        let triple_moved = triple.clone().to_device(&Device::ndarray());
        assert_eq!(triple_moved.2.device(), Device::ndarray());
        assert_eq!(
            triple_moved.2.into_data().try_to_vec::<bool>().unwrap(),
            vec![true, false]
        );
        let triple_replaced = triple
            .replace_rows(vec![(
                1,
                (
                    Tensor::from_data([7u8, 8], (&device, DType::U8)),
                    Tensor::from_data([9.5f64], (&device, DType::F64)),
                    Tensor::from_data([true], &device),
                ),
            )])
            .unwrap();
        assert_eq!(
            triple_replaced.0.try_to_vec_as::<u8>().unwrap(),
            vec![1, 2, 7, 8]
        );
        assert_eq!(
            triple_replaced.1.try_to_vec_as::<f64>().unwrap(),
            vec![1.5, 9.5]
        );
        assert_eq!(
            triple_replaced.2.into_data().try_to_vec::<bool>().unwrap(),
            vec![true, true]
        );

        let quad = Quad::stack(vec![
            (
                Tensor::from_data([1.0f32], &device),
                Tensor::from_data([10i32], (&device, DType::I32)),
                Tensor::from_data([true], &device),
                Tensor::from_data([[1.0f32, 2.0]], &device),
            ),
            (
                Tensor::from_data([2.0f32], &device),
                Tensor::from_data([20i32], (&device, DType::I32)),
                Tensor::from_data([false], &device),
                Tensor::from_data([[3.0f32, 4.0]], &device),
            ),
        ])
        .unwrap();
        assert_eq!(
            quad.item_shape(),
            Shape::Tuple(vec![
                Shape::Leaf(vec![1]),
                Shape::Leaf(vec![1]),
                Shape::Leaf(vec![1]),
                Shape::Leaf(vec![1, 2]),
            ])
        );
        let row = quad.row(0).unwrap();
        assert_eq!(row.0.try_to_vec_as::<f32>().unwrap(), vec![1.0]);
        assert_eq!(row.1.try_to_vec_as::<i32>().unwrap(), vec![10]);
        assert_eq!(row.2.into_data().try_to_vec::<bool>().unwrap(), vec![true]);
        assert_eq!(row.3.try_to_vec_as::<f32>().unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn tuple_operations_preserve_autodiff_gradients() {
        type Pair = (Tensor<2>, Tensor<2, Int>);
        let device = Device::flex();
        let a = Tensor::<1>::from_data([1.0f32, 2.0], &device)
            .autodiff()
            .require_grad();
        let b = Tensor::<1>::from_data([3.0f32, 4.0], &device)
            .autodiff()
            .require_grad();
        let replacement = Tensor::<1>::from_data([5.0f32, 6.0], &device)
            .autodiff()
            .require_grad();

        let batch = Pair::stack(vec![
            (a.clone(), Tensor::from_data([1u8], (&device, DType::U8))),
            (b.clone(), Tensor::from_data([2u8], (&device, DType::U8))),
        ])
        .unwrap();
        let updated = batch
            .replace_rows(vec![(
                1,
                (
                    replacement.clone(),
                    Tensor::from_data([9u8], (&device, DType::U8)),
                ),
            )])
            .unwrap();
        let selected = updated
            .select(Tensor::from_data([1i32, 0], &device))
            .unwrap();
        let grads = selected.0.sum().backward();
        assert_eq!(
            a.grad(&grads).unwrap().try_to_vec_as::<f32>().unwrap(),
            vec![1.0, 1.0]
        );
        assert_eq!(
            replacement
                .grad(&grads)
                .unwrap()
                .try_to_vec_as::<f32>()
                .unwrap(),
            vec![1.0, 1.0]
        );
        assert_eq!(
            b.grad(&grads).unwrap().try_to_vec_as::<f32>().unwrap(),
            vec![0.0, 0.0]
        );
    }

    #[test]
    #[allow(deprecated)]
    fn tuple_operations_reject_mismatched_batch_sizes_devices_and_empty_inputs() {
        type Pair = (Tensor<2>, Tensor<2, Int>);
        type Nested = ((Tensor<2>, Tensor<2, Int>), Tensor<2, Bool>);
        let flex = Device::flex();
        let ndarray = Device::ndarray();

        assert!(matches!(
            Pair::stack(Vec::new()),
            Err(ObservationBatchError::EmptyBatch)
        ));
        assert!(matches!(
            Pair::cat(Vec::new()),
            Err(ObservationBatchError::EmptyBatch)
        ));

        // Cross-field device mismatch during stack
        assert!(matches!(
            Pair::stack(vec![(
                Tensor::zeros([2], &flex),
                Tensor::zeros([1], (&ndarray, DType::U8)),
            )]),
            Err(ObservationBatchError::DeviceMismatch)
        ));

        // Cross-field batch size mismatch
        let bad_rows: Pair = (
            Tensor::zeros([2, 2], &flex),
            Tensor::zeros([3, 1], (&flex, DType::U8)),
        );
        assert!(matches!(
            Pair::cat(vec![bad_rows.clone()]),
            Err(ObservationBatchError::BatchSizeMismatch {
                expected: 2,
                actual: 3
            })
        ));
        assert!(matches!(
            bad_rows.clone().select(Tensor::from_data([0i32], &flex)),
            Err(ObservationBatchError::BatchSizeMismatch {
                expected: 2,
                actual: 3
            })
        ));
        assert!(matches!(
            bad_rows.slice_rows(0..1),
            Err(ObservationBatchError::BatchSizeMismatch {
                expected: 2,
                actual: 3
            })
        ));
        assert!(matches!(
            bad_rows.row(0),
            Err(ObservationBatchError::BatchSizeMismatch {
                expected: 2,
                actual: 3
            })
        ));
        assert!(matches!(
            bad_rows.replace_rows(Vec::new()),
            Err(ObservationBatchError::BatchSizeMismatch {
                expected: 2,
                actual: 3
            })
        ));

        // Cross-field device mismatch on existing batch
        let bad_device: Pair = (
            Tensor::zeros([2, 2], &flex),
            Tensor::zeros([2, 1], (&ndarray, DType::U8)),
        );
        assert!(matches!(
            Pair::cat(vec![bad_device.clone()]),
            Err(ObservationBatchError::DeviceMismatch)
        ));
        assert!(matches!(
            bad_device.clone().select(Tensor::from_data([0i32], &flex)),
            Err(ObservationBatchError::DeviceMismatch)
        ));
        assert!(matches!(
            bad_device.slice_rows(0..1),
            Err(ObservationBatchError::DeviceMismatch)
        ));
        assert!(matches!(
            bad_device.row(0),
            Err(ObservationBatchError::DeviceMismatch)
        ));
        assert!(matches!(
            bad_device.clone().replace_rows(Vec::new()),
            Err(ObservationBatchError::DeviceMismatch)
        ));

        // Nested tuple catches inner batch size mismatch even on empty replace_rows
        let bad_nested: Nested = (
            (
                Tensor::zeros([2, 2], &flex),
                Tensor::zeros([3, 1], (&flex, DType::U8)),
            ),
            Tensor::from_data([[true], [false]], &flex),
        );
        assert!(matches!(
            bad_nested.replace_rows(Vec::new()),
            Err(ObservationBatchError::BatchSizeMismatch {
                expected: 2,
                actual: 3
            })
        ));

        // 4-tuple mismatch in the last field (D)
        type Quad = (Tensor<2>, Tensor<2, Int>, Tensor<2, Bool>, Tensor<2>);
        let bad_quad: Quad = (
            Tensor::zeros([2, 1], &flex),
            Tensor::zeros([2, 1], (&flex, DType::U8)),
            Tensor::from_data([[true], [false]], &flex),
            Tensor::zeros([3, 1], &flex),
        );
        assert!(matches!(
            bad_quad.row(0),
            Err(ObservationBatchError::BatchSizeMismatch {
                expected: 2,
                actual: 3
            })
        ));

        // is_on_device / item_is_on_device recursively check every field
        assert!(!bad_device.is_on_device(&flex));
        assert!(!bad_device.is_on_device(&ndarray));
        assert!(!Pair::item_is_on_device(
            &(
                Tensor::zeros([2], &flex),
                Tensor::zeros([1], (&ndarray, DType::U8)),
            ),
            &flex
        ));
        let nested_mixed_device: Nested = (
            (
                Tensor::zeros([2, 2], &flex),
                Tensor::zeros([2, 1], (&ndarray, DType::U8)),
            ),
            Tensor::from_data([[true], [false]], &flex),
        );
        assert!(!nested_mixed_device.is_on_device(&flex));

        // Empty select on a tuple with a quantized field returns UnsupportedDType instead of panicking
        let quantized = Tensor::<2>::from_data([[1.0f32, 2.0], [3.0, 4.0]], &flex)
            .quantize_dynamic(&burn::tensor::quantization::QuantScheme::default());
        let quantized_pair: Pair = (
            quantized,
            Tensor::from_data([[1u8], [2]], (&flex, DType::U8)),
        );
        for index_dtype in [DType::U8, DType::I64] {
            assert!(matches!(
                quantized_pair
                    .clone()
                    .select(Tensor::empty([0], (&flex, index_dtype))),
                Err(ObservationBatchError::UnsupportedDType {
                    dtype: DType::QFloat(_)
                })
            ));
        }
    }

    #[test]
    fn nested_tuple_round_trip_works() {
        type Nested = ((Tensor<2>, Tensor<2, Int>), Tensor<2, Bool>);
        let device = Device::flex();
        let batch = Nested::stack(vec![
            (
                (
                    Tensor::from_data([1.0f32, 2.0], &device),
                    Tensor::from_data([10u8], (&device, DType::U8)),
                ),
                Tensor::from_data([true], &device),
            ),
            (
                (
                    Tensor::from_data([3.0f32, 4.0], &device),
                    Tensor::from_data([20u8], (&device, DType::U8)),
                ),
                Tensor::from_data([false], &device),
            ),
        ])
        .unwrap();
        assert!(batch.is_on_device(&device));
        assert_eq!(
            batch.item_shape(),
            Shape::Tuple(vec![
                Shape::Tuple(vec![Shape::Leaf(vec![2]), Shape::Leaf(vec![1])]),
                Shape::Leaf(vec![1]),
            ])
        );
        let sliced = batch.slice_rows(0..1).unwrap();
        let combined = Nested::cat(vec![batch.clone(), sliced]).unwrap();
        let selected = combined
            .select(Tensor::from_data([2i32, 1], &device))
            .unwrap();
        assert_eq!(
            selected.0.0.try_to_vec_as::<f32>().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(selected.0.1.try_to_vec_as::<u8>().unwrap(), vec![10, 20]);
        assert_eq!(
            selected.1.into_data().try_to_vec::<bool>().unwrap(),
            vec![true, false]
        );
    }

    #[test]
    fn tuple12_batch_and_last_field_validation_work() {
        type Tuple12 = (
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2>,
            Tensor<2, Int>,
        );
        let device = Device::flex();
        let make_item = |v: f32, tag: u8| {
            (
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([v], &device),
                Tensor::from_data([tag], (&device, DType::U8)),
            )
        };
        let batch = Tuple12::stack(vec![make_item(1.0, 7), make_item(2.0, 9)]).unwrap();
        assert_eq!(batch.batch_size(), 2);
        assert_eq!(batch.item_shape().as_tuple().unwrap().len(), 12);
        let row = batch.row(1).unwrap();
        assert_eq!(row.11.try_to_vec_as::<u8>().unwrap(), vec![9]);
    }

    #[test]
    fn zeros_like_and_assign_rows_preserve_mixed_dtypes_and_validate_inputs() {
        type Mixed = (Tensor<3, Int>, Tensor<2>, Tensor<2, Bool>);
        let device = Device::flex();
        let sample: Mixed = (
            Tensor::<3, Int>::from_data([[[1u8, 2], [3, 4]]], (&device, DType::U8)),
            Tensor::<2>::from_data([[1.5f64, 2.5]], (&device, DType::F64)),
            Tensor::<2, Bool>::from_data([[true, false]], &device),
        );

        let mut storage = sample.zeros_like(4, &device).unwrap();
        assert_eq!(storage.batch_size(), 4);
        assert_eq!(storage.item_shape(), sample.item_shape());
        assert_eq!(storage.0.dtype(), DType::U8);
        assert_eq!(storage.1.dtype(), DType::F64);
        assert!(storage.is_on_device(&device.clone().without_autodiff()));

        let update: Mixed = (
            Tensor::<3, Int>::from_data(
                [[[5u8, 6], [7, 8]], [[9, 10], [11, 12]]],
                (&device, DType::U8),
            )
            .without_autodiff(),
            Tensor::<2>::from_data([[3.0f64, 4.0], [5.0, 6.0]], (&device, DType::F64))
                .without_autodiff(),
            Tensor::<2, Bool>::from_data([[false, true], [true, true]], &device).without_autodiff(),
        );
        storage.assign_rows(1..3, update).unwrap();

        assert_eq!(
            storage.row(0).unwrap().0.try_to_vec_as::<u8>().unwrap(),
            vec![0, 0, 0, 0]
        );
        assert_eq!(
            storage.row(1).unwrap().0.try_to_vec_as::<u8>().unwrap(),
            vec![5, 6, 7, 8]
        );
        assert_eq!(
            storage.row(2).unwrap().1.try_to_vec_as::<f64>().unwrap(),
            vec![5.0, 6.0]
        );
        assert_eq!(
            storage.row(2).unwrap().2.try_to_vec_as::<bool>().unwrap(),
            vec![true, true]
        );

        let empty = sample.zeros_like(0, &device).unwrap();
        storage.assign_rows(2..2, empty).unwrap();

        assert!(matches!(
            storage.assign_rows(3..5, sample.zeros_like(2, &device).unwrap()),
            Err(ObservationBatchError::IndexOutOfBounds { .. })
        ));
        assert!(matches!(
            storage.assign_rows(0..2, sample.zeros_like(1, &device).unwrap()),
            Err(ObservationBatchError::BatchSizeMismatch {
                expected: 2,
                actual: 1
            })
        ));
        let storage_device = device.without_autodiff();
        let wrong_dtype: Mixed = (
            Tensor::<3, Int>::zeros([1, 2, 2], (&storage_device, DType::I32)),
            Tensor::<2>::zeros([1, 2], (&storage_device, DType::F64)),
            Tensor::<2, Bool>::zeros([1, 2], &storage_device),
        );
        assert!(matches!(
            storage.assign_rows(0..1, wrong_dtype),
            Err(ObservationBatchError::DTypeMismatch {
                expected: DType::U8,
                actual: DType::I32,
                ..
            })
        ));
        let wrong_shape: Mixed = (
            Tensor::<3, Int>::zeros([1, 1, 2], (&storage_device, DType::U8)),
            Tensor::<2>::zeros([1, 2], (&storage_device, DType::F64)),
            Tensor::<2, Bool>::zeros([1, 2], &storage_device),
        );
        assert!(matches!(
            storage.assign_rows(0..1, wrong_shape),
            Err(ObservationBatchError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn tuple_assign_rows_is_atomic_when_later_field_fails() {
        type Nested = (Tensor<2, Int>, (Tensor<2>, Tensor<2, Int>));
        let device = Device::flex();
        let storage_device = device.clone().without_autodiff();
        let sample: Nested = (
            Tensor::<2, Int>::from_data([[1u8, 2]], (&storage_device, DType::U8)),
            (
                Tensor::<2>::from_data([[1.0f64, 2.0]], (&storage_device, DType::F64)),
                Tensor::<2, Int>::from_data([[10i64]], (&storage_device, DType::I64)),
            ),
        );
        let mut storage = sample.zeros_like(2, &device).unwrap();
        let initial: Nested = (
            Tensor::<2, Int>::from_data([[11u8, 12], [13, 14]], (&storage_device, DType::U8)),
            (
                Tensor::<2>::from_data([[1.0f64, 2.0], [3.0, 4.0]], (&storage_device, DType::F64)),
                Tensor::<2, Int>::from_data([[100i64], [200]], (&storage_device, DType::I64)),
            ),
        );
        storage.assign_rows(0..2, initial).unwrap();

        // Field 0 is valid with distinct values, but nested field 1.1 has the wrong dtype.
        let bad_later_dtype: Nested = (
            Tensor::<2, Int>::from_data([[99u8, 98]], (&storage_device, DType::U8)),
            (
                Tensor::<2>::from_data([[9.0f64, 8.0]], (&storage_device, DType::F64)),
                Tensor::<2, Int>::from_data([[7i32]], (&storage_device, DType::I32)),
            ),
        );
        assert!(matches!(
            storage.assign_rows(0..1, bad_later_dtype),
            Err(ObservationBatchError::DTypeMismatch {
                expected: DType::I64,
                actual: DType::I32,
                ..
            })
        ));
        assert_eq!(
            storage.row(0).unwrap().0.try_to_vec_as::<u8>().unwrap(),
            vec![11, 12]
        );
        assert_eq!(
            storage.row(0).unwrap().1.0.try_to_vec_as::<f64>().unwrap(),
            vec![1.0, 2.0]
        );

        // Field 0 is valid, but nested field 1.0 has the wrong shape.
        let bad_later_shape: Nested = (
            Tensor::<2, Int>::from_data([[77u8, 76]], (&storage_device, DType::U8)),
            (
                Tensor::<2>::from_data([[9.0f64]], (&storage_device, DType::F64)),
                Tensor::<2, Int>::from_data([[7i64]], (&storage_device, DType::I64)),
            ),
        );
        assert!(matches!(
            storage.assign_rows(0..1, bad_later_shape),
            Err(ObservationBatchError::ShapeMismatch { .. })
        ));
        assert_eq!(
            storage.row(0).unwrap().0.try_to_vec_as::<u8>().unwrap(),
            vec![11, 12]
        );
    }

    #[test]
    fn tuple_assign_rows_is_atomic_when_later_custom_field_fails() {
        #[derive(Clone, Debug)]
        struct CustomFloatBatch(Tensor<2>);

        impl ObservationBatch for CustomFloatBatch {
            type Item = Tensor<1>;

            fn stack(items: Vec<Self::Item>) -> Result<Self, ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::stack(items).map(Self)
            }

            fn cat(batches: Vec<Self>) -> Result<Self, ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::cat(
                    batches.into_iter().map(|batch| batch.0).collect(),
                )
                .map(Self)
            }

            /// Selects rows indexed by `[indices_len]`.
            fn select(self, indices: Tensor<1, Int>) -> Result<Self, ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::select(self.0, indices).map(Self)
            }

            fn slice_rows(&self, range: Range<usize>) -> Result<Self, ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::slice_rows(&self.0, range).map(Self)
            }

            fn row(&self, index: usize) -> Result<Self::Item, ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::row(&self.0, index)
            }

            fn replace_rows(
                self,
                replacements: Vec<(usize, Self::Item)>,
            ) -> Result<Self, ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::replace_rows(self.0, replacements).map(Self)
            }

            fn zeros_like(
                &self,
                batch_size: usize,
                device: &Device,
            ) -> Result<Self, ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::zeros_like(&self.0, batch_size, device).map(Self)
            }

            fn validate_assign_rows(
                &self,
                range: &Range<usize>,
                values: &Self,
            ) -> Result<(), ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::validate_assign_rows(&self.0, range, &values.0)
            }

            fn validate_dtypes_match(&self, other: &Self) -> Result<(), ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::validate_dtypes_match(&self.0, &other.0)
            }

            fn assign_rows(
                &mut self,
                range: Range<usize>,
                values: Self,
            ) -> Result<(), ObservationBatchError> {
                <Tensor<2> as ObservationBatch>::assign_rows(&mut self.0, range, values.0)
            }

            fn batch_size(&self) -> usize {
                <Tensor<2> as ObservationBatch>::batch_size(&self.0)
            }

            fn item_shape(&self) -> Shape {
                <Tensor<2> as ObservationBatch>::item_shape(&self.0)
            }

            fn device(&self) -> Device {
                <Tensor<2> as ObservationBatch>::device(&self.0)
            }

            fn item_is_on_device(item: &Self::Item, device: &Device) -> bool {
                <Tensor<2> as ObservationBatch>::item_is_on_device(item, device)
            }

            fn to_device(self, device: &Device) -> Self {
                Self(<Tensor<2> as ObservationBatch>::to_device(self.0, device))
            }

            fn without_autodiff(self) -> Self {
                Self(<Tensor<2> as ObservationBatch>::without_autodiff(self.0))
            }
        }

        let device = Device::flex();
        let storage_device = device.clone().without_autodiff();
        let initial = (
            Tensor::<2, Int>::from_data([[11i64, 12], [13, 14]], (&storage_device, DType::I64)),
            CustomFloatBatch(Tensor::<2>::from_data(
                [[1.0f64, 2.0], [3.0, 4.0]],
                (&storage_device, DType::F64),
            )),
        );
        let mut storage = initial.zeros_like(2, &device).unwrap();
        storage.assign_rows(0..2, initial).unwrap();

        // Field 0 is a valid I64 row with distinct values, but the later custom field has F32 instead of F64.
        let bad_custom_dtype = (
            Tensor::<2, Int>::from_data([[99i64, 98]], (&storage_device, DType::I64)),
            CustomFloatBatch(Tensor::<2>::from_data(
                [[9.0f32, 8.0]],
                (&storage_device, DType::F32),
            )),
        );
        assert!(matches!(
            storage.assign_rows(0..1, bad_custom_dtype),
            Err(ObservationBatchError::DTypeMismatch {
                expected: DType::F64,
                actual: DType::F32,
                ..
            })
        ));
        assert_eq!(
            storage.row(0).unwrap().0.try_to_vec_as::<i64>().unwrap(),
            vec![11, 12]
        );
        assert_eq!(
            storage.row(0).unwrap().1.try_to_vec_as::<f64>().unwrap(),
            vec![1.0, 2.0]
        );
    }
}
