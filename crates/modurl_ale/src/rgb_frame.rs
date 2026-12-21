use burn_std::{AccessError, AccessPolicy, AllocationProperty, Bytes, MemoryFacts, MemoryProvider};
use std::{
    mem::MaybeUninit,
    sync::{Arc, OnceLock},
};

struct RgbFrame {
    pixels: Vec<u8>,
    palette: Arc<[u32; 256]>,
    rgb: OnceLock<Vec<[MaybeUninit<u8>; 3]>>,
}

impl RgbFrame {
    fn materialize(&self, policy: AccessPolicy) -> Result<&[[MaybeUninit<u8>; 3]], AccessError> {
        if self.rgb.get().is_none() && !policy.copy_allowed() {
            return Err(AccessError::WouldCopy);
        }
        Ok(self.rgb.get_or_init(|| {
            self.pixels
                .iter()
                .map(|&index| {
                    let color = self.palette[usize::from(index)];
                    [(color >> 16) as u8, (color >> 8) as u8, color as u8].map(MaybeUninit::new)
                })
                .collect()
        }))
    }
}

impl MemoryProvider for RgbFrame {
    fn facts(&self) -> MemoryFacts {
        MemoryFacts {
            align_bytes: std::mem::align_of::<u8>(),
            capacity_bytes: self.pixels.len() * 3,
            property: AllocationProperty::Other,
            may_alias_mutable_storage: false,
            detach_align_bytes: None,
        }
    }

    fn provide(&self, policy: AccessPolicy) -> Result<&[MaybeUninit<u8>], AccessError> {
        Ok(self.materialize(policy)?.as_flattened())
    }

    unsafe fn provide_mut(
        &mut self,
        policy: AccessPolicy,
    ) -> Result<&mut [MaybeUninit<u8>], AccessError> {
        self.materialize(policy)?;
        let Some(rgb) = self.rgb.get_mut() else {
            unreachable!("RGB data was initialized before mutable access");
        };
        Ok(rgb.as_flattened_mut())
    }
}

/// Captures indexed pixels `[pixel_count]` and a palette `[256]` as interleaved RGB bytes `[pixel_count * 3]`.
/// Owns the pixels and retains an immutable palette. Conversion occurs on the first read or write.
pub(crate) fn snapshot(pixels: Vec<u8>, palette: Arc<[u32; 256]>) -> Bytes {
    let len = pixels.len() * 3;
    let frame = RgbFrame {
        pixels,
        palette,
        rgb: OnceLock::new(),
    };
    // SAFETY: Both accessors expose the same len initialized RGB bytes. The provider owns the
    // buffer and never detaches, splits, or shares its storage.
    unsafe { Bytes::from_provider(Box::new(frame), len) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_std::{Reader, Writer};

    #[test]
    fn metadata_does_not_convert_pixels_and_reads_match_rgb_order() {
        let mut palette = [0; 256];
        palette[1] = 0x00123456;
        palette[255] = 0x00abcdef;
        let bytes = snapshot(vec![1, 255, 0], Arc::new(palette));
        assert_eq!(bytes.len(), 9);
        assert_eq!(bytes.capacity(), 9);
        assert_eq!(bytes.align(), 1);
        assert_eq!(bytes.property(), AllocationProperty::Other);
        assert!(!bytes.may_alias_mutable_storage());
        assert!(matches!(
            bytes.read(Reader::new().no_copy()),
            Err(AccessError::WouldCopy)
        ));
        assert_eq!(
            bytes.read(Reader::new()).unwrap(),
            [0x12, 0x34, 0x56, 0xab, 0xcd, 0xef, 0, 0, 0]
        );
        assert_eq!(bytes.read(Reader::new().no_copy()).unwrap().len(), 9);
    }

    #[test]
    fn snapshots_keep_their_palette_and_mutations_do_not_change_clones() {
        let mut palette = Arc::new([0x00123456; 256]);
        let mut bytes = snapshot(vec![0, 1], palette.clone());
        Arc::make_mut(&mut palette)[0] = 0x00ffffff;
        assert!(matches!(
            bytes.write(Writer::new().no_copy()),
            Err(AccessError::WouldCopy)
        ));
        assert_eq!(
            bytes.read(Reader::new()).unwrap(),
            [0x12, 0x34, 0x56, 0x12, 0x34, 0x56]
        );
        let copy = bytes.clone();
        assert!(!bytes.may_alias_mutable_storage());
        assert!(!copy.may_alias_mutable_storage());
        bytes.write(Writer::new().no_copy()).unwrap()[0] = 99;
        assert_eq!(copy.read(Reader::new()).unwrap()[0], 0x12);
        assert_eq!(bytes.read(Reader::new()).unwrap()[0], 99);
    }

    #[test]
    fn concurrent_reads_initialize_one_stable_snapshot() {
        let bytes = Arc::new(snapshot(vec![7; 128], Arc::new([0x00abcdef; 256])));
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let bytes = &bytes;
                scope.spawn(move || {
                    assert_eq!(
                        bytes.read(Reader::new()).unwrap(),
                        [0xab, 0xcd, 0xef].repeat(128)
                    );
                });
            }
        });
        assert_eq!(bytes.read(Reader::new().no_copy()).unwrap().len(), 384);
    }

    #[test]
    fn tensor_construction_and_metadata_preserve_deferred_conversion() {
        use burn::tensor::{DType, Device, Int, Tensor, TensorData};
        let bytes = snapshot(vec![0, 7], Arc::new([0x00123456; 256]));
        let tensor = Tensor::<3, Int>::from_data(
            TensorData::from_bytes(bytes, [1, 2, 3], DType::U8),
            (&Device::flex(), DType::U8),
        );
        assert_eq!(tensor.dims(), [1, 2, 3]);
        assert_eq!(tensor.dtype(), DType::U8);
        let data = tensor.into_data();
        assert!(matches!(
            data.bytes().read(Reader::new().no_copy()),
            Err(AccessError::WouldCopy)
        ));
        assert_eq!(
            data.try_to_vec::<u8>().unwrap(),
            [0x12, 0x34, 0x56, 0x12, 0x34, 0x56]
        );
    }

    #[test]
    fn empty_snapshot_has_no_rgb_bytes() {
        let bytes = snapshot(Vec::new(), Arc::new([0; 256]));
        assert_eq!(bytes.len(), 0);
        assert!(bytes.read(Reader::new()).unwrap().is_empty());
    }
}
