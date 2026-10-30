//! Packing of dense element data into one blob.
//!
//! `dense<[1, 2, ..., 1000000]>` must not become a million attribute nodes: the elements are
//! packed little endian into one uniqued byte blob and the attribute keeps only its id.

use super::{
    attr::{AttrValue, DenseData, ElemKind},
    context::Context,
    ids::{AttrId, TypeId},
    loc::TokenSpanIndex,
};

/// Packs `bits`-wide integers (`bits` in 1..=64, stored in `ceil(bits / 8)` bytes each).
pub fn pack_ints(
    ctx: &Context,
    bits: u32,
    values: impl ExactSizeIterator<Item = i64>,
) -> DenseData {
    debug_assert!((1..=64).contains(&bits));
    let width = bits.div_ceil(8) as usize;
    let count = values.len() as u64;
    let mut bytes = Vec::with_capacity(width * values.len());
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes()[..width]);
    }
    DenseData::Packed {
        kind: ElemKind::Int,
        bits,
        count,
        blob: ctx.intern_blob(bytes),
    }
}

/// Packs 32 or 64 bit floats.
pub fn pack_floats(
    ctx: &Context,
    bits: u32,
    values: impl ExactSizeIterator<Item = f64>,
) -> DenseData {
    debug_assert!(bits == 32 || bits == 64);
    let count = values.len() as u64;
    let mut bytes = Vec::with_capacity((bits as usize / 8) * values.len());
    for v in values {
        if bits == 32 {
            bytes.extend_from_slice(&(v as f32).to_le_bytes());
        } else {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    DenseData::Packed {
        kind: ElemKind::Float,
        bits,
        count,
        blob: ctx.intern_blob(bytes),
    }
}

/// Reads element `i` of packed integer data (sign extended).
pub fn unpack_int(ctx: &Context, data: &DenseData, i: u64) -> Option<i64> {
    let DenseData::Packed {
        kind: ElemKind::Int,
        bits,
        count,
        blob,
    } = data
    else {
        return None;
    };
    if i >= *count {
        return None;
    }
    let width = bits.div_ceil(8) as usize;
    let at = i as usize * width;
    let src = ctx.get_blob(*blob)?.get(at..at + width)?;
    let mut buf = [0u8; 8];
    buf[..width].copy_from_slice(src);
    let raw = i64::from_le_bytes(buf);
    let shift = 64 - bits;
    Some((raw << shift) >> shift)
}

/// Reads element `i` of packed float data.
pub fn unpack_float(ctx: &Context, data: &DenseData, i: u64) -> Option<f64> {
    let DenseData::Packed {
        kind: ElemKind::Float,
        bits,
        count,
        blob,
    } = data
    else {
        return None;
    };
    if i >= *count {
        return None;
    }
    let width = (*bits / 8) as usize;
    let at = i as usize * width;
    let src = ctx.get_blob(*blob)?.get(at..at + width)?;
    match bits {
        32 => Some(f32::from_le_bytes(src.try_into().ok()?) as f64),
        64 => Some(f64::from_le_bytes(src.try_into().ok()?)),
        _ => None,
    }
}

pub fn dense(ctx: &Context, ty: TypeId, data: DenseData) -> AttrId {
    ctx.intern_attr(AttrValue::Dense {
        ty,
        data,
        span: TokenSpanIndex::INVALID,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ints_round_trip_with_sign_extension() {
        let ctx = Context::new();
        let vals = [0i64, 1, -1, 127, -128];
        let data = pack_ints(&ctx, 8, vals.iter().copied());
        for (i, v) in vals.iter().enumerate() {
            assert_eq!(unpack_int(&ctx, &data, i as u64), Some(*v));
        }
        assert_eq!(unpack_int(&ctx, &data, 5), None);
    }

    #[test]
    fn odd_widths_use_minimal_bytes() {
        let ctx = Context::new();
        let data = pack_ints(&ctx, 12, [2047i64, -2048].into_iter());
        let DenseData::Packed { blob, .. } = &data else {
            panic!()
        };
        assert_eq!(ctx.get_blob(*blob).unwrap().len(), 4);
        assert_eq!(unpack_int(&ctx, &data, 0), Some(2047));
        assert_eq!(unpack_int(&ctx, &data, 1), Some(-2048));
    }

    #[test]
    fn a_million_elements_is_one_blob_and_one_attr() {
        let ctx = Context::new();
        let data = pack_ints(&ctx, 32, (0..1_000_000i32).map(|v| (v % 1000) as i64));
        let a = dense(&ctx, TypeId::PENDING, data.clone());
        let b = dense(&ctx, TypeId::PENDING, data);
        assert_eq!(a, b, "identical data is uniqued");
        assert_eq!(ctx.blobs.len(), 1);
    }

    #[test]
    fn floats_pack() {
        let ctx = Context::new();
        let DenseData::Packed { blob, count, .. } =
            pack_floats(&ctx, 32, [1.5f64, -2.0].into_iter())
        else {
            panic!()
        };
        assert_eq!(count, 2);
        let b = ctx.get_blob(blob).unwrap();
        assert_eq!(f32::from_le_bytes(b[..4].try_into().unwrap()), 1.5);
    }
}
