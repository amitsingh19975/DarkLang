//! The ops of `tosa` that took hardware to name: `matmul_t`, `row_gather`, the block scaled ones (`matmul_t_block_scaled`, `conv2d_block_scaled`,
//! `cast_from_block_scaled`, `row_gather_block_scaled`) and the pools whose kernel, stride and padding are operands (`avg_pool2d_adaptive`,
//! `max_pool2d_adaptive`). The pools with attributes share the one lowering ([`pool`]), which takes `pad`.
//!
//! * `matmul_t a, b`: `out[.., h, w] = sum over c of (a[.., h, c] - a_zp) * (b[.., w, c] - b_zp)`: `b` is `[.., W, C]`, the leading (batch) dimensions
//!   are aligned from the right and an absent or size 1 one is broadcast. The zero points are read when the elements are integers.
//! * `row_gather values[N, K, C], indices[N, W], row_count`: `out[n, w * row_count + r, c] = values[n, indices[n, w] + r, c]`.
//! * A block scaled tensor is two tensors: the data, and one scale for every `block_size` consecutive elements of its last dimension (`f8E8M0FNU`
//!   scales, a power of two each); the value of an element is the data times the scale of its block, taken in the type of the result. The only
//!   block size is 32 (`block_size = BLOCK_SIZE_32`, or `block_size BLOCK_SIZE_32`, or the number).
//! * Pools: the window is `kernel`, each step `stride`, `pad` is `[top, bottom, left, right]`. A max takes the largest valid element; an average
//!   divides the sum of the valid elements by how many there are (the padding is not counted, as TOSA says). The average is of floats; the zero
//!   points of the adaptive form are taken to be zero.
//! * `custom` names an operation of a backend: it has no meaning here, and is reported (`E240`).

use super::{
    Body, Rw, and, cast, ext, fold, fold_nd, generate, generate_value, ibin, is_float, operands_of, pick, scalar, size_of, static_ints, tap, tbin,
    tensor,
};
use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, TypeId, ValueId},
        types::Dim,
    },
    rewrite::OpSpec,
};

pub(super) fn patterns(set: &mut crate::parser::rewrite::PatternSet) {
    set.on("tosa.matmul_t").named("tosa-to-tensor").run(matmul_t);
    set.on("tosa.row_gather").named("tosa-to-tensor").run(row_gather);
    set.on("tosa.row_gather_block_scaled").named("tosa-to-tensor").run(row_gather_block_scaled);
    set.on("tosa.matmul_t_block_scaled").named("tosa-to-tensor").run(matmul_t_block_scaled);
    set.on("tosa.conv2d_block_scaled").named("tosa-to-tensor").run(conv2d_block_scaled);
    set.on("tosa.cast_from_block_scaled").named("tosa-to-tensor").run(cast_from_block_scaled);
    set.on("tosa.avg_pool2d_adaptive").named("tosa-to-tensor").run(|rw, op| adaptive_pool(rw, op, false));
    set.on("tosa.max_pool2d_adaptive").named("tosa-to-tensor").run(|rw, op| adaptive_pool(rw, op, true));
}

/// The block size of `block_size`: `BLOCK_SIZE_32`, `32`.
fn block_size(rw: &Rw, op: OpId) -> Option<i64> {
    let word = |s: &str| s.rsplit('_').next().and_then(|n| n.parse::<i64>().ok());
    match rw.m().attr(op, "block_size")? {
        AttrValue::Id(id, _) => word(rw.module().get_ident(*id)),
        AttrValue::Str(id, _) => word(rw.module().get_string(*id)),
        AttrValue::Int(id, _) => rw.module().integer(*id)?.to_i64(),
        AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value)? {
            AttrValue::Int(id, _) => rw.module().integer(*id)?.to_i64(),
            _ => None,
        },
        _ => None,
    }
}

/// The position along a batch dimension of `t` for the output's batch position `at`: 0 where `t` has size 1 and the output does not.
fn aligned(b: &mut Body, dims: &[Dim], out: &[Dim], batch: &[ValueId]) -> Vec<ValueId> {
    let (n, k) = (dims.len().saturating_sub(2), out.len().saturating_sub(2));
    (0..n)
        .map(|i| {
            let j = k - n + i;
            if matches!(dims[i], Dim::Fixed(1)) && !matches!(out[j], Dim::Fixed(1)) { b.index_const(0) } else { batch[j] }
        })
        .collect()
}

fn matmul_t(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let (a, bm) = (*operands.first()?, *operands.get(1)?);
    let (a_dims, elem) = tensor(rw, a)?;
    let (b_dims, _) = tensor(rw, bm)?;
    let (_, out_elem) = tensor(rw, *rw.results(op).first()?)?;
    let float = is_float(rw, out_elem);
    let zero_points = (!float).then(|| (operands.get(2).copied(), operands.get(3).copied()));
    generate(rw, op, a, move |b, ivs, out| {
        let rank = ivs.len();
        let (h, w) = (ivs[rank - 2], ivs[rank - 1]);
        let batch_a = aligned(b, &a_dims, out, ivs);
        let batch_b = aligned(b, &b_dims, out, ivs);
        let count = size_of(b, a, a_dims.len() - 1)?;
        let init = if float { b.float_const(0, 0, out_elem) } else { b.int_const(0, out_elem) };
        let zps = match zero_points {
            Some((Some(az), Some(bz))) => {
                let (x, y) = (scalar(b, az, elem)?, scalar(b, bz, elem)?);
                Some((cast(b, x, elem, out_elem)?, cast(b, y, elem, out_elem)?))
            }
            _ => None,
        };
        fold(b, count, init, out_elem, move |ib, c, acc| {
            let mut at_a = batch_a;
            at_a.extend([h, c]);
            let mut at_b = batch_b;
            at_b.extend([w, c]);
            let (x, y) = (ext(ib, a, &at_a, elem), ext(ib, bm, &at_b, elem));
            let (mut x, mut y) = (cast(ib, x, elem, out_elem)?, cast(ib, y, elem, out_elem)?);
            if let Some((az, bz)) = zps {
                x = tbin(ib, "arith.subi", x, az, out_elem);
                y = tbin(ib, "arith.subi", y, bz, out_elem);
            }
            let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
            let product = tbin(ib, mul, x, y, out_elem);
            Some(tbin(ib, add, acc, product, out_elem))
        })
    })
}

/// One gathered row: `source[n, indices[n, o / rows] + o % rows, c]`.
fn gathered(b: &mut Body, source: ValueId, indices: ValueId, rows: ValueId, n: ValueId, o: ValueId, c: ValueId, elem: TypeId, idx_elem: TypeId) -> ValueId {
    let w = ibin(b, "arith.divui", o, rows);
    let r = ibin(b, "arith.remui", o, rows);
    let raw = b.make(OpSpec::new("tensor.extract").operands(&[indices, n, w]).result(idx_elem));
    let index = b.index;
    let start = b.make(OpSpec::new("arith.index_cast").operand(raw).result(index));
    let k = ibin(b, "arith.addi", start, r);
    ext(b, source, &[n, k, c], elem)
}

/// The number of rows of `row_count` (a tensor of one `i32`) as an index.
fn rows_of(b: &mut Body, row_count: ValueId) -> Option<ValueId> {
    let (_, e) = tensor(b.rw, row_count)?;
    let count = scalar(b, row_count, e)?;
    let index = b.index;
    Some(b.make(OpSpec::new("arith.index_cast").operand(count).result(index)))
}

fn row_gather(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let [values, indices, row_count] = <[ValueId; 3]>::try_from(operands).ok()?;
    let (_, elem) = tensor(rw, values)?;
    let (_, idx_elem) = tensor(rw, indices)?;
    generate(rw, op, values, move |b, ivs, _| {
        let [n, o, c] = <[ValueId; 3]>::try_from(ivs.to_vec()).ok()?;
        let rows = rows_of(b, row_count)?;
        Some(gathered(b, values, indices, rows, n, o, c, elem, idx_elem))
    })
}

/// `row_gather_block_scaled values…, indices, row_count`: each of the values (the data, then the scales) is gathered by the same rows.
fn row_gather_block_scaled(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let [values @ .., indices, row_count] = operands.as_slice() else { return None };
    let (indices, row_count) = (*indices, *row_count);
    let results = rw.results(op);
    if values.len() != results.len() || values.is_empty() {
        return None;
    }
    let (_, idx_elem) = tensor(rw, indices)?;
    let mut made = Vec::new();
    for (&source, &result) in values.iter().zip(&results) {
        let (_, elem) = tensor(rw, source)?;
        let value = generate_value(rw, op, result, source, move |b, ivs, _| {
            let [n, o, c] = <[ValueId; 3]>::try_from(ivs.to_vec()).ok()?;
            let rows = rows_of(b, row_count)?;
            Some(gathered(b, source, indices, rows, n, o, c, elem, idx_elem))
        })?;
        made.push(value);
    }
    rw.replace(op, &made)
}

/// The element `t[at]` taken to `out_elem`.
fn element(b: &mut Body, t: ValueId, at: &[ValueId], from: TypeId, out_elem: TypeId) -> Option<ValueId> {
    let v = ext(b, t, at, from);
    cast(b, v, from, out_elem)
}

/// The data times the scale of its block, in `out_elem`: `data[at]` and the scale at `at` with its last position divided by the block size.
fn scaled(b: &mut Body, data: ValueId, scale: ValueId, at: &[ValueId], block: i64, out_elem: TypeId) -> Option<ValueId> {
    let (_, data_elem) = tensor(b.rw, data)?;
    let (_, scale_elem) = tensor(b.rw, scale)?;
    let x = element(b, data, at, data_elem, out_elem)?;
    let mut at_scale = at.to_vec();
    let size = b.index_const(block);
    let last = at_scale.last_mut()?;
    *last = ibin(b, "arith.divui", *last, size);
    let s = element(b, scale, &at_scale, scale_elem, out_elem)?;
    Some(tbin(b, "arith.mulf", x, s, out_elem))
}

fn matmul_t_block_scaled(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let [a_data, a_scale, b_data, b_scale] = <[ValueId; 4]>::try_from(operands).ok()?;
    let block = block_size(rw, op)?;
    let (_, out_elem) = tensor(rw, *rw.results(op).first()?)?;
    let (b_dims, _) = tensor(rw, b_data)?;
    // the batch of B is broadcast when it is 1
    let broadcast = matches!(b_dims.first(), Some(Dim::Fixed(1)));
    generate(rw, op, a_data, move |b, ivs, _| {
        let [n, h, w] = <[ValueId; 3]>::try_from(ivs.to_vec()).ok()?;
        let nb = if broadcast { b.index_const(0) } else { n };
        let count = size_of(b, a_data, 2)?;
        let init = b.float_const(0, 0, out_elem);
        fold(b, count, init, out_elem, move |ib, c, acc| {
            let x = scaled(ib, a_data, a_scale, &[n, h, c], block, out_elem)?;
            let y = scaled(ib, b_data, b_scale, &[nb, w, c], block, out_elem)?;
            let product = tbin(ib, "arith.mulf", x, y, out_elem);
            Some(tbin(ib, "arith.addf", acc, product, out_elem))
        })
    })
}

fn conv2d_block_scaled(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let [input, input_scale, weight, weight_scale, bias, pad, stride, dilation] = <[ValueId; 8]>::try_from(operands).ok()?;
    let block = block_size(rw, op)?;
    let (pad, stride, dilation) = (static_ints(rw, pad)?, static_ints(rw, stride)?, static_ints(rw, dilation)?);
    if pad.len() != 4 || stride.len() != 2 || dilation.len() != 2 {
        return None;
    }
    let (wdims, _) = tensor(rw, weight)?;
    let (kh, kw, ic) = match wdims.as_slice() {
        [_, Dim::Fixed(h), Dim::Fixed(w), Dim::Fixed(c)] => (*h as i64, *w as i64, *c as i64),
        _ => return None,
    };
    let (bias_dims, bias_elem) = tensor(rw, bias)?;
    let bias_one = matches!(bias_dims.first(), Some(Dim::Fixed(1)));
    let (_, out_elem) = tensor(rw, *rw.results(op).first()?)?;
    generate(rw, op, input, move |b, ivs, _| {
        let [n, oy, ox, oc] = <[ValueId; 4]>::try_from(ivs.to_vec()).ok()?;
        let at_bias = if bias_one { b.index_const(0) } else { oc };
        let start = element(b, bias, &[at_bias], bias_elem, out_elem)?;
        let (ih, iw) = (size_of(b, input, 1)?, size_of(b, input, 2)?);
        fold_nd(b, &[kh, kw, ic], start, out_elem, Vec::new(), &move |ib, ks, acc| {
            let (y, inside_y) = tap(ib, oy, stride[0], ks[0], dilation[0], pad[0], ih);
            let (x, inside_x) = tap(ib, ox, stride[1], ks[1], dilation[1], pad[2], iw);
            let inside = and(ib, Some(inside_y), inside_x);
            let value = scaled(ib, input, input_scale, &[n, y, x, ks[2]], block, out_elem)?;
            let weight_value = scaled(ib, weight, weight_scale, &[oc, ks[0], ks[1], ks[2]], block, out_elem)?;
            let product = tbin(ib, "arith.mulf", value, weight_value, out_elem);
            let sum = tbin(ib, "arith.addf", acc, product, out_elem);
            Some(pick(ib, inside, sum, acc, out_elem))
        })
    })
}

fn cast_from_block_scaled(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let [data, scale] = <[ValueId; 2]>::try_from(operands).ok()?;
    let block = block_size(rw, op)?;
    let (_, out_elem) = tensor(rw, *rw.results(op).first()?)?;
    generate(rw, op, data, move |b, ivs, _| scaled(b, data, scale, ivs, block, out_elem))
}

// MARK: Pools

/// A pool over the 4D `input` (`N, H, W, C`): `kernel = [kh, kw]`, `stride = [sh, sw]`, `pad = [top, bottom, left, right]`.
pub(in crate::parser::dialects::tables) fn pool(rw: &mut Rw, op: OpId, input: ValueId, kernel: [i64; 2], stride: [i64; 2], pad: [i64; 4], max: bool) -> Option<()> {
    let (_, elem) = tensor(rw, input)?;
    let float = is_float(rw, elem);
    if !float && !max {
        return None;
    }
    generate(rw, op, input, move |b, ivs, _| {
        let [n, oh, ow, c] = <[ValueId; 4]>::try_from(ivs.to_vec()).ok()?;
        let (ih, iw) = (size_of(b, input, 1)?, size_of(b, input, 2)?);
        let init = if max {
            lowest(b, elem)?
        } else {
            b.float_const(0, 0, elem)
        };
        // the window is walked twice: the sum (or maximum), then the count of valid elements; both in one loop would carry two values
        let kh = b.index_const(kernel[0]);
        let total = fold(b, kh, init, elem, move |hb, i, acc_h| {
            let kw = hb.index_const(kernel[1]);
            fold(hb, kw, acc_h, elem, move |wb, j, acc| {
                let (y, valid_y) = tap(wb, oh, stride[0], i, 1, pad[0], ih);
                let (x, valid_x) = tap(wb, ow, stride[1], j, 1, pad[2], iw);
                let valid = and(wb, Some(valid_y), valid_x);
                let v = ext(wb, input, &[n, y, x, c], elem);
                let name = match (max, float) {
                    (true, true) => "arith.maximumf",
                    (true, false) => "arith.maxsi",
                    _ => "arith.addf",
                };
                let next = tbin(wb, name, acc, v, elem);
                Some(pick(wb, valid, next, acc, elem))
            })
        })?;
        if max {
            return Some(total);
        }
        let one = b.float_const(10, -1, elem);
        let zero = b.float_const(0, 0, elem);
        let kh = b.index_const(kernel[0]);
        let valid_count = fold(b, kh, zero, elem, move |hb, i, acc_h| {
            let kw = hb.index_const(kernel[1]);
            fold(hb, kw, acc_h, elem, move |wb, j, acc| {
                let (_, valid_y) = tap(wb, oh, stride[0], i, 1, pad[0], ih);
                let (_, valid_x) = tap(wb, ow, stride[1], j, 1, pad[2], iw);
                let valid = and(wb, Some(valid_y), valid_x);
                let more = tbin(wb, "arith.addf", acc, one, elem);
                Some(pick(wb, valid, more, acc, elem))
            })
        })?;
        Some(tbin(b, "arith.divf", total, valid_count, elem))
    })
}

/// The most negative number of the type `elem`, which a maximum starts from.
fn lowest(b: &mut Body, elem: TypeId) -> Option<ValueId> {
    use crate::parser::ir::types::Type;
    if let Some(Type::Integer(n)) = b.rw.ctx().get_type(elem.base()) {
        return Some(b.int_const(-(1i128 << (n - 1)), elem));
    }
    let (mantissa, exponent) = match b.rw.ctx().get_type(elem.base())? {
        Type::Float(k) => match (k.width(), k.format().is_none()) {
            (64, _) => (-17976931348623157i64, 292),
            (32, _) => (-34028234663852886, 22),
            (16, _) if format!("{k:?}").contains("BF16") => (-338953138925153547, 21),
            (16, _) => (-65504, 0),
            _ => return None,
        },
        _ => return None,
    };
    Some(b.float_const(mantissa, exponent, elem))
}

/// `avg_pool2d_adaptive` and `max_pool2d_adaptive`: the kernel, stride and padding are shapes that are known where the op is (`tosa.const_shape`).
fn adaptive_pool(rw: &mut Rw, op: OpId, max: bool) -> Option<()> {
    let operands = operands_of(rw, op);
    let (input, [kernel, stride, pad]) = if max {
        (*operands.first()?, <[ValueId; 3]>::try_from(operands.get(1..)?.to_vec()).ok()?)
    } else {
        (*operands.first()?, <[ValueId; 3]>::try_from(operands.get(3..)?.to_vec()).ok()?)
    };
    let (kernel, stride, pad) = (static_ints(rw, kernel)?, static_ints(rw, stride)?, static_ints(rw, pad)?);
    pool(rw, op, input, <[i64; 2]>::try_from(kernel).ok()?, <[i64; 2]>::try_from(stride).ok()?, <[i64; 4]>::try_from(pad).ok()?, max)
}
