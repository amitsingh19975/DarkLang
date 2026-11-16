//! The rest of `tosa` on tensors: `conv3d`, `depthwise_conv2d`, `transpose_conv2d` (with padding), `resize`, `rescale`, `table`, `scatter`, `fft2d`, `rfft2d`,
//! the shape ops (`dim`, `add_shape`, …), the variables (`variable`, `variable_read`, `variable_write`, as a `memref.global`) and the control flow
//! (`cond_if`, `while_loop`, as `scf.index_switch` and `scf.while`).
//!
//! Where TOSA says how the numbers are rounded this follows its pseudocode: `rescale` computes in 64 bits, `resize` is `NEAREST_NEIGHBOR` (the nearer of
//! the two samples, a tie going up) or `BILINEAR` (the weighted sum of the four; an integer input gives the sum before the division by the product of the two
//! numerators, as TOSA says), the transforms are the plain sums of the definition (`fft2d` forward is the one with `-` in the exponent, nothing is divided),
//! and the zero points of the convolutions are taken to be zero. A mode is written as a string (`mode = "BILINEAR"`) or as a word.

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
    },
    rewrite::{OpSpec, PatternSet},
};

mod scaled;

pub(super) use scaled::pool;

use super::tosa::{
    Body, Rw, cast, fold, generate, generate_value, index_binary, int_width, ints, is_float, operands_of, size_of, static_dims, static_ints, tensor,
};


pub(super) fn patterns(set: &mut PatternSet) {
    set.on("tosa.conv3d").named("tosa-to-tensor").run(|rw, op| conv(rw, op, 3, false));
    set.on("tosa.depthwise_conv2d").named("tosa-to-tensor").run(|rw, op| conv(rw, op, 2, true));
    set.on("tosa.transpose_conv2d").named("tosa-to-tensor").run(transpose_conv);
    set.on("tosa.resize").named("tosa-to-tensor").run(resize);
    set.on("tosa.rescale").named("tosa-to-tensor").run(rescale);
    set.on("tosa.table").named("tosa-to-tensor").run(table);
    set.on("tosa.scatter").named("tosa-to-tensor").run(scatter);
    set.on("tosa.fft2d").named("tosa-to-tensor").run(|rw, op| fft(rw, op, false));
    set.on("tosa.rfft2d").named("tosa-to-tensor").run(|rw, op| fft(rw, op, true));
    set.on("tosa.dim").named("tosa-to-tensor").run(dim);
    for name in ["tosa.exp2_shape", "tosa.log2_ceil_shape", "tosa.log2_floor_shape"] {
        set.on(name).named("tosa-to-tensor").run(move |rw, op| unary_shape(rw, op, name));
    }
    set.on("tosa.concat_shape").named("tosa-to-tensor").run(concat_shape);
    set.on("tosa.slice_shape").named("tosa-to-tensor").run(slice_shape);
    set.on("tosa.assert_equal_shape").named("tosa-to-tensor").run(|rw, op| rw.erase(op));
    set.on("tosa.apply_scale").named("tosa-to-tensor").run(apply_scale);
    set.on("tosa.variable").named("tosa-variable").run(variable);
    set.on("tosa.variable_read").named("tosa-variable").run(variable_read);
    set.on("tosa.variable_write").named("tosa-variable").run(variable_write);
    set.on("tosa.cond_if").named("tosa-to-scf").run(cond_if);
    scaled::patterns(set);
    set.on("tosa.while_loop").named("tosa-to-scf").run(while_loop);
}

// MARK: Small builders

fn i1(b: &mut Body) -> TypeId {
    b.rw.ctx().intern_type(Type::Integer(1))
}

fn word_attr(b: &mut Body, text: &str) -> crate::parser::ir::ids::AttrId {
    let id = b.rw.module().intern_string(text);
    b.rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
}

fn cmp(b: &mut Body, predicate: &str, x: ValueId, y: ValueId) -> ValueId {
    let t = i1(b);
    let p = word_attr(b, predicate);
    b.make(OpSpec::new("arith.cmpi").operands(&[x, y]).result(t).attr("predicate", p))
}

fn and(b: &mut Body, x: Option<ValueId>, y: ValueId) -> ValueId {
    match x {
        None => y,
        Some(x) => {
            let t = i1(b);
            b.make(OpSpec::new("arith.andi").operands(&[x, y]).result(t))
        }
    }
}

fn pick(b: &mut Body, c: ValueId, x: ValueId, y: ValueId, ty: TypeId) -> ValueId {
    b.make(OpSpec::new("arith.select").operands(&[c, x, y]).result(ty))
}

fn ext(b: &mut Body, t: ValueId, at: &[ValueId], elem: TypeId) -> ValueId {
    let mut args = vec![t];
    args.extend_from_slice(at);
    b.make(OpSpec::new("tensor.extract").operands(&args).result(elem))
}

fn ibin(b: &mut Body, name: &'static str, x: ValueId, y: ValueId) -> ValueId {
    index_binary(b, name, x, y)
}

fn tbin(b: &mut Body, name: &'static str, x: ValueId, y: ValueId, ty: TypeId) -> ValueId {
    b.make(OpSpec::new(name).operands(&[x, y]).result(ty))
}

/// The text of the attribute `key`: a string or a word.
fn word(rw: &Rw, op: OpId, key: &str) -> Option<String> {
    match rw.m().attr(op, key)? {
        AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
        AttrValue::Id(id, _) => Some(rw.module().get_ident(*id).to_owned()),
        _ => None,
    }
}

fn flag(rw: &Rw, op: OpId, key: &str) -> bool {
    match rw.m().attr(op, key) {
        Some(AttrValue::Bool(v, _)) => *v,
        Some(AttrValue::Typed { value, .. }) => matches!(rw.ctx().get_attr(*value), Some(AttrValue::Bool(true, _))),
        _ => false,
    }
}

/// `value` (an index) as an element of type `elem`.
fn from_index(b: &mut Body, v: ValueId, elem: TypeId) -> ValueId {
    if is_float(b.rw, elem) {
        let i64t = b.rw.ctx().intern_type(Type::Integer(64));
        let n = b.make(OpSpec::new("arith.index_cast").operand(v).result(i64t));
        b.make(OpSpec::new("arith.sitofp").operand(n).result(elem))
    } else {
        b.make(OpSpec::new("arith.index_cast").operand(v).result(elem))
    }
}

/// A scalar tensor (rank 0, or of one element) read as one value.
fn scalar(b: &mut Body, t: ValueId, elem: TypeId) -> Option<ValueId> {
    let (dims, _) = tensor(b.rw, t)?;
    let zero = b.index_const(0);
    let at = vec![zero; dims.len()];
    Some(ext(b, t, &at, elem))
}

/// `body` over every combination of `counts` (a `scf.for` inside a `scf.for`), with the induction variables.
fn fold_nd(b: &mut Body, counts: &[i64], init: ValueId, elem: TypeId, ks: Vec<ValueId>, f: &dyn Fn(&mut Body, &[ValueId], ValueId) -> Option<ValueId>) -> Option<ValueId> {
    let Some((&first, rest)) = counts.split_first() else { return f(b, &ks, init) };
    let n = b.index_const(first);
    fold(b, n, init, elem, move |ib, k, acc| {
        let mut ks = ks;
        ks.push(k);
        fold_nd(ib, rest, acc, elem, ks, f)
    })
}

// MARK: Convolutions

/// The position `o * stride + k * dilation - pad` along an input dimension of `size`, clamped into it, and whether it was inside.
fn tap(b: &mut Body, o: ValueId, stride: i64, k: ValueId, dilation: i64, pad: i64, size: ValueId) -> (ValueId, ValueId) {
    let (s, d, p) = (b.index_const(stride), b.index_const(dilation), b.index_const(pad));
    let a = ibin(b, "arith.muli", o, s);
    let c = ibin(b, "arith.muli", k, d);
    let sum = ibin(b, "arith.addi", a, c);
    let pos = ibin(b, "arith.subi", sum, p);
    // negative is a huge unsigned number: one comparison says inside
    let inside = cmp(b, "ult", pos, size);
    let one = b.index_const(1);
    let last = ibin(b, "arith.subi", size, one);
    (ibin(b, "arith.minui", pos, last), inside)
}

fn many(rw: &Rw, op: OpId, key: &str, n: usize, default: i64) -> Vec<i64> {
    ints(rw, op, key).filter(|v| v.len() == n).unwrap_or_else(|| vec![default; n])
}

/// `tosa.conv3d` (`spatial` 3) and `tosa.depthwise_conv2d`: the sum over the kernel of the input times the weight, plus the bias.
pub(super) fn conv(rw: &mut Rw, op: OpId, spatial: usize, depthwise: bool) -> Option<()> {
    let operands = operands_of(rw, op);
    let (input, weight, bias) = (*operands.first()?, *operands.get(1)?, *operands.get(2)?);
    let pad = many(rw, op, "pad", 2 * spatial, 0);
    let stride = many(rw, op, "stride", spatial, 1);
    let dilation = many(rw, op, "dilation", spatial, 1);
    let (wdims, elem) = tensor(rw, weight)?;
    let w = static_dims(&wdims)?;
    // conv: [oc, k…, ic]; depthwise: [k…, c, m]
    let (kernel, last): (Vec<i64>, i64) = if depthwise { (w.get(..spatial)?.to_vec(), *w.get(spatial + 1)?) } else { (w.get(1..1 + spatial)?.to_vec(), *w.get(1 + spatial)?) };
    let float = is_float(rw, elem);
    let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
    let (bias_dims, _) = tensor(rw, bias)?;
    let bias_one = matches!(bias_dims.first(), Some(Dim::Fixed(1)));
    let mut counts = kernel.clone();
    if !depthwise {
        counts.push(last);
    }
    generate(rw, op, input, move |b, ivs, _| {
        let n = ivs[0];
        let o: Vec<ValueId> = ivs[1..1 + spatial].to_vec();
        let oc = ivs[1 + spatial];
        let at_bias = if bias_one && !depthwise { b.index_const(0) } else { oc };
        let init = ext(b, bias, &[at_bias], elem);
        let sizes: Vec<ValueId> = (0..spatial).map(|d| size_of(b, input, 1 + d)).collect::<Option<_>>()?;
        // the input channel and the multiplier of a depthwise output channel
        let (c, m) = if depthwise {
            let mm = b.index_const(last);
            (ibin(b, "arith.divui", oc, mm), ibin(b, "arith.remui", oc, mm))
        } else {
            (oc, oc)
        };
        fold_nd(b, &counts, init, elem, Vec::new(), &move |ib, ks, acc| {
            let mut at = vec![n];
            let mut inside = None;
            for d in 0..spatial {
                let (p, v) = tap(ib, o[d], stride[d], ks[d], dilation[d], pad[2 * d], sizes[d]);
                at.push(p);
                inside = Some(and(ib, inside, v));
            }
            let mut at_w = vec![];
            if depthwise {
                at.push(c);
                at_w.extend_from_slice(&ks[..spatial]);
                at_w.push(c);
                at_w.push(m);
            } else {
                at.push(ks[spatial]);
                at_w.push(oc);
                at_w.extend_from_slice(ks);
            }
            let x = ext(ib, input, &at, elem);
            let k = ext(ib, weight, &at_w, elem);
            let product = tbin(ib, mul, x, k, elem);
            let sum = tbin(ib, add, acc, product, elem);
            Some(pick(ib, inside?, sum, acc, elem))
        })
    })
}

/// `tosa.transpose_conv2d`: every input element scatters its weights over the output; each output element is gathered from the inputs that reach it.
fn transpose_conv(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let (input, weight, bias) = (*operands.first()?, *operands.get(1)?, *operands.get(2)?);
    let out_pad = many(rw, op, "out_pad", 4, 0);
    let stride = many(rw, op, "stride", 2, 1);
    let (wdims, elem) = tensor(rw, weight)?;
    let [_, kh, kw, ic] = <[i64; 4]>::try_from(static_dims(&wdims)?).ok()?;
    let float = is_float(rw, elem);
    let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
    let (bias_dims, _) = tensor(rw, bias)?;
    let bias_one = matches!(bias_dims.first(), Some(Dim::Fixed(1)));
    generate(rw, op, input, move |b, ivs, _| {
        let [n, oy, ox, oc] = <[ValueId; 4]>::try_from(ivs.to_vec()).ok()?;
        let o = [oy, ox];
        let at_bias = if bias_one { b.index_const(0) } else { oc };
        let init = ext(b, bias, &[at_bias], elem);
        let sizes = [size_of(b, input, 1)?, size_of(b, input, 2)?];
        fold_nd(b, &[kh, kw, ic], init, elem, Vec::new(), &move |ib, ks, acc| {
            let mut at = vec![n];
            let mut inside = None;
            for d in 0..2 {
                let (s, p) = (ib.index_const(stride[d]), ib.index_const(out_pad[2 * d]));
                // the input position this output position is reached from by tap `ks[d]`
                let t = ibin(ib, "arith.subi", o[d], p);
                let num = ibin(ib, "arith.subi", t, ks[d]);
                let reach = ibin(ib, "arith.muli", sizes[d], s);
                let in_range = cmp(ib, "ult", num, reach);
                let rem = ibin(ib, "arith.remui", num, s);
                let zero = ib.index_const(0);
                let exact = cmp(ib, "eq", rem, zero);
                let both = and(ib, Some(in_range), exact);
                inside = Some(and(ib, inside, both));
                let q = ibin(ib, "arith.divui", num, s);
                let one = ib.index_const(1);
                let last = ibin(ib, "arith.subi", sizes[d], one);
                at.push(ibin(ib, "arith.minui", q, last));
            }
            at.push(ks[2]);
            let x = ext(ib, input, &at, elem);
            let k = ext(ib, weight, &[oc, ks[0], ks[1], ks[2]], elem);
            let product = tbin(ib, mul, x, k, elem);
            let sum = tbin(ib, add, acc, product, elem);
            Some(pick(ib, inside?, sum, acc, elem))
        })
    })
}

// MARK: resize

/// `y * scale_d + offset` as `(floor(y / scale_n), the remainder)`.
fn sample(b: &mut Body, o: ValueId, n: i64, d: i64, off: i64) -> (ValueId, ValueId) {
    let (sd, so, sn) = (b.index_const(d), b.index_const(off), b.index_const(n));
    let a = ibin(b, "arith.muli", o, sd);
    let y = ibin(b, "arith.addi", a, so);
    let i = ibin(b, "arith.floordivsi", y, sn);
    let back = ibin(b, "arith.muli", i, sn);
    (i, ibin(b, "arith.subi", y, back))
}

fn clamp_to(b: &mut Body, i: ValueId, size: ValueId) -> ValueId {
    let one = b.index_const(1);
    let last = ibin(b, "arith.subi", size, one);
    let zero = b.index_const(0);
    let low = ibin(b, "arith.minsi", i, last);
    ibin(b, "arith.maxsi", low, zero)
}

fn resize(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let input = *operands.first()?;
    let scale = static_ints(rw, *operands.get(1)?).or_else(|| ints(rw, op, "scale"))?;
    let offset = static_ints(rw, *operands.get(2)?).or_else(|| ints(rw, op, "offset")).unwrap_or_else(|| vec![0, 0]);
    let [sy_n, sy_d, sx_n, sx_d] = <[i64; 4]>::try_from(scale).ok()?;
    let [off_y, off_x] = <[i64; 2]>::try_from(offset).ok()?;
    let bilinear = word(rw, op, "mode").is_some_and(|m| m.eq_ignore_ascii_case("bilinear"));
    let (_, in_elem) = tensor(rw, input)?;
    let (_, out_elem) = tensor(rw, *rw.results(op).first()?)?;
    let float = is_float(rw, out_elem);
    generate(rw, op, input, move |b, ivs, _| {
        let [n, oy, ox, c] = <[ValueId; 4]>::try_from(ivs.to_vec()).ok()?;
        let (ih, iw) = (size_of(b, input, 1)?, size_of(b, input, 2)?);
        let (iy, dy) = sample(b, oy, sy_n, sy_d, off_y);
        let (ix, dx) = sample(b, ox, sx_n, sx_d, off_x);
        if !bilinear {
            // the nearer sample; the middle goes up
            let two = b.index_const(2);
            let (sny, snx) = (b.index_const(sy_n), b.index_const(sx_n));
            let (one, zero) = (b.index_const(1), b.index_const(0));
            let dy2 = ibin(b, "arith.muli", dy, two);
            let up_y = cmp(b, "sge", dy2, sny);
            let dx2 = ibin(b, "arith.muli", dx, two);
            let up_x = cmp(b, "sge", dx2, snx);
            let step_y = pick(b, up_y, one, zero, b.index);
            let step_x = pick(b, up_x, one, zero, b.index);
            let y = ibin(b, "arith.addi", iy, step_y);
            let x = ibin(b, "arith.addi", ix, step_x);
            let (y, x) = (clamp_to(b, y, ih), clamp_to(b, x, iw));
            let v = ext(b, input, &[n, y, x, c], in_elem);
            return cast(b, v, in_elem, out_elem);
        }
        let one = b.index_const(1);
        let (iy1, ix1) = (ibin(b, "arith.addi", iy, one), ibin(b, "arith.addi", ix, one));
        let (y0, y1, x0, x1) = (clamp_to(b, iy, ih), clamp_to(b, iy1, ih), clamp_to(b, ix, iw), clamp_to(b, ix1, iw));
        let sample_at = |b: &mut Body, y, x| -> Option<ValueId> {
            let v = ext(b, input, &[n, y, x, c], in_elem);
            cast(b, v, in_elem, out_elem)
        };
        let (v00, v01, v10, v11) = (sample_at(b, y0, x0)?, sample_at(b, y0, x1)?, sample_at(b, y1, x0)?, sample_at(b, y1, x1)?);
        let (sny, snx) = (b.index_const(sy_n), b.index_const(sx_n));
        let wy0 = ibin(b, "arith.subi", sny, dy);
        let wx0 = ibin(b, "arith.subi", snx, dx);
        let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
        let weight = |b: &mut Body, wy, wx| {
            let (fy, fx) = (from_index(b, wy, out_elem), from_index(b, wx, out_elem));
            tbin(b, mul, fy, fx, out_elem)
        };
        let (w00, w01, w10, w11) = (weight(b, wy0, wx0), weight(b, wy0, dx), weight(b, dy, wx0), weight(b, dy, dx));
        let terms = [(v00, w00), (v01, w01), (v10, w10), (v11, w11)];
        let mut total: Option<ValueId> = None;
        for (v, w) in terms {
            let p = tbin(b, mul, v, w, out_elem);
            total = Some(match total {
                None => p,
                Some(t) => tbin(b, add, t, p, out_elem),
            });
        }
        let total = total?;
        if float {
            // the weights are in units of 1 / (scale_y_n * scale_x_n)
            let both = b.index_const(sy_n * sx_n);
            let denominator = from_index(b, both, out_elem);
            Some(tbin(b, "arith.divf", total, denominator, out_elem))
        } else {
            Some(total)
        }
    })
}

// MARK: rescale

/// `(value * multiplier + round) >> shift` in 64 bits: `value`, `multiplier` and `shift` are `i64` values.
fn apply(b: &mut Body, value: ValueId, multiplier: ValueId, shift: ValueId, double_round: bool) -> ValueId {
    let i64t = b.rw.ctx().intern_type(Type::Integer(64));
    let product = tbin(b, "arith.muli", value, multiplier, i64t);
    let (one, zero) = (b.int_const(1, i64t), b.int_const(0, i64t));
    let before = tbin(b, "arith.subi", shift, one, i64t);
    let half = tbin(b, "arith.shli", one, before, i64t);
    let some = cmp(b, "sgt", shift, zero);
    let mut round = pick(b, some, half, zero, i64t);
    if double_round {
        let (thirty_one, bump) = (b.int_const(31, i64t), b.int_const(1 << 30, i64t));
        let big = cmp(b, "sgt", shift, thirty_one);
        let up = tbin(b, "arith.addi", round, bump, i64t);
        let down = tbin(b, "arith.subi", round, bump, i64t);
        let positive = cmp(b, "sge", value, zero);
        let moved = pick(b, positive, up, down, i64t);
        round = pick(b, big, moved, round, i64t);
    }
    let sum = tbin(b, "arith.addi", product, round, i64t);
    tbin(b, "arith.shrsi", sum, shift, i64t)
}

fn widen(b: &mut Body, x: ValueId, from: TypeId, unsigned: bool) -> Option<ValueId> {
    let i64t = b.rw.ctx().intern_type(Type::Integer(64));
    let w = int_width(b.rw, from)?;
    Some(if w >= 64 { x } else { b.make(OpSpec::new(if unsigned { "arith.extui" } else { "arith.extsi" }).operand(x).result(i64t)) })
}

fn rescale(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let [input, multiplier, shift, in_zp, out_zp] = <[ValueId; 5]>::try_from(operands).ok()?;
    let per_channel = flag(rw, op, "per_channel");
    let double_round = word(rw, op, "rounding_mode").is_some_and(|m| m == "DOUBLE_ROUND");
    let (in_unsigned, out_unsigned) = (flag(rw, op, "input_unsigned"), flag(rw, op, "output_unsigned"));
    let (_, in_elem) = tensor(rw, input)?;
    let (_, mult_elem) = tensor(rw, multiplier)?;
    let (_, shift_elem) = tensor(rw, shift)?;
    let (_, izp_elem) = tensor(rw, in_zp)?;
    let (_, ozp_elem) = tensor(rw, out_zp)?;
    let (_, out_elem) = tensor(rw, *rw.results(op).first()?)?;
    let out_bits = int_width(rw, out_elem)?;
    generate(rw, op, input, move |b, ivs, out| {
        let i64t = b.rw.ctx().intern_type(Type::Integer(64));
        let x = b.load(input, out, ivs)?;
        let x = widen(b, x, in_elem, in_unsigned)?;
        let zp = scalar(b, in_zp, izp_elem)?;
        let zp = widen(b, zp, izp_elem, in_unsigned)?;
        let v = tbin(b, "arith.subi", x, zp, i64t);
        let at = if per_channel { *ivs.last()? } else { b.index_const(0) };
        let m = ext(b, multiplier, &[at], mult_elem);
        let m = widen(b, m, mult_elem, false)?;
        let s = ext(b, shift, &[at], shift_elem);
        let s = widen(b, s, shift_elem, false)?;
        let scaled = apply(b, v, m, s, double_round);
        let ozp = scalar(b, out_zp, ozp_elem)?;
        let ozp = widen(b, ozp, ozp_elem, out_unsigned)?;
        let shifted = tbin(b, "arith.addi", scaled, ozp, i64t);
        let (lo, hi) = if out_unsigned {
            (0i128, (1i128 << out_bits.min(63)) - 1)
        } else {
            (-(1i128 << (out_bits.min(64) - 1)), (1i128 << (out_bits.min(64) - 1)) - 1)
        };
        let (lo, hi) = (b.int_const(lo, i64t), b.int_const(hi, i64t));
        let upper = tbin(b, "arith.minsi", shifted, hi, i64t);
        let clamped = tbin(b, "arith.maxsi", upper, lo, i64t);
        Some(if out_bits >= 64 { clamped } else { b.make(OpSpec::new("arith.trunci").operand(clamped).result(out_elem)) })
    })
}

/// `tosa.apply_scale %value, %multiplier, %shift {rounding_mode}` on scalars.
fn apply_scale(rw: &mut Rw, op: OpId) -> Option<()> {
    let [value, multiplier, shift] = <[ValueId; 3]>::try_from(operands_of(rw, op)).ok()?;
    let double_round = word(rw, op, "rounding_mode").is_some_and(|m| m == "DOUBLE_ROUND");
    let result = *rw.results(op).first()?;
    let out = rw.module().value(result).ty;
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let parent = rw.module().op(op).parent;
    let mut widened = Vec::new();
    for v in [value, multiplier, shift] {
        let ty = rw.module().value(v).ty;
        widened.push(if int_width(rw, ty)? >= 64 {
            v
        } else {
            let m = rw.create_before(op, OpSpec::new("arith.extsi").operand(v).result(i64t));
            rw.results(m)[0]
        });
    }
    let made = {
        let mut b = Body { rw, block: parent, index: i64t, anchor: Some(op) };
        let r = apply(&mut b, widened[0], widened[1], widened[2], double_round);
        if int_width(b.rw, out)? >= 64 { r } else { b.make(OpSpec::new("arith.trunci").operand(r).result(out)) }
    };
    rw.replace(op, &[made])
}

// MARK: table, scatter

fn table(rw: &mut Rw, op: OpId) -> Option<()> {
    let [input, lookup] = <[ValueId; 2]>::try_from(operands_of(rw, op)).ok()?;
    let (_, in_elem) = tensor(rw, input)?;
    let (_, table_elem) = tensor(rw, lookup)?;
    let (_, out_elem) = tensor(rw, *rw.results(op).first()?)?;
    let wide = int_width(rw, in_elem)? > 8;
    generate(rw, op, input, move |b, ivs, out| {
        let x = b.load(input, out, ivs)?;
        let index = b.index;
        let xi = b.make(OpSpec::new("arith.index_cast").operand(x).result(index));
        if !wide {
            let at = {
                let h = b.index_const(128);
                ibin(b, "arith.addi", xi, h)
            };
            let v = ext(b, lookup, &[at], table_elem);
            return cast(b, v, table_elem, out_elem);
        }
        // a 9.7 fixed point input: the table entry and the next one, weighted by the 7 bits of fraction
        let shifted = {
            let h = b.index_const(32768);
            ibin(b, "arith.addi", xi, h)
        };
        let (steps, one) = (b.index_const(128), b.index_const(1));
        let base = ibin(b, "arith.divui", shifted, steps);
        let frac = ibin(b, "arith.remui", shifted, steps);
        let next = ibin(b, "arith.addi", base, one);
        let (a, c) = (ext(b, lookup, &[base], table_elem), ext(b, lookup, &[next], table_elem));
        let (a, c) = (cast(b, a, table_elem, out_elem)?, cast(b, c, table_elem, out_elem)?);
        let scale = b.int_const(128, out_elem);
        let high = tbin(b, "arith.muli", a, scale, out_elem);
        let slope = tbin(b, "arith.subi", c, a, out_elem);
        let f = b.make(OpSpec::new("arith.index_cast").operand(frac).result(out_elem));
        let part = tbin(b, "arith.muli", slope, f, out_elem);
        Some(tbin(b, "arith.addi", high, part, out_elem))
    })
}

/// `values_out[n, k, c]` is `input[n, w, c]` for the last `w` with `indices[n, w] == k`, else `values_in[n, k, c]`.
fn scatter(rw: &mut Rw, op: OpId) -> Option<()> {
    let [values_in, indices, input] = <[ValueId; 3]>::try_from(operands_of(rw, op)).ok()?;
    let (_, elem) = tensor(rw, values_in)?;
    let (_, idx_elem) = tensor(rw, indices)?;
    generate(rw, op, values_in, move |b, ivs, _| {
        let [n, k, c] = <[ValueId; 3]>::try_from(ivs.to_vec()).ok()?;
        let init = ext(b, values_in, &[n, k, c], elem);
        let count = size_of(b, indices, 1)?;
        fold(b, count, init, elem, move |ib, w, acc| {
            let raw = ext(ib, indices, &[n, w], idx_elem);
            let index = ib.index;
            let at = ib.make(OpSpec::new("arith.index_cast").operand(raw).result(index));
            let same = cmp(ib, "eq", at, k);
            let v = ext(ib, input, &[n, w, c], elem);
            Some(pick(ib, same, v, acc, elem))
        })
    })
}

// MARK: fft

fn fft(rw: &mut Rw, op: OpId, real_only: bool) -> Option<()> {
    let operands = operands_of(rw, op);
    let real_in = *operands.first()?;
    let imag_in = if real_only { None } else { Some(*operands.get(1)?) };
    let inverse = flag(rw, op, "inverse");
    let (_, elem) = tensor(rw, real_in)?;
    let results = rw.results(op);
    let [out_real, out_imag] = <[ValueId; 2]>::try_from(results.to_vec()).ok()?;
    let mut made = Vec::new();
    for imaginary in [false, true] {
        let result = if imaginary { out_imag } else { out_real };
        let value = generate_value(rw, op, result, real_in, move |b, ivs, _| {
            let [n, oy, ox] = <[ValueId; 3]>::try_from(ivs.to_vec()).ok()?;
            let (h, w) = (size_of(b, real_in, 1)?, size_of(b, real_in, 2)?);
            let zero = b.float_const(0, 0, elem);
            // 2 pi, and the sign of the exponent
            let tau = b.float_const(6283185307179586, -15, elem);
            let sign = b.float_const(if inverse { 1 } else { -1 }, 0, elem);
            let (hf, wf) = (from_index(b, h, elem), from_index(b, w, elem));
            let sums = fold(b, h, zero, elem, move |yb, iy, acc_y| {
                let w = size_of(yb, real_in, 2)?;
                fold(yb, w, acc_y, elem, move |xb, ix, acc| {
                    let (a, c) = (ibin(xb, "arith.muli", iy, oy), ibin(xb, "arith.muli", ix, ox));
                    let (hh, ww) = (size_of(xb, real_in, 1)?, size_of(xb, real_in, 2)?);
                    let (a, c) = (ibin(xb, "arith.remui", a, hh), ibin(xb, "arith.remui", c, ww));
                    let (af, cf) = (from_index(xb, a, elem), from_index(xb, c, elem));
                    let (hf2, wf2) = (from_index(xb, hh, elem), from_index(xb, ww, elem));
                    let (ta, tc) = (tbin(xb, "arith.divf", af, hf2, elem), tbin(xb, "arith.divf", cf, wf2, elem));
                    let turns = tbin(xb, "arith.addf", ta, tc, elem);
                    let angle = tbin(xb, "arith.mulf", turns, tau, elem);
                    let cos = xb.make(OpSpec::new("math.cos").operand(angle).result(elem));
                    let sin0 = xb.make(OpSpec::new("math.sin").operand(angle).result(elem));
                    let sin = tbin(xb, "arith.mulf", sin0, sign, elem);
                    let re = ext(xb, real_in, &[n, iy, ix], elem);
                    // (re + i im) * (cos + i sin)
                    let term = if imaginary {
                        let a = tbin(xb, "arith.mulf", re, sin, elem);
                        match imag_in {
                            Some(imag) => {
                                let im = ext(xb, imag, &[n, iy, ix], elem);
                                let c2 = tbin(xb, "arith.mulf", im, cos, elem);
                                tbin(xb, "arith.addf", a, c2, elem)
                            }
                            None => a,
                        }
                    } else {
                        let a = tbin(xb, "arith.mulf", re, cos, elem);
                        match imag_in {
                            Some(imag) => {
                                let im = ext(xb, imag, &[n, iy, ix], elem);
                                let s2 = tbin(xb, "arith.mulf", im, sin, elem);
                                tbin(xb, "arith.subf", a, s2, elem)
                            }
                            None => a,
                        }
                    };
                    Some(tbin(xb, "arith.addf", acc, term, elem))
                })
            });
            let _ = (hf, wf);
            sums
        })?;
        made.push(value);
    }
    rw.replace(op, &made);
    Some(())
}

// MARK: Shapes

/// `tosa.dim %t {axis}`: a shape of one element, the size of `axis`.
fn dim(rw: &mut Rw, op: OpId) -> Option<()> {
    let x = *operands_of(rw, op).first()?;
    let axis = match rw.m().attr(op, "axis")? {
        AttrValue::Int(id, _) => rw.module().integer(*id)?.to_usize()?,
        AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value)? {
            AttrValue::Int(id, _) => rw.module().integer(*id)?.to_usize()?,
            _ => return None,
        },
        _ => return None,
    };
    let (_, elem) = tensor(rw, *rw.results(op).first()?)?;
    generate(rw, op, x, move |b, _, _| {
        let n = size_of(b, x, axis)?;
        Some(if is_float(b.rw, elem) { return None } else { cast_index(b, n, elem) })
    })
}

fn cast_index(b: &mut Body, n: ValueId, elem: TypeId) -> ValueId {
    if elem == b.index {
        n
    } else {
        b.make(OpSpec::new("arith.index_cast").operand(n).result(elem))
    }
}

fn unary_shape(rw: &mut Rw, op: OpId, name: &'static str) -> Option<()> {
    let x = *operands_of(rw, op).first()?;
    let (_, elem) = tensor(rw, x)?;
    generate(rw, op, x, move |b, ivs, out| {
        let v = b.load(x, out, ivs)?;
        let i64t = b.rw.ctx().intern_type(Type::Integer(64));
        let one = b.int_const(1, i64t);
        let n = b.make(OpSpec::new("arith.index_cast").operand(v).result(i64t));
        let result = match name {
            "tosa.exp2_shape" => tbin(b, "arith.shli", one, n, i64t),
            _ => {
                // floor(log2 n) = 63 - clz(n); the ceiling is that of n - 1, plus one (0 for 1)
                let sixty_three = b.int_const(63, i64t);
                let arg = if name == "tosa.log2_ceil_shape" { tbin(b, "arith.subi", n, one, i64t) } else { n };
                let zero = b.int_const(0, i64t);
                let safe = {
                    let positive = cmp(b, "sgt", arg, zero);
                    pick(b, positive, arg, one, i64t)
                };
                let clz = b.make(OpSpec::new("math.ctlz").operand(safe).result(i64t));
                let floor = tbin(b, "arith.subi", sixty_three, clz, i64t);
                if name == "tosa.log2_ceil_shape" {
                    let positive = cmp(b, "sgt", arg, zero);
                    let plus = tbin(b, "arith.addi", floor, one, i64t);
                    pick(b, positive, plus, zero, i64t)
                } else {
                    floor
                }
            }
        };
        Some(if elem == i64t { result } else { b.make(OpSpec::new("arith.index_cast").operand(result).result(elem)) })
    })
}

fn concat_shape(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let first = *operands.first()?;
    let (_, elem) = tensor(rw, first)?;
    let mut spans = Vec::new();
    let mut start = 0i64;
    for &v in &operands {
        let n = static_dims(&tensor(rw, v)?.0)?.first().copied()?;
        spans.push((v, start, n));
        start += n;
    }
    generate(rw, op, first, move |b, ivs, _| {
        let at = *ivs.first()?;
        let mut result: Option<ValueId> = None;
        for &(v, start, n) in spans.iter().rev() {
            let local = {
                let s = b.index_const(start);
                ibin(b, "arith.subi", at, s)
            };
            let size = b.index_const(n);
            let one = b.index_const(1);
            let last = ibin(b, "arith.subi", size, one);
            let clamped = ibin(b, "arith.minui", local, last);
            let x = ext(b, v, &[clamped], elem);
            let lo = b.index_const(start);
            let inside = cmp(b, "uge", at, lo);
            result = Some(match result {
                None => x,
                Some(rest) => pick(b, inside, x, rest, elem),
            });
        }
        result
    })
}

fn slice_shape(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let x = *operands.first()?;
    let start = static_ints(rw, *operands.get(1)?)?.first().copied().or_else(|| ints(rw, op, "start").and_then(|v| v.first().copied()))?;
    let (_, elem) = tensor(rw, x)?;
    generate(rw, op, x, move |b, ivs, _| {
        let s = b.index_const(start);
        let at = ibin(b, "arith.addi", *ivs.first()?, s);
        Some(ext(b, x, &[at], elem))
    })
}

// MARK: Variables

/// `tosa.variable @name = <initial value> : tensor<…>`: a global of the same shape (`memref.global`).
fn variable(rw: &mut Rw, op: OpId) -> Option<()> {
    let ty_attr = rw.m().attr(op, "type").cloned();
    let AttrValue::Type(ty, _) = ty_attr? else { return None };
    let Type::Tensor { elem, dims, .. } = rw.ctx().get_type(ty.base())?.clone() else { return None };
    let memref = rw.ctx().intern_type(Type::Memref { elem, dims, attrs: crate::parser::ir::ids::AttrId::INVALID });
    let attr = rw.ctx().intern_attr(AttrValue::Type(memref, TokenSpanIndex::INVALID));
    rw.modify(op, |m| {
        m.rename("memref.global");
        m.set_attr("type", attr);
    })
}

/// The tensor a variable holds now: its elements read from the global one at a time.
fn variable_read(rw: &mut Rw, op: OpId) -> Option<()> {
    let result = *rw.results(op).first()?;
    let (dims, elem) = tensor(rw, result)?;
    let name = rw.m().attr(op, "name")?.clone();
    let name = rw.ctx().intern_attr(name);
    let ty = rw.module().value(result).ty;
    let index = rw.ctx().intern_type(Type::Index);
    let memref = rw.ctx().intern_type(Type::Memref { elem, dims: dims.iter().copied().collect(), attrs: crate::parser::ir::ids::AttrId::INVALID });
    let got = rw.create_before(op, OpSpec::new("memref.get_global").result(memref).attr("name", name));
    let buffer = rw.results(got)[0];
    let _ = (ty, index);
    generate(rw, op, buffer_sizes_from(rw, op, result)?, move |b, ivs, _| {
        let mut args = vec![buffer];
        args.extend_from_slice(ivs);
        Some(b.make(OpSpec::new("memref.load").operands(&args).result(elem)))
    })
}

/// A value the sizes of dynamic dimensions can be read from: variables have static shapes, so any value will do.
fn buffer_sizes_from(_rw: &Rw, _op: OpId, result: ValueId) -> Option<ValueId> {
    Some(result)
}

/// Every element of the tensor stored into the global.
fn variable_write(rw: &mut Rw, op: OpId) -> Option<()> {
    let value = *operands_of(rw, op).first()?;
    let (dims, elem) = tensor(rw, value)?;
    let sizes = static_dims(&dims)?;
    let name = rw.m().attr(op, "name")?.clone();
    let name = rw.ctx().intern_attr(name);
    let index = rw.ctx().intern_type(Type::Index);
    let memref = rw.ctx().intern_type(Type::Memref { elem, dims: dims.iter().copied().collect(), attrs: crate::parser::ir::ids::AttrId::INVALID });
    let got = rw.create_before(op, OpSpec::new("memref.get_global").result(memref).attr("name", name));
    let buffer = rw.results(got)[0];
    let constant = |rw: &mut Rw, n: i64| {
        let id = rw.module().intern_int(i128::from(n));
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
        rw.constant(op, typed, index)
    };
    let (zero, one) = (constant(rw, 0), constant(rw, 1));
    let mut ivs = Vec::new();
    let mut inner: Option<crate::parser::ir::ids::BlockId> = None;
    let mut blocks = Vec::new();
    for &n in &sizes {
        let bound = constant(rw, n);
        let spec = OpSpec::new("scf.for").operands(&[zero, bound, one]);
        let made = match inner {
            None => rw.create_before(op, spec),
            Some(block) => rw.create_at_end(block, spec),
        };
        let (_, block) = rw.create_region(made, &[index]);
        ivs.push(rw.block_args(block)[0]);
        blocks.push(block);
        inner = Some(block);
    }
    let body = inner?;
    let mut at = vec![value];
    at.extend_from_slice(&ivs);
    let x = rw.create_at_end(body, OpSpec::new("tensor.extract").operands(&at).result(elem));
    let x = rw.results(x)[0];
    let mut store = vec![x, buffer];
    store.extend_from_slice(&ivs);
    rw.create_at_end(body, OpSpec::new("memref.store").operands(&store));
    for &block in blocks.iter().rev() {
        rw.create_at_end(block, OpSpec::new("scf.yield"));
    }
    rw.erase(op)
}

// MARK: Control flow

/// The ops of the first block of `region` moved to just before `anchor`, with the block's arguments replaced by `args`; the values its `tosa.yield` gives.
fn inline_before(rw: &mut Rw, region: crate::parser::ir::ids::RegionId, anchor: OpId, args: &[ValueId]) -> Option<Vec<ValueId>> {
    let block = *rw.blocks_of(region).first()?;
    let params = rw.block_args(block);
    if params.len() != args.len() {
        return None;
    }
    for (p, a) in params.iter().zip(args) {
        rw.replace_all_uses(*p, *a);
    }
    let ops: Vec<OpId> = rw.module().block_ops(block).collect();
    let (&last, inner) = ops.split_last()?;
    if rw.module().get_string(rw.module().op(last).name) != "tosa.yield" {
        return None;
    }
    let yielded = operands_of(rw, last);
    for &o in inner {
        rw.move_before(o, anchor)?;
    }
    Some(yielded)
}

/// `tosa.cond_if %c (%a = %x, …) { … tosa.yield } else { … tosa.yield }` as an `scf.index_switch` (this IR has no `scf.if`): the condition is a tensor of one `i1`.
fn cond_if(rw: &mut Rw, op: OpId) -> Option<()> {
    let operands = operands_of(rw, op);
    let condition = *operands.first()?;
    let inputs = operands[1..].to_vec();
    let regions = rw.module().op(op).regions.clone();
    if regions.len() != 2 {
        return None;
    }
    let types: Vec<TypeId> = rw.results(op).iter().map(|&r| rw.module().value(r).ty).collect();
    let (dims, elem) = tensor(rw, condition)?;
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(0);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
    let zero = rw.constant(op, typed, index);
    let mut args = vec![condition];
    args.extend(vec![zero; dims.len()]);
    let c = rw.create_before(op, OpSpec::new("tensor.extract").operands(&args).result(elem));
    let c = rw.results(c)[0];
    // the selector is 1 when the condition holds, so the `then` branch is case 1 and the `else` branch the default
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let wide = rw.create_before(op, OpSpec::new("arith.extui").operand(c).result(i64t));
    let wide = rw.results(wide)[0];
    let selector = rw.create_before(op, OpSpec::new("arith.index_cast").operand(wide).result(index));
    let selector = rw.results(selector)[0];
    let one = rw.module().intern_int(1);
    let cases = rw.ctx().intern_attr(AttrValue::List(vec![AttrValue::Int(one, TokenSpanIndex::INVALID)], TokenSpanIndex::INVALID));
    let mut spec = OpSpec::new("scf.index_switch").operand(selector).attr("cases", cases);
    for &t in &types {
        spec = spec.result(t);
    }
    let made = rw.create_before(op, spec);
    for region in regions {
        let (_, block) = rw.create_region(made, &[]);
        let anchor = rw.create_at_end(block, OpSpec::new("scf.yield"));
        let yielded = inline_before(rw, region, anchor, &inputs)?;
        rw.modify(anchor, |m| m.set_operands(&yielded));
    }
    let results = rw.results(made).to_vec();
    rw.replace(op, &results)
}

/// `tosa.while_loop (%a = %x) { cond … tosa.yield %p } do { body … tosa.yield %next }` as an `scf.while`.
fn while_loop(rw: &mut Rw, op: OpId) -> Option<()> {
    let inputs = operands_of(rw, op);
    let regions = rw.module().op(op).regions.clone();
    if regions.len() != 2 {
        return None;
    }
    let types: Vec<TypeId> = inputs.iter().map(|&v| rw.module().value(v).ty).collect();
    let results: Vec<TypeId> = rw.results(op).iter().map(|&r| rw.module().value(r).ty).collect();
    let mut spec = OpSpec::new("scf.while").operands(&inputs);
    for &t in &results {
        spec = spec.result(t);
    }
    let made = rw.create_before(op, spec);
    // the condition: the predicate is a tensor of one `i1`
    let (_, before) = rw.create_region(made, &types);
    let args = rw.block_args(before).to_vec();
    let anchor = rw.create_at_end(before, OpSpec::new("scf.condition"));
    let yielded = inline_before(rw, regions[0], anchor, &args)?;
    let predicate = *yielded.first()?;
    let (dims, elem) = tensor(rw, predicate)?;
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(0);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
    let zero = rw.constant(anchor, typed, index);
    let mut at = vec![predicate];
    at.extend(vec![zero; dims.len()]);
    let flag = rw.create_before(anchor, OpSpec::new("tensor.extract").operands(&at).result(elem));
    let flag = rw.results(flag)[0];
    let mut forwarded = vec![flag];
    forwarded.extend_from_slice(&args);
    rw.modify(anchor, |m| m.set_operands(&forwarded));
    let (_, after) = rw.create_region(made, &types);
    let args = rw.block_args(after).to_vec();
    let next = rw.create_at_end(after, OpSpec::new("scf.yield"));
    let yielded = inline_before(rw, regions[1], next, &args)?;
    rw.modify(next, |m| m.set_operands(&yielded));
    let values = rw.results(made).to_vec();
    rw.replace(op, &values)
}
