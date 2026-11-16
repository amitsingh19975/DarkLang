//! `linalg.fill_rng_2d` and the three `winograd_*` transforms on buffers (a tensor goes through `bufferize` first).

use super::{Access, Body, Maker, Place, Plan, Rw, cast, dims_of, emit_loops, memref, nest, operands_of, pure, type_of};
use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
    },
    rewrite::OpSpec,
};

/// An integer constant `n` of type `ty`, as the attribute `arith.constant` keeps it.
fn int_attr(rw: &Rw, n: i64, ty: TypeId) -> AttrId {
    let id = rw.module().intern_int(i128::from(n));
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID })
}

/// The float constant `v` of type `ty` as an attribute: its 17 significant decimal digits, so that the rounding to the type is the type's.
fn float_attr(rw: &Rw, v: f64, ty: TypeId) -> AttrId {
    let text = format!("{:.17e}", v.abs());
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let mut mantissa = rug::Integer::from_str_radix(&digits, 10).unwrap_or_default();
    if v < 0.0 {
        mantissa = -mantissa;
    }
    let exponent = exponent.parse::<i64>().unwrap_or(0) - 17;
    decimal(rw, mantissa, exponent, ty)
}

fn decimal(rw: &Rw, mantissa: rug::Integer, exponent: i64, ty: TypeId) -> AttrId {
    let real = dark_lang_common::value_store::Real::new(mantissa, rug::Integer::from(exponent), true);
    let id = rw.module().buf.value_store.intern_real(real);
    let inner = rw.ctx().intern_attr(AttrValue::Real(id, TokenSpanIndex::INVALID));
    rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID })
}

/// `linalg.fill_rng_2d ins(%min, %max, %seed : f64, f64, i32) outs(%O : memref<?x?xT>)`: MLIR's pseudo random numbers, one generator per element. With `i`
/// and `j` the indices of the element (as `i32`), in 32 bit wrapping arithmetic:
///
/// ```text
/// rand1 = (i + seed) * 1103515245 + 12345
/// rand2 = (rand1 + j) * 1103515245 + 12345
/// O[i, j] = T(min + f64(rand2) * ((max - min) * 2.3283064e-10))       (`rand2` taken as signed)
/// ```
///
/// That is a linear congruential generator (the multiplier and the increment of the C library's `rand`), and `2.3283064e-10` is about 2^-32, which scales the
/// 32 bit value to the size of the range between `min` and `max`. The signed value makes the numbers fall between `min - range / 2` and `min + range / 2`,
/// as MLIR's do. The numbers are the same on every run: they depend on the seed and the position only.
pub(super) fn lower_fill_rng(rw: &mut Rw, op: OpId) -> Option<()> {
    if !rw.module().op(op).results.is_empty() {
        return None;
    }
    let operands = operands_of(rw, op);
    let [min, max, seed, out] = <[ValueId; 4]>::try_from(operands.clone()).ok()?;
    let (dims, elem) = memref(rw, out)?;
    if dims.len() != 2 {
        return None;
    }
    let int_ty = rw.module().value(seed).ty;
    let float_ty = rw.module().value(min).ty;
    if !matches!(type_of(rw, seed)?, Type::Integer(_)) || !matches!(type_of(rw, min)?, Type::Float(_)) || rw.module().value(max).ty.base() != float_ty.base() {
        return None;
    }
    let access: Vec<Access> = vec![vec![], vec![], vec![], dims_of(&[0, 1])];
    let n = nest(rw, op, &operands, &access, 2)?;
    let body = *n.blocks.last()?;
    let end = Place::End(body);
    let mut m = Maker { rw, index: n.index };
    let konst = |m: &mut Maker, value: AttrId, ty: TypeId| m.make(end, OpSpec::new("arith.constant").result(ty).attr("value", value));
    let (mult, inc) = (int_attr(m.rw, 1_103_515_245, int_ty), int_attr(m.rw, 12345, int_ty));
    let (mult, inc) = (konst(&mut m, mult, int_ty), konst(&mut m, inc, int_ty));
    let op2 = |m: &mut Maker, name: &'static str, a: ValueId, b: ValueId, ty: TypeId| m.make(end, OpSpec::new(name).operands(&[a, b]).result(ty));
    let d0 = m.make(end, OpSpec::new("arith.index_cast").operand(n.ivs[0]).result(int_ty));
    let d1 = m.make(end, OpSpec::new("arith.index_cast").operand(n.ivs[1]).result(int_ty));
    let t = op2(&mut m, "arith.addi", d0, seed, int_ty);
    let t = op2(&mut m, "arith.muli", t, mult, int_ty);
    let rand1 = op2(&mut m, "arith.addi", t, inc, int_ty);
    let t = op2(&mut m, "arith.addi", rand1, d1, int_ty);
    let t = op2(&mut m, "arith.muli", t, mult, int_ty);
    let rand2 = op2(&mut m, "arith.addi", t, inc, int_ty);
    let as_float = m.make(end, OpSpec::new("arith.sitofp").operand(rand2).result(float_ty));
    let inv = {
        let attr = decimal(m.rw, rug::Integer::from(23_283_064), -17, float_ty);
        konst(&mut m, attr, float_ty)
    };
    let range = op2(&mut m, "arith.subf", max, min, float_ty);
    let scale = op2(&mut m, "arith.mulf", range, inv, float_ty);
    let spread = op2(&mut m, "arith.mulf", as_float, scale, float_ty);
    let value = op2(&mut m, "arith.addf", min, spread, float_ty);
    let value = cast(&mut m, end, value, elem);
    m.rw.create_at_end(body, OpSpec::new("memref.store").operands(&[value, out, n.ivs[0], n.ivs[1]]));
    for &block in n.blocks.iter().rev() {
        m.rw.create_at_end(block, OpSpec::new("scf.yield"));
    }
    rw.erase(op)
}

/// The Winograd algorithm F(m x m, r x r) of MLIR's `linalg`: `Y = A^T [(G g G^T) . (B^T d B)] A`, with the matrices of the tables of MLIR's
/// `WinogradConv2D.cpp`. The matrices of the output transform are stored divided by `scale`, which the transform multiplies by (once for each
/// side it transforms).
struct Fmr {
    m: usize,
    r: usize,
    g: &'static [f64],
    bt: &'static [f64],
    at: &'static [f64],
    scale: f64,
}

const F_2_3: Fmr = Fmr {
    m: 2,
    r: 3,
    g: &[-1., 0., 0., 0.5, -0.5, 0.5, 0.5, 0.5, 0.5, 0., 0., 1.],
    bt: &[-1., 0., 1., 0., 0., -1., 1., 0., 0., 1., 1., 0., 0., -1., 0., 1.],
    at: &[1., 1., 1., 0., 0., -1., 1., 1.],
    scale: 1.,
};

const F_4_3: Fmr = Fmr {
    m: 4,
    r: 3,
    g: &[
        1., 0., 0., //
        -1. / 3., 1. / 3., -1. / 3., //
        -1. / 3., -1. / 3., -1. / 3., //
        1. / 12., -1. / 6., 1. / 3., //
        1. / 12., 1. / 6., 1. / 3., //
        0., 0., 1.,
    ],
    bt: &[
        1. / 4., 0., -5. / 16., 0., 1. / 16., 0., //
        0., 1. / 4., -1. / 4., -1. / 16., 1. / 16., 0., //
        0., -1. / 4., -1. / 4., 1. / 16., 1. / 16., 0., //
        0., 1. / 4., -1. / 8., -1. / 4., 1. / 8., 0., //
        0., -1. / 4., -1. / 8., 1. / 4., 1. / 8., 0., //
        0., 1. / 4., 0., -5. / 16., 0., 1. / 16.,
    ],
    at: &[
        1. / 8., 1. / 4., 1. / 4., 1. / 8., 1. / 8., 0., //
        0., -1. / 4., 1. / 4., -1. / 4., 1. / 4., 0., //
        0., 1. / 4., 1. / 4., 1. / 2., 1. / 2., 0., //
        0., -1. / 4., 1. / 4., -1., 1., 1. / 2.,
    ],
    scale: 32.,
};

const F_2_5: Fmr = Fmr {
    m: 2,
    r: 5,
    g: &[
        1., 0., 0., 0., 0., //
        1. / 6., -1. / 6., 1. / 6., -1. / 6., 1. / 6., //
        -1. / 6., -1. / 6., -1. / 6., -1. / 6., -1. / 6., //
        -4. / 15., 2. / 15., -1. / 15., 1. / 30., -1. / 60., //
        1. / 60., 1. / 30., 1. / 15., 2. / 15., 4. / 15., //
        0., 0., 0., 0., 1.,
    ],
    bt: &[
        1. / 8., 3. / 16., -1. / 4., -3. / 16., 1. / 8., 0., //
        0., 1. / 8., 1. / 16., -5. / 16., 1. / 8., 0., //
        0., -1. / 8., -5. / 16., -1. / 16., 1. / 8., 0., //
        0., 1. / 4., -1. / 8., -1. / 4., 1. / 8., 0., //
        0., -1. / 8., -1. / 4., 1. / 8., 1. / 4., 0., //
        0., 1. / 8., 3. / 16., -1. / 4., -3. / 16., 1. / 8.,
    ],
    at: &[1. / 2., 1., 1., 2., 1., 0., 0., -1., 1., -1., 2., 1. / 2.],
    scale: 16.,
};

/// The algorithm an `fmr(F_2_3)` (or `fmr = 0`) names: the enum of MLIR, `F_2_3`, `F_4_3`, `F_2_5` as 0, 1, 2.
fn fmr_of(rw: &Rw, op: OpId) -> Option<&'static Fmr> {
    let number = |v: &AttrValue| match v {
        AttrValue::Int(id, _) => rw.module().integer(*id).and_then(|n| n.to_usize()),
        _ => None,
    };
    let named = |word: &str| match word {
        "F_2_3" => Some(&F_2_3),
        "F_4_3" => Some(&F_4_3),
        "F_2_5" => Some(&F_2_5),
        _ => None,
    };
    match rw.m().attr(op, "fmr")? {
        AttrValue::Id(id, _) => named(rw.module().get_ident(*id)),
        AttrValue::Str(id, _) => named(rw.module().get_string(*id)),
        v => {
            let n = match v {
                AttrValue::Typed { value, .. } => number(rw.ctx().get_attr(*value)?),
                other => number(other),
            }?;
            [&F_2_3, &F_4_3, &F_2_5].get(n).copied()
        }
    }
}

fn fixed(d: &Dim) -> Option<usize> {
    match d {
        Dim::Fixed(n) => usize::try_from(*n).ok(),
        _ => None,
    }
}

/// A buffer of `rows` by `cols` holding `data`, made before `op`.
fn matrix(rw: &mut Rw, op: OpId, rows: usize, cols: usize, data: &[f64], elem: TypeId) -> Option<ValueId> {
    if data.len() != rows * cols {
        return None;
    }
    let index = rw.ctx().intern_type(Type::Index);
    let ty = rw.ctx().intern_type(Type::Memref {
        elem,
        dims: smallvec::smallvec![Dim::Fixed(rows as u64), Dim::Fixed(cols as u64)],
        attrs: AttrId::INVALID,
    });
    let made = rw.create_before(op, OpSpec::new("memref.alloca").result(ty));
    let buffer = rw.results(made)[0];
    for i in 0..rows {
        for j in 0..cols {
            let (ai, aj) = (int_attr(rw, i as i64, index), int_attr(rw, j as i64, index));
            let (ri, rj) = (rw.constant(op, ai, index), rw.constant(op, aj, index));
            let v = float_attr(rw, data[i * cols + j], elem);
            let v = rw.constant(op, v, elem);
            rw.create_before(op, OpSpec::new("memref.store").operands(&[v, buffer, ri, rj]));
        }
    }
    Some(buffer)
}

/// One side of a transform: the matrix with its size, and the step between two tiles along the axis (`m`, or 1 when the axis is not transformed).
struct Side {
    data: Vec<f64>,
    shape: (usize, usize),
    step: i64,
}

impl Side {
    fn along(transformed: bool, data: &[f64], shape: (usize, usize), step: usize) -> Side {
        if transformed {
            Side { data: data.to_vec(), shape, step: step as i64 }
        } else {
            // an axis that is not transformed: the 1 by 1 identity
            Side { data: vec![1.0], shape: (1, 1), step: 1 }
        }
    }
}

/// `linalg.winograd_filter_transform`, `winograd_input_transform` and `winograd_output_transform` on buffers (a tensor goes through `bufferize`):
///
/// * filter: `out[a, b, c, f] = sum G[a, i] * g[f, i, j, c] * G[b, j]`, the filter `g` being `F x H x W x C` and the output `alpha x alpha x C x F`;
/// * input: `out[a, b, th, tw, n, c] = sum BT[a, i] * d[n, th * m + i, tw * m + j, c] * BT[b, j]`, the output `alpha x alpha x tiles x tiles x N x C`;
/// * output: `out[n, th * m + i, tw * m + j, f] += scale * sum AT[i, a] * y[a, b, th, tw, n, f] * AT[j, b]`, the output `N x H x W x F`.
///
/// `alpha` is `m + r - 1`. The output transform adds to what its output holds, as MLIR's does; the other two overwrite it. An axis of size 1 (a filter of
/// `1 x r`) is not transformed along it: its matrix is the 1 by 1 identity, and the tiles along it are adjacent. The matrices are small buffers filled
/// with constants.
pub(super) fn lower_winograd(rw: &mut Rw, op: OpId, name: &str) -> Option<()> {
    if !rw.module().op(op).results.is_empty() {
        return None;
    }
    let operands = operands_of(rw, op);
    let [input, out] = <[ValueId; 2]>::try_from(operands).ok()?;
    let f = fmr_of(rw, op)?;
    let alpha = f.m + f.r - 1;
    let (in_dims, elem) = memref(rw, input)?;
    let (out_dims, _) = memref(rw, out)?;
    if !matches!(rw.ctx().get_type(elem.base()), Some(Type::Float(_))) {
        return None;
    }
    let (plan, left, right, zero_out) = match name {
        "linalg.winograd_filter_transform" => {
            if in_dims.len() != 4 || out_dims.len() != 4 {
                return None;
            }
            let (l, r) = (fixed(&in_dims[1])? == f.r, fixed(&in_dims[2])? == f.r);
            // dimensions: a b c f i j
            let plan = Plan { dims: 6, access: vec![dims_of(&[0, 4]), dims_of(&[3, 4, 5, 2]), dims_of(&[1, 5]), dims_of(&[0, 1, 2, 3])], body: Body::Mul3Add, reads_out: true, skip: &[] };
            (plan, Side::along(l, f.g, (alpha, f.r), f.m), Side::along(r, f.g, (alpha, f.r), f.m), true)
        }
        "linalg.winograd_input_transform" => {
            if in_dims.len() != 4 || out_dims.len() != 6 {
                return None;
            }
            let (l, r) = (fixed(&out_dims[0])? == alpha, fixed(&out_dims[1])? == alpha);
            let (left, right) = (Side::along(l, f.bt, (alpha, alpha), f.m), Side::along(r, f.bt, (alpha, alpha), f.m));
            // dimensions: a b th tw n c i j
            let plan = Plan {
                dims: 8,
                access: vec![dims_of(&[0, 6]), vec![pure(4), vec![(2, left.step), (6, 1)], vec![(3, right.step), (7, 1)], pure(5)], dims_of(&[1, 7]), dims_of(&[0, 1, 2, 3, 4, 5])],
                body: Body::Mul3Add,
                reads_out: true,
                skip: &[],
            };
            (plan, left, right, true)
        }
        "linalg.winograd_output_transform" => {
            if in_dims.len() != 6 || out_dims.len() != 4 {
                return None;
            }
            let (l, r) = (fixed(&in_dims[0])? == alpha, fixed(&in_dims[1])? == alpha);
            let total = (if l { f.scale } else { 1.0 }) * (if r { f.scale } else { 1.0 });
            // the factor of the transform is in the left matrix
            let scaled: Vec<f64> = f.at.iter().map(|v| v * total).collect();
            let mut left = Side::along(l, &scaled, (f.m, alpha), f.m);
            if !l {
                left.data = vec![total];
            }
            let right = Side::along(r, f.at, (f.m, alpha), f.m);
            // dimensions: n th tw f i j a b
            let plan = Plan {
                dims: 8,
                access: vec![dims_of(&[4, 6]), dims_of(&[6, 7, 1, 2, 0, 3]), dims_of(&[5, 7]), vec![pure(0), vec![(1, left.step), (4, 1)], vec![(2, right.step), (5, 1)], pure(3)]],
                body: Body::Mul3Add,
                reads_out: true,
                skip: &[],
            };
            (plan, left, right, false)
        }
        _ => return None,
    };
    let l = matrix(rw, op, left.shape.0, left.shape.1, &left.data, elem)?;
    let r = matrix(rw, op, right.shape.0, right.shape.1, &right.data, elem)?;
    if zero_out {
        let zero = float_attr(rw, 0.0, elem);
        let zero = rw.constant(op, zero, elem);
        let rank = out_dims.len();
        let fill = Plan { dims: rank, access: vec![vec![], dims_of(&(0..rank).collect::<Vec<_>>())], body: Body::Copy, reads_out: false, skip: &[] };
        emit_loops(rw, op, &[zero, out], &fill)?;
    }
    // the operands of the plan: the left matrix, the data, the right matrix, the output
    emit_loops(rw, op, &[l, input, r, out], &plan)?;
    rw.erase(op)
}
