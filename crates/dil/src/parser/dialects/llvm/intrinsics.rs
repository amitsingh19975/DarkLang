//! The intrinsics of MLIR's `llvm` dialect that the VM runs by turning them into ops of the core dialects, one by one: the saturating and overflow-checking integer
//! ops, `bitreverse`, `memmove`, the float helpers (`exp10`, `frexp`, `sincos`, `is.fpclass`), the masked memory ops, the vector forms (`extract`, `insert`,
//! `interleave2`, `deinterleave2`, the ordered float reductions, `stepvector`, `get.active.lane.mask`), the matrix ops, the vector-predicated `vp.*` ops, the
//! constrained float conversions, and the ones that only say something to the optimizer (`invariant.start`, `launder.invariant.group`, ...).
//!
//! The JIT uses none of this: these ops cross to MLIR as they are, and LLVM picks the instruction (`sqadd`, `paddsb`, ...). What is here is only for the VM, and
//! it is written for what the op means, not for speed: a lane loop is unrolled.
//!
//! Not here, because they have no meaning without a runtime the VM does not have: the coroutine intrinsics (`coro.*`), exception handling (`invoke`,
//! `landingpad`, `resume`, `eh.typeid.for`), the variadic argument ops (`va_arg`, `vastart`, `vaend`, `vacopy`), `indirectbr` and `blockaddress`, the module
//! level ops, and `call_intrinsic` (an intrinsic named by a string). They cross to MLIR, and the VM refuses them.

use crate::parser::{
    dialects::llvm::{
        build,
        lower::{at_end, byte_attr, byte_loop, int_attr, int_const, made, operands_of, result_ty, str_attr, zero_of},
    },
    ir::{
        attr::{AttrValue, DenseData},
        ids::{OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{FloatKind, Type, VecDim},
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

type Rw<'a, 'b> = Rewriter<'a, 'b>;

/// Every intrinsic [`patterns`] lowers.
pub const NAMES: &[&str] = &[
    // saturating and overflow-checking integers
    "llvm.intr.uadd.sat", "llvm.intr.usub.sat", "llvm.intr.sadd.sat", "llvm.intr.ssub.sat", "llvm.intr.ushl.sat", "llvm.intr.sshl.sat",
    "llvm.intr.uadd.with.overflow", "llvm.intr.usub.with.overflow", "llvm.intr.umul.with.overflow", "llvm.intr.sadd.with.overflow",
    "llvm.intr.ssub.with.overflow", "llvm.intr.smul.with.overflow",
    // bits, memory, pointers
    "llvm.intr.bitreverse", "llvm.intr.memmove", "llvm.intr.ptrmask", "llvm.addrspacecast",
    // floats
    "llvm.intr.exp10", "llvm.intr.sincos", "llvm.intr.frexp", "llvm.intr.is.fpclass", "llvm.intr.is.constant", "llvm.intr.expect.with.probability",
    "llvm.intr.experimental.constrained.fpext", "llvm.intr.experimental.constrained.fptrunc", "llvm.intr.experimental.constrained.sitofp",
    "llvm.intr.experimental.constrained.uitofp",
    // what only the optimizer reads
    "llvm.intr.vscale", "llvm.intr.stacksave", "llvm.intr.stackrestore", "llvm.intr.invariant.start", "llvm.intr.invariant.end",
    "llvm.intr.launder.invariant.group", "llvm.intr.strip.invariant.group", "llvm.intr.threadlocal.address", "llvm.intr.ssa.copy",
    "llvm.intr.ptr.annotation", "llvm.intr.var.annotation",
    // masked memory
    "llvm.intr.masked.load", "llvm.intr.masked.store", "llvm.intr.masked.gather", "llvm.intr.masked.scatter", "llvm.intr.masked.expandload",
    "llvm.intr.masked.compressstore",
    // vectors
    "llvm.intr.vector.extract", "llvm.intr.vector.insert", "llvm.intr.vector.interleave2", "llvm.intr.vector.deinterleave2",
    "llvm.intr.vector.reduce.fadd", "llvm.intr.vector.reduce.fmul", "llvm.intr.stepvector", "llvm.intr.get.active.lane.mask",
    // matrices
    "llvm.intr.matrix.multiply", "llvm.intr.matrix.transpose", "llvm.intr.matrix.column.major.load", "llvm.intr.matrix.column.major.store",
    // vector-predicated
    "llvm.intr.vp.add", "llvm.intr.vp.sub", "llvm.intr.vp.mul", "llvm.intr.vp.and", "llvm.intr.vp.or", "llvm.intr.vp.xor", "llvm.intr.vp.shl",
    "llvm.intr.vp.lshr", "llvm.intr.vp.ashr", "llvm.intr.vp.fadd", "llvm.intr.vp.fsub", "llvm.intr.vp.fmul", "llvm.intr.vp.fdiv", "llvm.intr.vp.frem",
    "llvm.intr.vp.smax", "llvm.intr.vp.smin", "llvm.intr.vp.umax", "llvm.intr.vp.umin", "llvm.intr.vp.fneg", "llvm.intr.vp.fma",
    "llvm.intr.vp.fmuladd", "llvm.intr.vp.sext", "llvm.intr.vp.zext", "llvm.intr.vp.trunc", "llvm.intr.vp.fpext", "llvm.intr.vp.fptrunc",
    "llvm.intr.vp.fptosi", "llvm.intr.vp.fptoui", "llvm.intr.vp.sitofp", "llvm.intr.vp.uitofp", "llvm.intr.vp.ptrtoint", "llvm.intr.vp.inttoptr",
    "llvm.intr.vp.sdiv", "llvm.intr.vp.udiv", "llvm.intr.vp.srem", "llvm.intr.vp.urem", "llvm.intr.vp.select", "llvm.intr.vp.merge",
    "llvm.intr.vp.load", "llvm.intr.vp.store", "llvm.intr.experimental.vp.strided.load", "llvm.intr.experimental.vp.strided.store",
    "llvm.intr.vp.reduce.add", "llvm.intr.vp.reduce.mul", "llvm.intr.vp.reduce.and", "llvm.intr.vp.reduce.or", "llvm.intr.vp.reduce.xor",
    "llvm.intr.vp.reduce.smax", "llvm.intr.vp.reduce.smin", "llvm.intr.vp.reduce.umax", "llvm.intr.vp.reduce.umin", "llvm.intr.vp.reduce.fadd",
    "llvm.intr.vp.reduce.fmul", "llvm.intr.vp.reduce.fmax", "llvm.intr.vp.reduce.fmin",
];

pub fn patterns(set: &mut PatternSet) {
    for &name in NAMES {
        set.on(name).named("llvm-to-core").run(move |rw, op| lower(rw, op, name));
    }
}

fn lower(rw: &mut Rw, op: OpId, name: &str) -> Option<()> {
    let short = name.strip_prefix("llvm.intr.").unwrap_or(name);
    match short {
        "uadd.sat" | "usub.sat" | "sadd.sat" | "ssub.sat" | "ushl.sat" | "sshl.sat" => saturate(rw, op, short),
        "uadd.with.overflow" | "usub.with.overflow" | "umul.with.overflow" | "sadd.with.overflow" | "ssub.with.overflow" | "smul.with.overflow" => {
            with_overflow(rw, op, short)
        }
        "bitreverse" => bitreverse(rw, op),
        "memmove" => memmove(rw, op),
        "ptrmask" => ptrmask(rw, op),
        "llvm.addrspacecast" | "addrspacecast" => {
            let [x] = rw.operands::<1>(op)?;
            rw.replace(op, &[x])
        }
        "exp10" => {
            let [x] = rw.operands::<1>(op)?;
            let ty = ty_of(rw, x);
            let ten = float_const(rw, op, 10, 0, ty);
            rw.replace_with(op, OpSpec::new("math.powf").operands(&[ten, x]).result(ty))
        }
        "sincos" => {
            let [x] = rw.operands::<1>(op)?;
            let (ty, pair) = (ty_of(rw, x), result_ty(rw, op)?);
            let s = emit(rw, op, "math.sin", &[x], ty);
            let c = emit(rw, op, "math.cos", &[x], ty);
            rw.replace_with(op, OpSpec::new("struct.make").operands(&[s, c]).result(pair))
        }
        "frexp" => frexp(rw, op),
        "is.fpclass" => is_fpclass(rw, op),
        "is.constant" => {
            let ty = result_ty(rw, op)?;
            let f = int_c(rw, op, 0, ty);
            rw.replace(op, &[f])
        }
        "expect.with.probability" => {
            let x = *operands_of(rw, op).first()?;
            rw.replace(op, &[x])
        }
        "experimental.constrained.fpext" | "experimental.constrained.fptrunc" | "experimental.constrained.sitofp" | "experimental.constrained.uitofp" => {
            let to = match short {
                "experimental.constrained.fpext" => "arith.extf",
                "experimental.constrained.fptrunc" => "arith.truncf",
                "experimental.constrained.sitofp" => "arith.sitofp",
                _ => "arith.uitofp",
            };
            let x = *operands_of(rw, op).first()?;
            let ty = result_ty(rw, op)?;
            rw.replace_with(op, OpSpec::new(to).operand(x).result(ty))
        }
        "vscale" => {
            let ty = result_ty(rw, op)?;
            let idx_ty = index_ty(rw);
            let vs = made(rw, op, OpSpec::new("vector.vscale").result(idx_ty));
            if ty == idx_ty {
                rw.replace(op, &[vs])
            } else {
                rw.replace_with(op, OpSpec::new("arith.index_cast").operand(vs).result(ty))
            }
        }
        "stacksave" => {
            let ty = result_ty(rw, op)?;
            let null = zero_of(rw, op, ty)?;
            rw.replace(op, &[null])
        }
        "stackrestore" | "invariant.end" | "var.annotation" => rw.erase(op),
        // an address that is the one it is given
        "launder.invariant.group" | "strip.invariant.group" | "threadlocal.address" | "ssa.copy" | "ptr.annotation" => {
            let x = *operands_of(rw, op).first()?;
            rw.replace(op, &[x])
        }
        "invariant.start" => {
            let ptr = *operands_of(rw, op).get(1)?;
            rw.replace(op, &[ptr])
        }
        "masked.load" => {
            let [ptr, mask, pass] = rw.operands::<3>(op)?;
            let ty = result_ty(rw, op)?;
            let r = masked_load(rw, op, ptr, mask, Some(pass), ty, None)?;
            rw.replace(op, &[r])
        }
        "masked.store" => {
            let [value, ptr, mask] = rw.operands::<3>(op)?;
            masked_store(rw, op, value, ptr, mask, None)?;
            rw.erase(op)
        }
        "masked.gather" => {
            let [ptrs, mask, pass] = rw.operands::<3>(op)?;
            let ty = result_ty(rw, op)?;
            let r = gather(rw, op, ptrs, mask, pass, ty)?;
            rw.replace(op, &[r])
        }
        "masked.scatter" => {
            let [value, ptrs, mask] = rw.operands::<3>(op)?;
            scatter(rw, op, value, ptrs, mask)?;
            rw.erase(op)
        }
        "masked.expandload" => {
            let [ptr, mask, pass] = rw.operands::<3>(op)?;
            let ty = result_ty(rw, op)?;
            let r = expand_load(rw, op, ptr, mask, pass, ty)?;
            rw.replace(op, &[r])
        }
        "masked.compressstore" => {
            let [value, ptr, mask] = rw.operands::<3>(op)?;
            compress_store(rw, op, value, ptr, mask)?;
            rw.erase(op)
        }
        "vector.extract" => {
            let [v] = rw.operands::<1>(op)?;
            let ty = result_ty(rw, op)?;
            let pos = int_attr(rw, op, "pos")?;
            let n = lanes_of(rw, ty)? as i64;
            let mask = (pos..pos + n).collect::<Vec<_>>();
            shuffle_of(rw, op, v, v, &mask, ty)
        }
        "vector.insert" => {
            let [dst, src] = rw.operands::<2>(op)?;
            let ty = result_ty(rw, op)?;
            let pos = int_attr(rw, op, "pos")?;
            let (n, m) = (lanes_of(rw, ty)? as i64, lanes_of(rw, ty_of(rw, src))? as i64);
            // the source widened to the destination's length, then its lanes put in place
            let widen = (0..n).map(|i| if i < m { i } else { 0 }).collect::<Vec<_>>();
            let wide = shuffle(rw, op, src, src, &widen, ty)?;
            let place = (0..n).map(|i| if i >= pos && i < pos + m { n + (i - pos) } else { i }).collect::<Vec<_>>();
            shuffle_of(rw, op, dst, wide, &place, ty)
        }
        "vector.interleave2" => {
            let [a, b] = rw.operands::<2>(op)?;
            let ty = result_ty(rw, op)?;
            let n = lanes_of(rw, ty_of(rw, a))? as i64;
            let mask = (0..n).flat_map(|i| [i, n + i]).collect::<Vec<_>>();
            shuffle_of(rw, op, a, b, &mask, ty)
        }
        "vector.deinterleave2" => {
            let [v] = rw.operands::<1>(op)?;
            let pair = result_ty(rw, op)?;
            let half = match rw.ctx().get_type(pair.base())?.clone() {
                Type::Struct { fields, .. } => fields.first()?.ty,
                _ => return None,
            };
            let n = lanes_of(rw, half)? as i64;
            let even = shuffle(rw, op, v, v, &(0..n).map(|i| 2 * i).collect::<Vec<_>>(), half)?;
            let odd = shuffle(rw, op, v, v, &(0..n).map(|i| 2 * i + 1).collect::<Vec<_>>(), half)?;
            rw.replace_with(op, OpSpec::new("struct.make").operands(&[even, odd]).result(pair))
        }
        "vector.reduce.fadd" | "vector.reduce.fmul" => {
            let [start, v] = rw.operands::<2>(op)?;
            let ty = result_ty(rw, op)?;
            let kind = str_attr(rw, if short.ends_with("fadd") { "add" } else { "mul" });
            rw.replace_with(op, OpSpec::new("vector.reduction").operands(&[v, start]).result(ty).attr("kind", kind))
        }
        "stepvector" => {
            let ty = result_ty(rw, op)?;
            let dims = match rw.ctx().get_type(ty.base())?.clone() {
                Type::Vector { dims, .. } => dims,
                _ => return None,
            };
            let idx_vec = rw.ctx().intern_type(Type::Vector {
                elem: index_ty(rw),
                dims,
            });
            let step = made(rw, op, OpSpec::new("vector.step").result(idx_vec));
            if ty == idx_vec {
                rw.replace(op, &[step])
            } else {
                rw.replace_with(op, OpSpec::new("arith.index_cast").operand(step).result(ty))
            }
        }
        "get.active.lane.mask" => {
            let [base, n] = rw.operands::<2>(op)?;
            let ty = result_ty(rw, op)?;
            let lanes = lanes_of(rw, ty)?;
            let bty = ty_of(rw, base);
            let mut acc = int_c(rw, op, 0, ty);
            for i in 0..lanes {
                let k = int_c(rw, op, i as i128, bty);
                let at = emit(rw, op, "arith.addi", &[base, k], bty);
                let active = cmp(rw, op, "ult", at, n);
                acc = insert(rw, op, active, acc, i, ty);
            }
            rw.replace(op, &[acc])
        }
        "matrix.multiply" => matrix_multiply(rw, op),
        "matrix.transpose" => {
            let [m] = rw.operands::<1>(op)?;
            let ty = result_ty(rw, op)?;
            let (rows, cols) = (int_attr(rw, op, "rows")?, int_attr(rw, op, "columns")?);
            let mut mask = vec![0i64; (rows * cols) as usize];
            for i in 0..rows {
                for j in 0..cols {
                    mask[(j + i * cols) as usize] = i + j * rows;
                }
            }
            shuffle_of(rw, op, m, m, &mask, ty)
        }
        "matrix.column.major.load" => matrix_load(rw, op),
        "matrix.column.major.store" => matrix_store(rw, op),
        _ => vp(rw, op, short),
    }
}

// MARK: types and constants

fn ty_of(rw: &Rw, v: ValueId) -> TypeId {
    rw.module().value(v).ty
}

fn elem_of(rw: &Rw, ty: TypeId) -> TypeId {
    match rw.ctx().get_type(ty.base()) {
        Some(Type::Vector { elem, .. }) => *elem,
        _ => ty,
    }
}

fn lanes_of(rw: &Rw, ty: TypeId) -> Option<usize> {
    match rw.ctx().get_type(ty.base())? {
        Type::Vector { dims, .. } => dims.iter().try_fold(1usize, |n, d| match d {
            VecDim::Fixed(k) => Some(n * *k as usize),
            _ => None,
        }),
        _ => None,
    }
}

fn bits_of(rw: &Rw, ty: TypeId) -> Option<u32> {
    match rw.ctx().get_type(elem_of(rw, ty).base())? {
        Type::Integer(n) => Some(*n),
        Type::Index => Some(rw.module().target.pointer_width()),
        _ => None,
    }
}

/// `ty` with its elements `elem`: `vector<4xi32>` and `i1` is `vector<4xi1>`.
fn with_elem(rw: &Rw, ty: TypeId, elem: TypeId) -> TypeId {
    match rw.ctx().get_type(ty.base()).cloned() {
        Some(Type::Vector { dims, .. }) => rw.ctx().intern_type(Type::Vector { elem, dims }),
        _ => elem,
    }
}

fn bool_of(rw: &Rw, ty: TypeId) -> TypeId {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    with_elem(rw, ty, i1)
}

fn index_ty(rw: &Rw) -> TypeId {
    rw.ctx().intern_type(Type::Index)
}

/// The integer `n` of type `ty`, repeated over the lanes when `ty` is a vector.
fn int_c(rw: &mut Rw, op: OpId, n: i128, ty: TypeId) -> ValueId {
    let elem = elem_of(rw, ty);
    if elem == ty {
        return int_const(rw, op, n, ty);
    }
    let id = rw.module().intern_int(n);
    let lane = AttrValue::Int(id, TokenSpanIndex::INVALID);
    let attr = rw.ctx().intern_attr(AttrValue::Dense { ty, data: DenseData::Splat(Box::new(lane)), span: TokenSpanIndex::INVALID });
    rw.constant(op, attr, ty)
}

/// The float `mantissa * 10^exponent` of type `ty`, repeated over the lanes when `ty` is a vector.
fn float_const(rw: &mut Rw, op: OpId, mantissa: i64, exponent: i64, ty: TypeId) -> ValueId {
    let real = dark_lang_common::value_store::Real::new(rug::Integer::from(mantissa), rug::Integer::from(exponent), true);
    let id = rw.module().buf.value_store.intern_real(real);
    let inner = AttrValue::Real(id, TokenSpanIndex::INVALID);
    let elem = elem_of(rw, ty);
    if elem == ty {
        let inner = rw.ctx().intern_attr(inner);
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        return rw.constant(op, typed, ty);
    }
    let attr = rw.ctx().intern_attr(AttrValue::Dense { ty, data: DenseData::Splat(Box::new(inner)), span: TokenSpanIndex::INVALID });
    rw.constant(op, attr, ty)
}

fn emit(rw: &mut Rw, op: OpId, name: &'static str, operands: &[ValueId], ty: TypeId) -> ValueId {
    made(rw, op, OpSpec::new(name).operands(operands).result(ty))
}

fn cmp(rw: &mut Rw, op: OpId, predicate: &str, a: ValueId, b: ValueId) -> ValueId {
    let res = bool_of(rw, ty_of(rw, a));
    let p = str_attr(rw, predicate);
    made(rw, op, OpSpec::new("arith.cmpi").operands(&[a, b]).result(res).attr("predicate", p))
}

fn sel(rw: &mut Rw, op: OpId, c: ValueId, a: ValueId, b: ValueId) -> ValueId {
    let ty = ty_of(rw, a);
    emit(rw, op, "arith.select", &[c, a, b], ty)
}

/// The smallest and largest signed value of `bits` bits.
fn signed_limits(bits: u32) -> (i128, i128) {
    if bits >= 128 {
        (i128::MIN, i128::MAX)
    } else {
        (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
    }
}

fn extract(rw: &mut Rw, op: OpId, v: ValueId, lane: usize) -> ValueId {
    let ty = elem_of(rw, ty_of(rw, v));
    let at = int_const(rw, op, lane as i128, index_ty(rw));
    emit(rw, op, "vector.extractelement", &[v, at], ty)
}

fn insert(rw: &mut Rw, op: OpId, x: ValueId, v: ValueId, lane: usize, ty: TypeId) -> ValueId {
    let at = int_const(rw, op, lane as i128, index_ty(rw));
    emit(rw, op, "vector.insertelement", &[x, v, at], ty)
}

fn shuffle(rw: &mut Rw, op: OpId, a: ValueId, b: ValueId, mask: &[i64], ty: TypeId) -> Option<ValueId> {
    let values = mask.iter().map(|&i| AttrValue::Int(rw.module().intern_int(i128::from(i)), TokenSpanIndex::INVALID)).collect();
    let attr = rw.ctx().intern_attr(AttrValue::List(values, TokenSpanIndex::INVALID));
    Some(made(rw, op, OpSpec::new("vector.shuffle").operands(&[a, b]).result(ty).attr("mask", attr)))
}

fn shuffle_of(rw: &mut Rw, op: OpId, a: ValueId, b: ValueId, mask: &[i64], ty: TypeId) -> Option<()> {
    let r = shuffle(rw, op, a, b, mask, ty)?;
    rw.replace(op, &[r])
}

// MARK: saturating and overflow-checking integers

fn saturate(rw: &mut Rw, op: OpId, name: &str) -> Option<()> {
    let [a, b] = rw.operands::<2>(op)?;
    let ty = ty_of(rw, a);
    let bits = bits_of(rw, ty)?;
    let flag = bool_of(rw, ty);
    let (min, max) = signed_limits(bits);
    let r = match name {
        "uadd.sat" => {
            let both = rw.create_before(op, OpSpec::new("arith.addui_extended").operands(&[a, b]).result(ty).result(flag));
            let (sum, ovf) = (rw.results(both)[0], rw.results(both)[1]);
            let all = int_c(rw, op, -1, ty);
            sel(rw, op, ovf, all, sum)
        }
        "usub.sat" => {
            let d = emit(rw, op, "arith.subi", &[a, b], ty);
            let below = cmp(rw, op, "ult", a, b);
            let zero = int_c(rw, op, 0, ty);
            sel(rw, op, below, zero, d)
        }
        "sadd.sat" | "ssub.sat" => {
            let add = name == "sadd.sat";
            let r = emit(rw, op, if add { "arith.addi" } else { "arith.subi" }, &[a, b], ty);
            // overflow: for an add, both operands differ in sign from the result; for a subtraction, the operands differ and the result differs from `a`
            let (x, y) = if add {
                (emit(rw, op, "arith.xori", &[r, a], ty), emit(rw, op, "arith.xori", &[r, b], ty))
            } else {
                (emit(rw, op, "arith.xori", &[a, b], ty), emit(rw, op, "arith.xori", &[r, a], ty))
            };
            let z = emit(rw, op, "arith.andi", &[x, y], ty);
            let zero = int_c(rw, op, 0, ty);
            let ovf = cmp(rw, op, "slt", z, zero);
            let negative = cmp(rw, op, "slt", a, zero);
            let (lo, hi) = (int_c(rw, op, min, ty), int_c(rw, op, max, ty));
            let edge = sel(rw, op, negative, lo, hi);
            sel(rw, op, ovf, edge, r)
        }
        "ushl.sat" | "sshl.sat" => {
            let signed = name == "sshl.sat";
            let w = int_c(rw, op, i128::from(bits), ty);
            let zero = int_c(rw, op, 0, ty);
            let inside = cmp(rw, op, "ult", b, w);
            let amount = sel(rw, op, inside, b, zero);
            let shifted = emit(rw, op, "arith.shli", &[a, amount], ty);
            let back = emit(rw, op, if signed { "arith.shrsi" } else { "arith.shrui" }, &[shifted, amount], ty);
            let changed = cmp(rw, op, "ne", back, a);
            let nonzero = cmp(rw, op, "ne", a, zero);
            let ovf = sel(rw, op, inside, changed, nonzero);
            let top = if signed {
                let negative = cmp(rw, op, "slt", a, zero);
                let (lo, hi) = (int_c(rw, op, min, ty), int_c(rw, op, max, ty));
                sel(rw, op, negative, lo, hi)
            } else {
                int_c(rw, op, -1, ty)
            };
            let plain = sel(rw, op, inside, shifted, zero);
            sel(rw, op, ovf, top, plain)
        }
        _ => return None,
    };
    rw.replace(op, &[r])
}

fn with_overflow(rw: &mut Rw, op: OpId, name: &str) -> Option<()> {
    let [a, b] = rw.operands::<2>(op)?;
    let (ty, pair) = (ty_of(rw, a), result_ty(rw, op)?);
    let bits = bits_of(rw, ty)?;
    let flag = bool_of(rw, ty);
    let (value, ovf) = match name {
        "uadd.with.overflow" => {
            let both = rw.create_before(op, OpSpec::new("arith.addui_extended").operands(&[a, b]).result(ty).result(flag));
            (rw.results(both)[0], rw.results(both)[1])
        }
        "usub.with.overflow" => {
            let d = emit(rw, op, "arith.subi", &[a, b], ty);
            (d, cmp(rw, op, "ult", a, b))
        }
        "umul.with.overflow" => {
            let both = rw.create_before(op, OpSpec::new("arith.mului_extended").operands(&[a, b]).result(ty).result(ty));
            let (lo, hi) = (rw.results(both)[0], rw.results(both)[1]);
            let zero = int_c(rw, op, 0, ty);
            (lo, cmp(rw, op, "ne", hi, zero))
        }
        "smul.with.overflow" => {
            let both = rw.create_before(op, OpSpec::new("arith.mulsi_extended").operands(&[a, b]).result(ty).result(ty));
            let (lo, hi) = (rw.results(both)[0], rw.results(both)[1]);
            let shift = int_c(rw, op, i128::from(bits - 1), ty);
            let sign = emit(rw, op, "arith.shrsi", &[lo, shift], ty);
            (lo, cmp(rw, op, "ne", hi, sign))
        }
        _ => {
            let add = name == "sadd.with.overflow";
            let r = emit(rw, op, if add { "arith.addi" } else { "arith.subi" }, &[a, b], ty);
            let (x, y) = if add {
                (emit(rw, op, "arith.xori", &[r, a], ty), emit(rw, op, "arith.xori", &[r, b], ty))
            } else {
                (emit(rw, op, "arith.xori", &[a, b], ty), emit(rw, op, "arith.xori", &[r, a], ty))
            };
            let z = emit(rw, op, "arith.andi", &[x, y], ty);
            let zero = int_c(rw, op, 0, ty);
            (r, cmp(rw, op, "slt", z, zero))
        }
    };
    rw.replace_with(op, OpSpec::new("struct.make").operands(&[value, ovf]).result(pair))
}

fn bitreverse(rw: &mut Rw, op: OpId) -> Option<()> {
    let [x] = rw.operands::<1>(op)?;
    let ty = ty_of(rw, x);
    let bits = bits_of(rw, ty)?;
    if bits == 1 {
        return rw.replace(op, &[x]);
    }
    // only the widths of whole bytes that are a power of two: the bit groups swap in 1, 2 and 4, and the bytes with `bswap`
    if !bits.is_power_of_two() || bits < 8 {
        return None;
    }
    let mut x = x;
    for s in [1u32, 2, 4] {
        let mut mask = 0u128;
        for i in 0..bits {
            if (i / s) % 2 == 0 {
                mask |= 1u128 << i;
            }
        }
        let m = int_c(rw, op, mask as i128, ty);
        let k = int_c(rw, op, i128::from(s), ty);
        let high = emit(rw, op, "arith.shrui", &[x, k], ty);
        let high = emit(rw, op, "arith.andi", &[high, m], ty);
        let low = emit(rw, op, "arith.andi", &[x, m], ty);
        let low = emit(rw, op, "arith.shli", &[low, k], ty);
        x = emit(rw, op, "arith.ori", &[high, low], ty);
    }
    if bits > 8 {
        x = emit(rw, op, "math.bswap", &[x], ty);
    }
    rw.replace(op, &[x])
}

fn ptrmask(rw: &mut Rw, op: OpId) -> Option<()> {
    let [ptr, mask] = rw.operands::<2>(op)?;
    let ty = result_ty(rw, op)?;
    let wide = rw.ctx().intern_type(Type::Integer(rw.module().target.pointer_width()));
    let as_int = emit(rw, op, "llvm.ptrtoint", &[ptr], wide);
    let mask_ty = ty_of(rw, mask);
    let mask = if mask_ty == wide { mask } else { emit(rw, op, "arith.extui", &[mask], wide) };
    let kept = emit(rw, op, "arith.andi", &[as_int, mask], wide);
    rw.replace_with(op, OpSpec::new("llvm.inttoptr").operand(kept).result(ty))
}

/// Copies through a buffer of its own, so the two ranges may overlap.
fn memmove(rw: &mut Rw, op: OpId) -> Option<()> {
    let [dst, src, len] = rw.operands::<3>(op)?;
    let ptr = ty_of(rw, dst);
    let tmp = {
        let spec = build::alloca_bytes(rw.ctx(), len, ptr);
        made(rw, op, spec)
    };
    copy_bytes(rw, op, src, tmp, len, ptr)?;
    copy_bytes(rw, op, tmp, dst, len, ptr)?;
    rw.erase(op)
}

fn copy_bytes(rw: &mut Rw, op: OpId, from: ValueId, to: ValueId, len: ValueId, ptr: TypeId) -> Option<()> {
    let i8t = rw.ctx().intern_type(Type::Integer(8));
    byte_loop(rw, op, len, |rw, block, iv| {
        let a = build::gep(rw.ctx(), rw.module(), from, iv, i8t, ptr);
        let a = at_end(rw, block, a);
        let b = build::gep(rw.ctx(), rw.module(), to, iv, i8t, ptr);
        let b = at_end(rw, block, b);
        let byte = at_end(rw, block, OpSpec::new("llvm.load").operand(a).result(i8t));
        rw.create_at_end(block, OpSpec::new("llvm.store").operands(&[byte, b]));
        Some(())
    })
}

// MARK: floats

/// `frexp(x)`: the fraction in `[0.5, 1)` and the power of two, `(x, 0)` for zero, infinity and NaN.
fn frexp(rw: &mut Rw, op: OpId) -> Option<()> {
    let [x] = rw.operands::<1>(op)?;
    let (ty, pair) = (ty_of(rw, x), result_ty(rw, op)?);
    let i32t = rw.ctx().intern_type(Type::Integer(32));
    let exp_ty = with_elem(rw, ty, i32t);
    let (width, mantissa, exp_bits) = match rw.ctx().get_type(elem_of(rw, ty).base())? {
        Type::Float(FloatKind::F16) => (16u32, 10u32, 5u32),
        Type::Float(FloatKind::BF16) => (16, 7, 8),
        Type::Float(FloatKind::F32) => (32, 23, 8),
        Type::Float(FloatKind::F64) => (64, 52, 11),
        _ => return None,
    };
    let int_ty = with_elem(rw, ty, rw.ctx().intern_type(Type::Integer(width)));
    let bias = (1i128 << (exp_bits - 1)) - 1;
    let exp_mask = (1i128 << exp_bits) - 1;
    let m = int_c(rw, op, i128::from(mantissa), int_ty);
    let emask = int_c(rw, op, exp_mask, int_ty);
    let zero = int_c(rw, op, 0, int_ty);
    let sign_free = int_c(rw, op, (1i128 << (width - 1)) - 1, int_ty);
    // a subnormal number is scaled into the normal range first, and the scale taken out of the exponent
    let bits = emit(rw, op, "arith.bitcast", &[x], int_ty);
    let exp0 = {
        let shifted = emit(rw, op, "arith.shrui", &[bits, m], int_ty);
        emit(rw, op, "arith.andi", &[shifted, emask], int_ty)
    };
    let magnitude = emit(rw, op, "arith.andi", &[bits, sign_free], int_ty);
    let exp_zero = cmp(rw, op, "eq", exp0, zero);
    let nonzero = cmp(rw, op, "ne", magnitude, zero);
    let subnormal = emit(rw, op, "arith.andi", &[exp_zero, nonzero], bool_of(rw, ty));
    let scale = float_const(rw, op, 1i64 << (mantissa + 1), 0, ty);
    let scaled = emit(rw, op, "arith.mulf", &[x, scale], ty);
    let y = sel(rw, op, subnormal, scaled, x);
    let ybits = emit(rw, op, "arith.bitcast", &[y], int_ty);
    let exp = {
        let shifted = emit(rw, op, "arith.shrui", &[ybits, m], int_ty);
        emit(rw, op, "arith.andi", &[shifted, emask], int_ty)
    };
    let special = {
        let none = cmp(rw, op, "eq", exp, zero);
        let wild = cmp(rw, op, "eq", exp, emask);
        emit(rw, op, "arith.ori", &[none, wild], bool_of(rw, ty))
    };
    // the fraction: the exponent field replaced by `bias - 1`, which is 2^-1
    let keep = int_c(rw, op, !(exp_mask << mantissa) & ((1i128 << width) - 1), int_ty);
    let half = int_c(rw, op, (bias - 1) << mantissa, int_ty);
    let kept = emit(rw, op, "arith.andi", &[ybits, keep], int_ty);
    let fraction_bits = emit(rw, op, "arith.ori", &[kept, half], int_ty);
    let fraction = emit(rw, op, "arith.bitcast", &[fraction_bits], ty);
    let power = {
        let field = if width == 32 { exp } else if width < 32 { emit(rw, op, "arith.extui", &[exp], exp_ty) } else { emit(rw, op, "arith.trunci", &[exp], exp_ty) };
        let unbiased = {
            let b = int_c(rw, op, bias - 1, exp_ty);
            emit(rw, op, "arith.subi", &[field, b], exp_ty)
        };
        let k = int_c(rw, op, i128::from(mantissa + 1), exp_ty);
        let none = int_c(rw, op, 0, exp_ty);
        let taken = sel(rw, op, subnormal, k, none);
        emit(rw, op, "arith.subi", &[unbiased, taken], exp_ty)
    };
    let value = sel(rw, op, special, x, fraction);
    let none = int_c(rw, op, 0, exp_ty);
    let power = sel(rw, op, special, none, power);
    rw.replace_with(op, OpSpec::new("struct.make").operands(&[value, power]).result(pair))
}

/// `is.fpclass(x, classes)`: the test of each class in the mask, or-ed. The bits are LLVM's: 0 signaling NaN, 1 quiet NaN, 2 negative infinity, 3 negative
/// normal, 4 negative subnormal, 5 negative zero, 6 positive zero, 7 positive subnormal, 8 positive normal, 9 positive infinity.
fn is_fpclass(rw: &mut Rw, op: OpId) -> Option<()> {
    let [x] = rw.operands::<1>(op)?;
    let ty = ty_of(rw, x);
    let res = result_ty(rw, op)?;
    let classes = int_attr(rw, op, "bit")?;
    let (width, mantissa, exp_bits) = match rw.ctx().get_type(elem_of(rw, ty).base())? {
        Type::Float(FloatKind::F16) => (16u32, 10u32, 5u32),
        Type::Float(FloatKind::BF16) => (16, 7, 8),
        Type::Float(FloatKind::F32) => (32, 23, 8),
        Type::Float(FloatKind::F64) => (64, 52, 11),
        _ => return None,
    };
    let int_ty = with_elem(rw, ty, rw.ctx().intern_type(Type::Integer(width)));
    let bits = emit(rw, op, "arith.bitcast", &[x], int_ty);
    let zero = int_c(rw, op, 0, int_ty);
    let negative = cmp(rw, op, "slt", bits, zero);
    let positive = cmp(rw, op, "sge", bits, zero);
    let sign_free = int_c(rw, op, (1i128 << (width - 1)) - 1, int_ty);
    let magnitude = emit(rw, op, "arith.andi", &[bits, sign_free], int_ty);
    let exp_mask = (1i128 << exp_bits) - 1;
    let inf_bits = int_c(rw, op, exp_mask << mantissa, int_ty);
    let is_zero = cmp(rw, op, "eq", magnitude, zero);
    let is_inf = cmp(rw, op, "eq", magnitude, inf_bits);
    let is_nan = cmp(rw, op, "ugt", magnitude, inf_bits);
    let hidden = int_c(rw, op, 1i128 << mantissa, int_ty);
    let is_sub = {
        let below = cmp(rw, op, "ult", magnitude, hidden);
        let not_zero = cmp(rw, op, "ne", magnitude, zero);
        emit(rw, op, "arith.andi", &[below, not_zero], res)
    };
    let is_normal = {
        let above = cmp(rw, op, "uge", magnitude, hidden);
        let finite = cmp(rw, op, "ult", magnitude, inf_bits);
        emit(rw, op, "arith.andi", &[above, finite], res)
    };
    let quiet_bit = int_c(rw, op, 1i128 << (mantissa - 1), int_ty);
    let quiet = {
        let has = emit(rw, op, "arith.andi", &[bits, quiet_bit], int_ty);
        cmp(rw, op, "ne", has, zero)
    };
    let not_quiet = {
        let t = int_c(rw, op, 1, res);
        emit(rw, op, "arith.xori", &[quiet, t], res)
    };
    let mut acc: Option<ValueId> = None;
    let mut add = |rw: &mut Rw, test: ValueId| {
        acc = Some(match acc {
            Some(a) => emit(rw, op, "arith.ori", &[a, test], res),
            None => test,
        });
    };
    for bit in 0..10 {
        if classes & (1 << bit) == 0 {
            continue;
        }
        let test = match bit {
            0 => emit(rw, op, "arith.andi", &[is_nan, not_quiet], res),
            1 => emit(rw, op, "arith.andi", &[is_nan, quiet], res),
            2 => emit(rw, op, "arith.andi", &[is_inf, negative], res),
            3 => emit(rw, op, "arith.andi", &[is_normal, negative], res),
            4 => emit(rw, op, "arith.andi", &[is_sub, negative], res),
            5 => emit(rw, op, "arith.andi", &[is_zero, negative], res),
            6 => emit(rw, op, "arith.andi", &[is_zero, positive], res),
            7 => emit(rw, op, "arith.andi", &[is_sub, positive], res),
            8 => emit(rw, op, "arith.andi", &[is_normal, positive], res),
            _ => emit(rw, op, "arith.andi", &[is_inf, positive], res),
        };
        add(rw, test);
    }
    let r = match acc {
        Some(r) => r,
        None => int_c(rw, op, 0, res),
    };
    rw.replace(op, &[r])
}

// MARK: memory

/// A one-element scratch cell of type `elem`, where a masked-off lane reads or writes instead of memory.
fn scratch(rw: &mut Rw, op: OpId, elem: TypeId, ptr: TypeId) -> ValueId {
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let one = int_const(rw, op, 1, i64t);
    let elem = byte_attr(rw, elem);
    made(rw, op, OpSpec::new("llvm.alloca").operand(one).result(ptr).attr("elem_type", elem))
}

fn lane_ptr(rw: &mut Rw, op: OpId, base: ValueId, lane: ValueId, elem: TypeId, ptr: TypeId) -> ValueId {
    let spec = build::gep(rw.ctx(), rw.module(), base, lane, elem, ptr);
    made(rw, op, spec)
}

/// The lane `i` is on: its bit in `mask`, and below `evl` when there is one.
fn active_lane(rw: &mut Rw, op: OpId, mask: ValueId, evl: Option<ValueId>, i: usize) -> ValueId {
    let m = extract(rw, op, mask, i);
    match evl {
        None => m,
        Some(evl) => {
            let ety = ty_of(rw, evl);
            let k = int_c(rw, op, i as i128, ety);
            let inside = cmp(rw, op, "ult", k, evl);
            emit(rw, op, "arith.andi", &[m, inside], ty_of(rw, m))
        }
    }
}

/// `masked.load` and `vp.load`: each lane is read through its own address, or through the scratch cell when it is off.
fn masked_load(rw: &mut Rw, op: OpId, ptr: ValueId, mask: ValueId, pass: Option<ValueId>, ty: TypeId, evl: Option<ValueId>) -> Option<ValueId> {
    let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
    let pty = ty_of(rw, ptr);
    let cell = scratch(rw, op, elem, pty);
    let mut acc = match pass {
        Some(p) => p,
        None => made(rw, op, OpSpec::new("ub.poison").result(ty)),
    };
    for i in 0..lanes {
        let on = active_lane(rw, op, mask, evl, i);
        let at = int_const(rw, op, i as i128, index_ty(rw));
        let from = lane_ptr(rw, op, ptr, at, elem, pty);
        let chosen = sel(rw, op, on, from, cell);
        let x = made(rw, op, OpSpec::new("llvm.load").operand(chosen).result(elem));
        let old = extract(rw, op, acc, i);
        let kept = sel(rw, op, on, x, old);
        acc = insert(rw, op, kept, acc, i, ty);
    }
    Some(acc)
}

fn masked_store(rw: &mut Rw, op: OpId, value: ValueId, ptr: ValueId, mask: ValueId, evl: Option<ValueId>) -> Option<()> {
    let ty = ty_of(rw, value);
    let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
    let pty = ty_of(rw, ptr);
    let cell = scratch(rw, op, elem, pty);
    for i in 0..lanes {
        let on = active_lane(rw, op, mask, evl, i);
        let at = int_const(rw, op, i as i128, index_ty(rw));
        let to = lane_ptr(rw, op, ptr, at, elem, pty);
        let chosen = sel(rw, op, on, to, cell);
        let x = extract(rw, op, value, i);
        rw.create_before(op, OpSpec::new("llvm.store").operands(&[x, chosen]));
    }
    Some(())
}

fn gather(rw: &mut Rw, op: OpId, ptrs: ValueId, mask: ValueId, pass: ValueId, ty: TypeId) -> Option<ValueId> {
    let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
    let pty = elem_of(rw, ty_of(rw, ptrs));
    let cell = scratch(rw, op, elem, pty);
    let mut acc = pass;
    for i in 0..lanes {
        let on = active_lane(rw, op, mask, None, i);
        let from = extract(rw, op, ptrs, i);
        let chosen = sel(rw, op, on, from, cell);
        let x = made(rw, op, OpSpec::new("llvm.load").operand(chosen).result(elem));
        let old = extract(rw, op, acc, i);
        let kept = sel(rw, op, on, x, old);
        acc = insert(rw, op, kept, acc, i, ty);
    }
    Some(acc)
}

fn scatter(rw: &mut Rw, op: OpId, value: ValueId, ptrs: ValueId, mask: ValueId) -> Option<()> {
    let ty = ty_of(rw, value);
    let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
    let pty = elem_of(rw, ty_of(rw, ptrs));
    let cell = scratch(rw, op, elem, pty);
    for i in 0..lanes {
        let on = active_lane(rw, op, mask, None, i);
        let to = extract(rw, op, ptrs, i);
        let chosen = sel(rw, op, on, to, cell);
        let x = extract(rw, op, value, i);
        rw.create_before(op, OpSpec::new("llvm.store").operands(&[x, chosen]));
    }
    Some(())
}

/// The lanes that are on read consecutive elements, in order.
fn expand_load(rw: &mut Rw, op: OpId, ptr: ValueId, mask: ValueId, pass: ValueId, ty: TypeId) -> Option<ValueId> {
    let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
    let pty = ty_of(rw, ptr);
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let cell = scratch(rw, op, elem, pty);
    let mut acc = pass;
    let mut next = int_c(rw, op, 0, i64t);
    for i in 0..lanes {
        let on = active_lane(rw, op, mask, None, i);
        let from = lane_ptr(rw, op, ptr, next, elem, pty);
        let chosen = sel(rw, op, on, from, cell);
        let x = made(rw, op, OpSpec::new("llvm.load").operand(chosen).result(elem));
        let old = extract(rw, op, acc, i);
        let kept = sel(rw, op, on, x, old);
        acc = insert(rw, op, kept, acc, i, ty);
        let one = int_c(rw, op, 1, i64t);
        let bumped = emit(rw, op, "arith.addi", &[next, one], i64t);
        next = sel(rw, op, on, bumped, next);
    }
    Some(acc)
}

/// The lanes that are on are written to consecutive elements, in order.
fn compress_store(rw: &mut Rw, op: OpId, value: ValueId, ptr: ValueId, mask: ValueId) -> Option<()> {
    let ty = ty_of(rw, value);
    let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
    let pty = ty_of(rw, ptr);
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let cell = scratch(rw, op, elem, pty);
    let mut next = int_c(rw, op, 0, i64t);
    for i in 0..lanes {
        let on = active_lane(rw, op, mask, None, i);
        let to = lane_ptr(rw, op, ptr, next, elem, pty);
        let chosen = sel(rw, op, on, to, cell);
        let x = extract(rw, op, value, i);
        rw.create_before(op, OpSpec::new("llvm.store").operands(&[x, chosen]));
        let one = int_c(rw, op, 1, i64t);
        let bumped = emit(rw, op, "arith.addi", &[next, one], i64t);
        next = sel(rw, op, on, bumped, next);
    }
    Some(())
}

// MARK: matrices (column-major, as LLVM's)

fn is_float(rw: &Rw, ty: TypeId) -> bool {
    matches!(rw.ctx().get_type(elem_of(rw, ty).base()), Some(Type::Float(_)))
}

fn matrix_multiply(rw: &mut Rw, op: OpId) -> Option<()> {
    let [a, b] = rw.operands::<2>(op)?;
    let ty = result_ty(rw, op)?;
    let elem = elem_of(rw, ty);
    let (lr, lc, rc) = (int_attr(rw, op, "lhs_rows")? as usize, int_attr(rw, op, "lhs_columns")? as usize, int_attr(rw, op, "rhs_columns")? as usize);
    let float = is_float(rw, ty);
    let (mul, add) = if float { ("arith.mulf", "arith.addf") } else { ("arith.muli", "arith.addi") };
    let mut acc = made(rw, op, OpSpec::new("ub.poison").result(ty));
    for j in 0..rc {
        for i in 0..lr {
            let mut sum: Option<ValueId> = None;
            for k in 0..lc {
                let x = extract(rw, op, a, i + k * lr);
                let y = extract(rw, op, b, k + j * lc);
                let p = emit(rw, op, mul, &[x, y], elem);
                sum = Some(match sum {
                    Some(s) => emit(rw, op, add, &[s, p], elem),
                    None => p,
                });
            }
            let sum = sum?;
            acc = insert(rw, op, sum, acc, i + j * lr, ty);
        }
    }
    rw.replace(op, &[acc])
}

fn matrix_load(rw: &mut Rw, op: OpId) -> Option<()> {
    let [ptr, stride] = rw.operands::<2>(op)?;
    let ty = result_ty(rw, op)?;
    let elem = elem_of(rw, ty);
    let (rows, cols) = (int_attr(rw, op, "rows")? as usize, int_attr(rw, op, "columns")? as usize);
    let (pty, sty) = (ty_of(rw, ptr), ty_of(rw, stride));
    let mut acc = made(rw, op, OpSpec::new("ub.poison").result(ty));
    for j in 0..cols {
        let jc = int_c(rw, op, j as i128, sty);
        let column = emit(rw, op, "arith.muli", &[stride, jc], sty);
        for i in 0..rows {
            let ic = int_c(rw, op, i as i128, sty);
            let at = emit(rw, op, "arith.addi", &[column, ic], sty);
            let from = lane_ptr(rw, op, ptr, at, elem, pty);
            let x = made(rw, op, OpSpec::new("llvm.load").operand(from).result(elem));
            acc = insert(rw, op, x, acc, i + j * rows, ty);
        }
    }
    rw.replace(op, &[acc])
}

fn matrix_store(rw: &mut Rw, op: OpId) -> Option<()> {
    let [value, ptr, stride] = rw.operands::<3>(op)?;
    let ty = ty_of(rw, value);
    let elem = elem_of(rw, ty);
    let (rows, cols) = (int_attr(rw, op, "rows")? as usize, int_attr(rw, op, "columns")? as usize);
    let (pty, sty) = (ty_of(rw, ptr), ty_of(rw, stride));
    for j in 0..cols {
        let jc = int_c(rw, op, j as i128, sty);
        let column = emit(rw, op, "arith.muli", &[stride, jc], sty);
        for i in 0..rows {
            let ic = int_c(rw, op, i as i128, sty);
            let at = emit(rw, op, "arith.addi", &[column, ic], sty);
            let to = lane_ptr(rw, op, ptr, at, elem, pty);
            let x = extract(rw, op, value, i + j * rows);
            rw.create_before(op, OpSpec::new("llvm.store").operands(&[x, to]));
        }
    }
    rw.erase(op)
}

// MARK: vector-predicated

/// The `vp.*` ops. A lane that is off (its mask bit is clear, or it is at or above the vector length) has no value, so an op that cannot fault is the plain op
/// on all the lanes; the ones that can (a division) or that read the mask (a reduction, a select, a load or a store) are written lane by lane.
fn vp(rw: &mut Rw, op: OpId, name: &str) -> Option<()> {
    let plain: Option<(&'static str, usize)> = match name {
        "vp.add" => Some(("arith.addi", 2)),
        "vp.sub" => Some(("arith.subi", 2)),
        "vp.mul" => Some(("arith.muli", 2)),
        "vp.and" => Some(("arith.andi", 2)),
        "vp.or" => Some(("arith.ori", 2)),
        "vp.xor" => Some(("arith.xori", 2)),
        "vp.shl" => Some(("arith.shli", 2)),
        "vp.lshr" => Some(("arith.shrui", 2)),
        "vp.ashr" => Some(("arith.shrsi", 2)),
        "vp.fadd" => Some(("arith.addf", 2)),
        "vp.fsub" => Some(("arith.subf", 2)),
        "vp.fmul" => Some(("arith.mulf", 2)),
        "vp.fdiv" => Some(("arith.divf", 2)),
        "vp.frem" => Some(("arith.remf", 2)),
        "vp.smax" => Some(("arith.maxsi", 2)),
        "vp.smin" => Some(("arith.minsi", 2)),
        "vp.umax" => Some(("arith.maxui", 2)),
        "vp.umin" => Some(("arith.minui", 2)),
        "vp.fneg" => Some(("arith.negf", 1)),
        "vp.fma" | "vp.fmuladd" => Some(("math.fma", 3)),
        "vp.sext" => Some(("arith.extsi", 1)),
        "vp.zext" => Some(("arith.extui", 1)),
        "vp.trunc" => Some(("arith.trunci", 1)),
        "vp.fpext" => Some(("arith.extf", 1)),
        "vp.fptrunc" => Some(("arith.truncf", 1)),
        "vp.fptosi" => Some(("arith.fptosi", 1)),
        "vp.fptoui" => Some(("arith.fptoui", 1)),
        "vp.sitofp" => Some(("arith.sitofp", 1)),
        "vp.uitofp" => Some(("arith.uitofp", 1)),
        "vp.ptrtoint" => Some(("llvm.ptrtoint", 1)),
        "vp.inttoptr" => Some(("llvm.inttoptr", 1)),
        _ => None,
    };
    if let Some((to, arity)) = plain {
        let operands = operands_of(rw, op);
        let ty = result_ty(rw, op)?;
        return rw.replace_with(op, OpSpec::new(to).operands(operands.get(..arity)?).result(ty));
    }
    match name {
        "vp.sdiv" | "vp.udiv" | "vp.srem" | "vp.urem" => {
            let [a, b, mask, evl] = rw.operands::<4>(op)?;
            let ty = result_ty(rw, op)?;
            let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
            let to = match name {
                "vp.sdiv" => "arith.divsi",
                "vp.udiv" => "arith.divui",
                "vp.srem" => "arith.remsi",
                _ => "arith.remui",
            };
            let mut acc = made(rw, op, OpSpec::new("ub.poison").result(ty));
            for i in 0..lanes {
                let on = active_lane(rw, op, mask, Some(evl), i);
                let (x, y) = (extract(rw, op, a, i), extract(rw, op, b, i));
                // a lane that is off divides by one, so it cannot trap
                let one = int_c(rw, op, 1, elem);
                let divisor = sel(rw, op, on, y, one);
                let r = emit(rw, op, to, &[x, divisor], elem);
                acc = insert(rw, op, r, acc, i, ty);
            }
            rw.replace(op, &[acc])
        }
        "vp.select" => {
            let [c, a, b, _evl] = rw.operands::<4>(op)?;
            let ty = result_ty(rw, op)?;
            rw.replace_with(op, OpSpec::new("arith.select").operands(&[c, a, b]).result(ty))
        }
        "vp.merge" => {
            let [c, a, b, pivot] = rw.operands::<4>(op)?;
            let ty = result_ty(rw, op)?;
            let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
            let mut acc = made(rw, op, OpSpec::new("ub.poison").result(ty));
            for i in 0..lanes {
                let on = active_lane(rw, op, c, Some(pivot), i);
                let (x, y) = (extract(rw, op, a, i), extract(rw, op, b, i));
                let r = sel(rw, op, on, x, y);
                let _ = elem;
                acc = insert(rw, op, r, acc, i, ty);
            }
            rw.replace(op, &[acc])
        }
        "vp.load" => {
            let [ptr, mask, evl] = rw.operands::<3>(op)?;
            let ty = result_ty(rw, op)?;
            let r = masked_load(rw, op, ptr, mask, None, ty, Some(evl))?;
            rw.replace(op, &[r])
        }
        "vp.store" => {
            let [value, ptr, mask, evl] = rw.operands::<4>(op)?;
            masked_store(rw, op, value, ptr, mask, Some(evl))?;
            rw.erase(op)
        }
        "experimental.vp.strided.load" => {
            let [ptr, stride, mask, evl] = rw.operands::<4>(op)?;
            let ty = result_ty(rw, op)?;
            let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
            let (pty, sty) = (ty_of(rw, ptr), ty_of(rw, stride));
            let i8t = rw.ctx().intern_type(Type::Integer(8));
            let cell = scratch(rw, op, elem, pty);
            let mut acc = made(rw, op, OpSpec::new("ub.poison").result(ty));
            for i in 0..lanes {
                let on = active_lane(rw, op, mask, Some(evl), i);
                let k = int_c(rw, op, i as i128, sty);
                let bytes = emit(rw, op, "arith.muli", &[stride, k], sty);
                let from = lane_ptr(rw, op, ptr, bytes, i8t, pty);
                let chosen = sel(rw, op, on, from, cell);
                let x = made(rw, op, OpSpec::new("llvm.load").operand(chosen).result(elem));
                acc = insert(rw, op, x, acc, i, ty);
            }
            rw.replace(op, &[acc])
        }
        "experimental.vp.strided.store" => {
            let [value, ptr, stride, mask, evl] = rw.operands::<5>(op)?;
            let ty = ty_of(rw, value);
            let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
            let (pty, sty) = (ty_of(rw, ptr), ty_of(rw, stride));
            let i8t = rw.ctx().intern_type(Type::Integer(8));
            let cell = scratch(rw, op, elem, pty);
            for i in 0..lanes {
                let on = active_lane(rw, op, mask, Some(evl), i);
                let k = int_c(rw, op, i as i128, sty);
                let bytes = emit(rw, op, "arith.muli", &[stride, k], sty);
                let to = lane_ptr(rw, op, ptr, bytes, i8t, pty);
                let chosen = sel(rw, op, on, to, cell);
                let x = extract(rw, op, value, i);
                rw.create_before(op, OpSpec::new("llvm.store").operands(&[x, chosen]));
            }
            rw.erase(op)
        }
        reduce if reduce.starts_with("vp.reduce.") => {
            let [start, v, mask, evl] = rw.operands::<4>(op)?;
            let ty = ty_of(rw, v);
            let (elem, lanes) = (elem_of(rw, ty), lanes_of(rw, ty)?);
            let to = match reduce {
                "vp.reduce.add" => "arith.addi",
                "vp.reduce.mul" => "arith.muli",
                "vp.reduce.and" => "arith.andi",
                "vp.reduce.or" => "arith.ori",
                "vp.reduce.xor" => "arith.xori",
                "vp.reduce.smax" => "arith.maxsi",
                "vp.reduce.smin" => "arith.minsi",
                "vp.reduce.umax" => "arith.maxui",
                "vp.reduce.umin" => "arith.minui",
                "vp.reduce.fadd" => "arith.addf",
                "vp.reduce.fmul" => "arith.mulf",
                "vp.reduce.fmax" => "arith.maxnumf",
                "vp.reduce.fmin" => "arith.minnumf",
                _ => return None,
            };
            let mut acc = start;
            for i in 0..lanes {
                let on = active_lane(rw, op, mask, Some(evl), i);
                let x = extract(rw, op, v, i);
                let next = emit(rw, op, to, &[acc, x], elem);
                acc = sel(rw, op, on, next, acc);
            }
            rw.replace(op, &[acc])
        }
        _ => None,
    }
}

/// What an intrinsic of [`NAMES`] does, for the editor's hover.
pub fn describe(name: &str) -> Option<String> {
    let short = name.strip_prefix("llvm.intr.").unwrap_or(name);
    let text = match short {
        "uadd.sat" | "sadd.sat" => "Adds, and stops at the largest value of the type instead of wrapping (the smallest, for a negative signed overflow).",
        "usub.sat" | "ssub.sat" => "Subtracts, and stops at the smallest value of the type instead of wrapping (the largest, for a positive signed overflow).",
        "ushl.sat" | "sshl.sat" => "Shifts left, and gives the largest value of the type (the smallest, for a negative signed one) when bits would be lost.",
        "uadd.with.overflow" | "sadd.with.overflow" => "Adds, and gives the wrapped sum with a flag that says whether it overflowed, as `!llvm.struct<(T, i1)>`.",
        "usub.with.overflow" | "ssub.with.overflow" => "Subtracts, and gives the wrapped difference with a flag that says whether it overflowed, as `!llvm.struct<(T, i1)>`.",
        "umul.with.overflow" | "smul.with.overflow" => "Multiplies, and gives the wrapped product with a flag that says whether it overflowed, as `!llvm.struct<(T, i1)>`.",
        "bitreverse" => "Reverses the order of the bits of an integer.",
        "memmove" => "Copies bytes between ranges that may overlap (`dst`, `src`, `len`).",
        "ptrmask" => "Clears the bits of a pointer that are clear in the mask.",
        "llvm.addrspacecast" | "addrspacecast" => "Converts a pointer from one address space to another.",
        "exp10" => "`10` raised to a float.",
        "sincos" => "The sine and the cosine of a float, as `!llvm.struct<(T, T)>`.",
        "frexp" => "Splits a float into a fraction in `[0.5, 1)` and a power of two, as `!llvm.struct<(T, i32)>`.",
        "is.fpclass" => "Tests which class a float is in: the `bit` mask has one bit for each of signaling NaN, quiet NaN, ±infinity, ±normal, ±subnormal and ±zero.",
        "is.constant" => "Whether the value is a compile-time constant (the VM says no).",
        "expect.with.probability" => "The value, with a hint of how likely it is to equal the expected one.",
        "experimental.constrained.fpext" | "experimental.constrained.fptrunc" | "experimental.constrained.sitofp" | "experimental.constrained.uitofp" => {
            "A float conversion with the rounding mode and exception behavior written on the op."
        }
        "vscale" => "The factor a scalable vector is a multiple of (1 in the VM).",
        "stacksave" => "A token for the current stack position, for `stackrestore`.",
        "stackrestore" => "Returns the stack to a position `stacksave` gave.",
        "invariant.start" => "Says that memory does not change from here until `invariant.end`.",
        "invariant.end" => "Ends an `invariant.start`.",
        "launder.invariant.group" | "strip.invariant.group" => "The same pointer, with what the optimizer knows about its invariant group forgotten or removed.",
        "threadlocal.address" => "The address of a thread-local global for this thread.",
        "ssa.copy" => "A copy of a value that the optimizer treats as a new one.",
        "ptr.annotation" | "var.annotation" => "Attaches a string annotation to a pointer or a variable.",
        "masked.load" => "Loads the lanes whose mask bit is set from consecutive addresses; the others take the pass-through vector. A lane that is off is not read.",
        "masked.store" => "Stores the lanes whose mask bit is set to consecutive addresses. A lane that is off is not written.",
        "masked.gather" => "Loads each lane that is on from its own pointer in a vector of pointers; the others take the pass-through vector.",
        "masked.scatter" => "Stores each lane that is on to its own pointer in a vector of pointers.",
        "masked.expandload" => "Loads consecutive elements into the lanes that are on, in order; the others take the pass-through vector.",
        "masked.compressstore" => "Stores the lanes that are on to consecutive addresses, in order.",
        "vector.extract" => "Takes a fixed-size part of a vector, starting at lane `pos`.",
        "vector.insert" => "Puts a vector into a larger one, starting at lane `pos`.",
        "vector.interleave2" => "Alternates the lanes of two vectors: `a0 b0 a1 b1 ...`.",
        "vector.deinterleave2" => "Splits a vector into its even and its odd lanes, as `!llvm.struct<(V, V)>`.",
        "vector.reduce.fadd" | "vector.reduce.fmul" => "Reduces the lanes of a float vector in order, starting from the first operand.",
        "stepvector" => "The vector `0, 1, 2, ...`.",
        "get.active.lane.mask" => "A mask whose lane `i` is on while `base + i` is below the limit.",
        "matrix.multiply" => "Multiplies two column-major matrices held in vectors (`lhs_rows`, `lhs_columns`, `rhs_columns`).",
        "matrix.transpose" => "Transposes a column-major matrix held in a vector (`rows`, `columns`).",
        "matrix.column.major.load" => "Loads a column-major matrix from memory with a stride between columns (`rows`, `columns`).",
        "matrix.column.major.store" => "Stores a column-major matrix to memory with a stride between columns (`rows`, `columns`).",
        "vp.load" | "vp.store" | "experimental.vp.strided.load" | "experimental.vp.strided.store" => {
            "Vector-predicated memory access: only the lanes that are on (mask bit set, and below `evl`) touch memory."
        }
        "vp.select" => "Vector-predicated `select`; lanes at or above `evl` have no value.",
        "vp.merge" => "Vector-predicated merge: lanes below the pivot take the first vector where the condition holds, the others take the second.",
        "vp.sdiv" | "vp.udiv" | "vp.srem" | "vp.urem" => "Vector-predicated division: a lane that is off does not divide, so it cannot trap.",
        s if s.starts_with("vp.reduce.") => "Vector-predicated reduction, starting from the first operand: only the lanes that are on (mask bit set, and below `evl`) count.",
        s if s.starts_with("vp.") => "Vector-predicated form of the plain operation: lanes that are off (mask bit clear, or at or above `evl`) have no value.",
        _ => return None,
    };
    Some(text.to_owned())
}

/// Whether the VM runs an op of the dialect: `"lowered to core ops"`, or not (it goes to the JIT as MLIR's own op).
pub fn vm_status(lowered: bool) -> &'static str {
    if lowered { "VM: lowered to core ops. JIT: MLIR's own op." } else { "VM: not supported (it is refused when the VM lowers). JIT: MLIR's own op." }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::{dialects::tables::LLVM_TABLE, ir::dialect::dialect::IrDialect};

    #[test]
    fn every_lowered_intrinsic_is_declared_and_described() {
        let declared = LLVM_TABLE.valid_ops();
        for name in NAMES {
            assert!(declared.contains(name), "{name} is lowered but not declared");
            assert!(describe(name).is_some(), "{name} has no description for the editor");
        }
    }
}
