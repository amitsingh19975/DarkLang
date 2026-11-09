//! Floats LLVM cannot compute with on the target, done by helpers the JIT defines: `f80` where there is no x87 unit, `ppcf128` (MLIR has no such type
//! at all), and the library functions of `f128` (`sin`, `exp`, `fmod`, ... have no `fp128` form on most targets, and `+ - * /` and the comparisons
//! are the compiler runtime's, which the JIT supplies).
//!
//! An emulated float is carried as an `i128` of its bits (x87 layout for `f80`; the high double in the low 64 bits and the low double above for
//! `ppcf128`, as in the boxed slot), and `f128` is bitcast to one around each call. The helper `__dark_<kind>_<op>` computes the operation exactly
//! (MPFR at 64, 106 or 113 bits) on those bits. This module is the shared description: which helpers exist and their signatures; `convert` turns an
//! `arith` or `math` op into the calls; `dark-lang-mlir` declares what a module uses and defines every helper.

use super::ffi::Kind;
use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    ids::{OpId, TypeId},
    mlir::{MlirAttr, MlirEmit, MlirValue, ir_attr, operands_of, result_type},
    module::Module,
    types::{FloatKind, Type, VecDim},
};

/// A type in a helper's signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelperType {
    I128,
    I64,
    I32,
    F64,
    Ptr,
    /// No result.
    Void,
}

/// The unary functions: the `math` ops of one float operand, by name.
pub const UNARY: &[&str] = &[
    "absf",
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "cbrt",
    "ceil",
    "cos",
    "cosh",
    "erf",
    "erfc",
    "exp",
    "exp2",
    "expm1",
    "floor",
    "log",
    "log10",
    "log1p",
    "log2",
    "round",
    "roundeven",
    "rsqrt",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
    "trunc",
    "neg",
];
/// The binary functions (`math` and `arith`).
pub const BINARY: &[&str] = &[
    "atan2", "copysign", "powf", "add", "sub", "mul", "div", "rem", "maximumf", "minimumf",
    "maxnumf", "minnumf",
];
/// Tests that give a boolean.
pub const PREDICATES: &[&str] = &["isnan", "isinf", "isfinite", "isnormal"];
/// The kinds that are emulated, by the tag in a helper's name.
pub const TAGS: &[&str] = &["f80", "ppc", "f128"];
/// `arith.cmpf` predicates, by their index in MLIR's enum.
pub const CMPF: [&str; 16] = [
    "false", "oeq", "ogt", "oge", "olt", "ole", "one", "ord", "ueq", "ugt", "uge", "ult", "ule",
    "une", "uno", "true",
];

/// The kind of float a helper family is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Emu {
    F80,
    Ppc,
    F128,
}

impl Emu {
    pub fn tag(self) -> &'static str {
        match self {
            Emu::F80 => "f80",
            Emu::Ppc => "ppc",
            Emu::F128 => "f128",
        }
    }

    pub fn float(self) -> FloatKind {
        match self {
            Emu::F80 => FloatKind::F80,
            Emu::Ppc => FloatKind::PpcF128,
            Emu::F128 => FloatKind::F128,
        }
    }

    fn of(kind: FloatKind) -> Option<Emu> {
        match kind {
            FloatKind::F80 => Some(Emu::F80),
            FloatKind::PpcF128 => Some(Emu::Ppc),
            FloatKind::F128 => Some(Emu::F128),
            _ => None,
        }
    }
}

/// Whether the target has no x87 unit (`f80` is emulated there).
pub fn no_x87(module: &Module) -> bool {
    let triple = module.target.triple.llvm_string();
    !(triple.starts_with("x86_64")
        || triple.starts_with("i386")
        || triple.starts_with("i486")
        || triple.starts_with("i586")
        || triple.starts_with("i686"))
}

/// Whether values of this float kind are carried as an `i128` (no MLIR/LLVM type for them here).
pub fn carried_as_integer(module: &Module, kind: FloatKind) -> bool {
    match kind {
        FloatKind::PpcF128 => true,
        FloatKind::F80 => no_x87(module),
        _ => false,
    }
}

/// Whether `f80` is emulated on this target.
pub fn emulated(module: &Module) -> bool {
    no_x87(module)
}

/// The signature of a helper by name.
pub fn signature(name: &str) -> Option<(Vec<HelperType>, HelperType)> {
    use HelperType::*;
    match name {
        "printOpen" | "printClose" | "printComma" | "printNewline" => return Some((vec![], Void)),
        "printI128" => return Some((vec![I128], Void)),
        // (address of the words, width in bits): a signed integer of any width
        "printWide" => return Some((vec![Ptr, I64], Void)),
        // what the memory checks of the code the JIT builds call (the VM defines them, as it does the heap; see `passes::check_access`)
        "__internal_dark_check" => return Some((vec![Ptr, I64, I64, I64], Void)),
        "__internal_dark_index" => return Some((vec![I64, I64, I64, I64], Void)),
        "__internal_dark_escape" => return Some((vec![Ptr], Void)),
        "__internal_dark_panic" => return Some((vec![I64, Ptr, I64], Void)),
        "__internal_dark_bounds" => return Some((vec![Ptr, Ptr, I64, I64, I64], Void)),
        _ => {}
    }
    let rest = name.strip_prefix("__dark_")?;
    let (tag, op) = rest.split_once('_')?;
    if !TAGS.contains(&tag) {
        return None;
    }
    Some(if UNARY.contains(&op) {
        (vec![I128], I128)
    } else if BINARY.contains(&op) {
        (vec![I128, I128], I128)
    } else if PREDICATES.contains(&op) {
        (vec![I128], I32)
    } else {
        match op {
            "print" => (vec![I128], Void),
            "fma" => (vec![I128, I128, I128], I128),
            "fpowi" => (vec![I128, I64], I128),
            "cmp" => (vec![I128, I128, I64], I32),
            "from_f64" => (vec![F64], I128),
            "to_f64" => (vec![I128], F64),
            "from_i64" | "from_u64" => (vec![I64], I128),
            "to_i64" | "to_u64" => (vec![I128], I64),
            // (address of the words, width in bits, 1 if signed)
            "from_wide" => (vec![Ptr, I64, I64], I128),
            // (value, address to write the words at, width in bits, 1 if signed) -> 0
            "to_wide" => (vec![I128, Ptr, I64, I64], I32),
            other => {
                let source = other.strip_prefix("from_")?;
                if TAGS.contains(&source) && source != tag {
                    (vec![I128], I128)
                } else {
                    return None;
                }
            }
        }
    })
}

/// Every helper there is.
pub fn all_helpers() -> Vec<String> {
    let mut out = Vec::new();
    for tag in TAGS {
        for op in UNARY.iter().chain(BINARY).chain(PREDICATES) {
            out.push(format!("__dark_{tag}_{op}"));
        }
        for op in [
            "print",
            "fma",
            "fpowi",
            "cmp",
            "from_f64",
            "to_f64",
            "from_i64",
            "from_u64",
            "to_i64",
            "to_u64",
            "from_wide",
            "to_wide",
        ] {
            out.push(format!("__dark_{tag}_{op}"));
        }
        for source in TAGS.iter().filter(|s| *s != tag) {
            out.push(format!("__dark_{tag}_from_{source}"));
        }
    }
    out.extend(
        [
            "printOpen",
            "printClose",
            "printComma",
            "printNewline",
            "printI128",
            "printWide",
        ]
        .map(str::to_owned),
    );
    out
}

/// The element type of a vector type, or the type itself.
fn scalar_of(ctx: &Context, ty: TypeId) -> TypeId {
    match ctx.get_type(ty.base()) {
        Some(Type::Vector { elem, .. }) => *elem,
        _ => ty,
    }
}

fn float_of(ctx: &Context, ty: TypeId) -> Option<FloatKind> {
    match ctx.get_type(scalar_of(ctx, ty).base()) {
        Some(Type::Float(k)) => Some(*k),
        _ => None,
    }
}

/// The lanes of a fixed vector type (one-dimensional or not): `(count, element)`.
fn lanes_of(ctx: &Context, ty: TypeId) -> Option<(usize, TypeId)> {
    match ctx.get_type(ty.base()) {
        Some(Type::Vector { elem, dims }) => {
            let mut n = 1usize;
            for d in dims {
                match d {
                    VecDim::Fixed(k) => n = n.checked_mul(*k as usize)?,
                    _ => return None,
                }
            }
            Some((n, *elem))
        }
        _ => None,
    }
}

struct Cx<'a> {
    ctx: &'a Context,
    module: &'a Module,
}

impl Cx<'_> {
    fn int(&self, bits: u32) -> TypeId {
        self.ctx.intern_type(Type::Integer(bits))
    }

    fn float(&self, kind: FloatKind) -> TypeId {
        self.ctx.intern_type(Type::Float(kind))
    }

    fn constant(&self, emit: &mut MlirEmit, n: i64, ty: TypeId) -> MlirValue {
        emit.op(
            "arith.constant",
            &[],
            &[ty],
            vec![("value", MlirAttr::Int(n, Some(ty)))],
        )[0]
    }

    fn call(
        &self,
        emit: &mut MlirEmit,
        emu: Emu,
        op: &str,
        args: &[MlirValue],
        result: TypeId,
    ) -> MlirValue {
        let name = format!("__dark_{}_{op}", emu.tag());
        emit.helpers.push(name.clone());
        emit.op(
            "func.call",
            args,
            &[result],
            vec![("callee", MlirAttr::Symbol(name))],
        )[0]
    }

    fn call_from(&self, emit: &mut MlirEmit, emu: Emu, source: Emu, arg: MlirValue) -> MlirValue {
        let name = format!("__dark_{}_from_{}", emu.tag(), source.tag());
        emit.helpers.push(name.clone());
        emit.op(
            "func.call",
            &[arg],
            &[self.int(128)],
            vec![("callee", MlirAttr::Symbol(name))],
        )[0]
    }

    /// The `i128` of the bits of a value of an emulated kind (an `f128` is bitcast).
    fn bits(&self, emit: &mut MlirEmit, emu: Emu, value: MlirValue) -> MlirValue {
        if emu == Emu::F128 {
            emit.op("arith.bitcast", &[value], &[self.int(128)], vec![])[0]
        } else {
            value
        }
    }

    /// The value of the emulated kind that an `i128` of bits is.
    fn value(&self, emit: &mut MlirEmit, emu: Emu, bits: MlirValue) -> MlirValue {
        if emu == Emu::F128 {
            emit.op(
                "arith.bitcast",
                &[bits],
                &[self.float(FloatKind::F128)],
                vec![],
            )[0]
        } else {
            bits
        }
    }

    /// An `i128` constant from its two halves (the significand of an `f80` is more than 63 bits).
    fn wide_constant(&self, emit: &mut MlirEmit, lo: u64, hi: u64) -> MlirValue {
        let (i64t, i128t) = (self.int(64), self.int(128));
        let low = self.constant(emit, lo as i64, i64t);
        let low = emit.op("arith.extui", &[low], &[i128t], vec![])[0];
        let high = self.constant(emit, hi as i64, i64t);
        let high = emit.op("arith.extui", &[high], &[i128t], vec![])[0];
        let shift = self.constant(emit, 64, i128t);
        let high = emit.op("arith.shli", &[high, shift], &[i128t], vec![])[0];
        emit.op("arith.ori", &[low, high], &[i128t], vec![])[0]
    }
}

/// Converts an `arith` or `math` op that computes with an emulated float into calls of helpers; `Ok(false)` for an op that needs none (the hardware
/// or the compiler runtime does it).
pub fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut MlirEmit,
) -> Result<bool, String> {
    let name = module.get_string(module.op(op).name);
    let operand_types: Vec<TypeId> = module
        .op(op)
        .operands
        .iter()
        .map(|u| module.value(u.value).ty)
        .collect();
    let result = result_type(module, op, 0);
    // the first operand or result that is an emulated float
    let touched = operand_types
        .iter()
        .copied()
        .chain(result)
        .find_map(|t| float_of(ctx, t).and_then(Emu::of));
    let Some(emu_here) = touched else {
        return Ok(false);
    };
    let cx = Cx { ctx, module };
    // which kinds of float are involved, and whether the hardware (or the runtime) does the op by itself
    let kinds: Vec<FloatKind> = operand_types
        .iter()
        .copied()
        .chain(result)
        .filter_map(|t| float_of(ctx, t))
        .collect();
    let any_carried = kinds.iter().any(|k| carried_as_integer(module, *k));
    let is_math = name.starts_with("math.");
    let f128_native = emu_here == Emu::F128
        && !any_carried
        && !is_math
        && !matches!(
            name,
            "arith.remf"
                | "arith.constant"
                | "arith.maximumf"
                | "arith.minimumf"
                | "arith.maxnumf"
                | "arith.minnumf"
        )
        && !wide_int_conversion(ctx, name, &operand_types, result);
    if f128_native || name == "arith.select" {
        return Ok(false);
    }
    // a vector: the op on every lane
    let shape = operand_types
        .iter()
        .copied()
        .chain(result)
        .find_map(|t| lanes_of(ctx, t));
    let operands = operands_of(module, op);
    let value = match shape {
        None => {
            let types: Vec<TypeId> = operand_types.clone();
            scalar(&cx, emit, op, name, &operands, &types, result)?
        }
        Some((n, _)) => {
            let element_result = result.map(|t| scalar_of(ctx, t));
            let result_carrier = element_result.map(|t| carrier(&cx, t));
            let element_types: Vec<TypeId> =
                operand_types.iter().map(|t| scalar_of(ctx, *t)).collect();
            // the result vector starts as a splat of zero and gets each lane inserted
            let result_vector =
                result.ok_or("an op without a result on a vector of emulated floats")?;
            let converted_vector = converted_vector_type(&cx, result_vector);
            let lane_type = result_carrier.ok_or("no result")?;
            let zero = zero_of(&cx, emit, lane_type);
            let mut built = emit.op("vector.broadcast", &[zero], &[converted_vector], vec![])[0];
            let (dims, flat) = (vector_dims(ctx, result_vector), n);
            for k in 0..flat {
                let mut lane_args = Vec::new();
                for (i, v) in operands.iter().enumerate() {
                    if lanes_of(ctx, operand_types[i]).is_some() {
                        let ty = carrier(&cx, element_types[i]);
                        lane_args.push(
                            emit.op(
                                "vector.extract",
                                &[*v],
                                &[ty],
                                vec![(
                                    "static_position",
                                    position(&dims_of(ctx, operand_types[i]), k),
                                )],
                            )[0],
                        );
                    } else {
                        lane_args.push(*v);
                    }
                }
                let lane = scalar(
                    &cx,
                    emit,
                    op,
                    name,
                    &lane_args,
                    &element_types,
                    element_result,
                )?;
                built = emit.op(
                    "vector.insert",
                    &[lane, built],
                    &[converted_vector],
                    vec![("static_position", position(&dims, k))],
                )[0];
            }
            built
        }
    };
    emit.replace_with(&[value]);
    Ok(true)
}

fn vector_dims(ctx: &Context, ty: TypeId) -> Vec<usize> {
    dims_of(ctx, ty)
}

fn dims_of(ctx: &Context, ty: TypeId) -> Vec<usize> {
    match ctx.get_type(ty.base()) {
        Some(Type::Vector { dims, .. }) => dims
            .iter()
            .map(|d| {
                if let VecDim::Fixed(n) = d {
                    *n as usize
                } else {
                    1
                }
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// The multi-index of lane `flat` as the `position` attribute of `vector.extract`/`insert`.
fn position(dims: &[usize], flat: usize) -> MlirAttr {
    let mut rest = flat;
    let mut out = vec![0i64; dims.len()];
    for (k, d) in dims.iter().enumerate().rev() {
        out[k] = (rest % d) as i64;
        rest /= d;
    }
    MlirAttr::DenseI64(out)
}

/// The type a value of the (scalar) type has in MLIR: an emulated kind is an `i128`, anything else itself.
fn carrier(cx: &Cx<'_>, ty: TypeId) -> TypeId {
    match cx.ctx.get_type(ty.base()) {
        Some(Type::Float(k)) if carried_as_integer(cx.module, *k) => cx.int(128),
        _ => ty,
    }
}

fn converted_vector_type(cx: &Cx<'_>, ty: TypeId) -> TypeId {
    match cx.ctx.get_type(ty.base()).cloned() {
        Some(Type::Vector { elem, dims }) => cx.ctx.intern_type(Type::Vector {
            elem: carrier(cx, elem),
            dims,
        }),
        _ => carrier(cx, ty),
    }
}

fn zero_of(cx: &Cx<'_>, emit: &mut MlirEmit, ty: TypeId) -> MlirValue {
    match cx.ctx.get_type(ty.base()) {
        // a float lane of zero bits: an integer constant, bitcast
        Some(Type::Float(_)) => {
            let zero = cx.constant(emit, 0, cx.int(128));
            emit.op("arith.bitcast", &[zero], &[ty], vec![])[0]
        }
        _ => cx.constant(emit, 0, ty),
    }
}

fn wide_int_conversion(
    ctx: &Context,
    name: &str,
    operands: &[TypeId],
    result: Option<TypeId>,
) -> bool {
    let bits = |t: TypeId| match ctx.get_type(scalar_of(ctx, t).base()) {
        Some(Type::Integer(b) | Type::Signed(b) | Type::Unsigned(b)) => Some(*b),
        _ => None,
    };
    match name {
        "arith.sitofp" | "arith.uitofp" => operands
            .first()
            .and_then(|t| bits(*t))
            .is_some_and(|b| b > 128),
        "arith.fptosi" | "arith.fptoui" => result.and_then(bits).is_some_and(|b| b > 128),
        _ => false,
    }
}

/// One scalar op: the helper calls (and the conversions around them) it is.
fn scalar(
    cx: &Cx<'_>,
    emit: &mut MlirEmit,
    op: OpId,
    name: &str,
    args: &[MlirValue],
    types: &[TypeId],
    result: Option<TypeId>,
) -> Result<MlirValue, String> {
    let ctx = cx.ctx;
    let (i32t, i64t, i128t, f64t, i1) = (
        cx.int(32),
        cx.int(64),
        cx.int(128),
        cx.float(FloatKind::F64),
        cx.int(1),
    );
    let float = |t: TypeId| float_of(ctx, t);
    let emu_of = |t: TypeId| float(t).and_then(Emu::of);
    let first_emu = types.iter().copied().chain(result).find_map(emu_of);
    let emu = first_emu.ok_or("no emulated float")?;
    let ints = |t: TypeId| match ctx.get_type(t.base()) {
        Some(Type::Integer(b) | Type::Signed(b) | Type::Unsigned(b)) => Some(*b),
        _ => None,
    };
    let as_bits = |emit: &mut MlirEmit, v: MlirValue, t: TypeId| match emu_of(t) {
        Some(e) => cx.bits(emit, e, v),
        None => v,
    };
    // the generic shape of a function of floats of the emulated kind: bits in, bits out
    let compute = |emit: &mut MlirEmit, helper: &str, with: &[MlirValue]| -> MlirValue {
        let bits: Vec<MlirValue> = with
            .iter()
            .zip(types)
            .map(|(v, t)| as_bits(emit, *v, *t))
            .collect();
        let out = cx.call(emit, emu, helper, &bits, i128t);
        cx.value(emit, emu, out)
    };
    let math_name = name.strip_prefix("math.");
    Ok(match name {
        "arith.addf" => compute(emit, "add", args),
        "arith.subf" => compute(emit, "sub", args),
        "arith.mulf" => compute(emit, "mul", args),
        "arith.divf" => compute(emit, "div", args),
        "arith.remf" => compute(emit, "rem", args),
        "arith.negf" => compute(emit, "neg", args),
        "arith.maximumf" => compute(emit, "maximumf", args),
        "arith.minimumf" => compute(emit, "minimumf", args),
        "arith.maxnumf" => compute(emit, "maxnumf", args),
        "arith.minnumf" => compute(emit, "minnumf", args),
        "math.fma" => compute(emit, "fma", args),
        "math.fpowi" => {
            let bits = ints(types[1]).ok_or("the exponent of fpowi is an integer")?;
            let exponent = match bits.cmp(&64) {
                std::cmp::Ordering::Less => emit.op("arith.extsi", &[args[1]], &[i64t], vec![])[0],
                std::cmp::Ordering::Equal => args[1],
                std::cmp::Ordering::Greater => {
                    emit.op("arith.trunci", &[args[1]], &[i64t], vec![])[0]
                }
            };
            let base = as_bits(emit, args[0], types[0]);
            let out = cx.call(emit, emu, "fpowi", &[base, exponent], i128t);
            cx.value(emit, emu, out)
        }
        n if math_name.is_some_and(|m| PREDICATES.contains(&m)) => {
            let bits = as_bits(emit, args[0], types[0]);
            let answer = cx.call(emit, emu, &n["math.".len()..], &[bits], i32t);
            emit.op("arith.trunci", &[answer], &[i1], vec![])[0]
        }
        n if math_name.is_some_and(|m| UNARY.contains(&m) || BINARY.contains(&m)) => {
            compute(emit, &n["math.".len()..], args)
        }
        "arith.cmpf" => {
            let word = ir_attr(ctx, cx.module, op, "predicate")
                .and_then(|p| p.as_str(cx.module))
                .ok_or("the predicate is not a name")?;
            let n = CMPF
                .iter()
                .position(|p| *p == word)
                .ok_or_else(|| format!("`{word}` is not a predicate"))?;
            let predicate = cx.constant(emit, n as i64, i64t);
            let (a, b) = (
                as_bits(emit, args[0], types[0]),
                as_bits(emit, args[1], types[1]),
            );
            let answer = cx.call(emit, emu, "cmp", &[a, b, predicate], i32t);
            emit.op("arith.trunci", &[answer], &[i1], vec![])[0]
        }
        "arith.constant" => {
            let target = result.ok_or("no result")?;
            let kind = float(target).ok_or("a constant that is not a float")?;
            let literal = match ir_attr(ctx, cx.module, op, "value") {
                Some(MlirAttr::Ir(AttrValue::Typed { value, .. })) => {
                    ctx.get_attr(value).cloned().map(MlirAttr::Ir)
                }
                other => other,
            };
            let (mantissa, exponent, decimal) = match literal {
                Some(MlirAttr::Ir(AttrValue::Real(id, _))) => {
                    let r = cx.module.real(id).ok_or("a number that is not there")?;
                    (r.mantissa.clone(), r.exponent.clone(), r.is_decimal)
                }
                Some(MlirAttr::Ir(AttrValue::Int(id, _))) => (
                    cx.module
                        .integer(id)
                        .ok_or("a number that is not there")?
                        .clone(),
                    rug::Integer::new(),
                    true,
                ),
                _ => return Err("a float constant that is not a number".into()),
            };
            let value = super::num::literal(kind, &mantissa, &exponent, decimal)?;
            let raw = super::boxed::to_raw(Kind::of(ctx, target)?, &value, &mut Vec::new())?;
            let bits = cx.wide_constant(emit, raw.lo, raw.hi);
            cx.value(emit, emu, bits)
        }
        "arith.extf" | "arith.truncf" => {
            let (source, target) = (types[0], result.ok_or("no result")?);
            let (from, to) = (
                float(source).ok_or("not a float")?,
                float(target).ok_or("not a float")?,
            );
            match (Emu::of(from), Emu::of(to)) {
                // between two emulated kinds (or an `f128`)
                (Some(s), Some(d)) if s != d => {
                    let bits = cx.bits(emit, s, args[0]);
                    let out = cx.call_from(emit, d, s, bits);
                    cx.value(emit, d, out)
                }
                (Some(_), Some(_)) => args[0],
                // a smaller float into an emulated one: through `f64` (exact)
                (None, Some(d)) => {
                    let wide = if from == FloatKind::F64 {
                        args[0]
                    } else {
                        emit.op("arith.extf", &[args[0]], &[f64t], vec![])[0]
                    };
                    let out = cx.call(emit, d, "from_f64", &[wide], i128t);
                    cx.value(emit, d, out)
                }
                // an emulated one into a smaller float: through `f64` (rounding twice is exact: 53 bits are more than twice the target's)
                (Some(s), None) => {
                    let bits = cx.bits(emit, s, args[0]);
                    let as_f64 = cx.call(emit, s, "to_f64", &[bits], f64t);
                    if to == FloatKind::F64 {
                        as_f64
                    } else {
                        emit.op("arith.truncf", &[as_f64], &[target], vec![])[0]
                    }
                }
                (None, None) => return Err("an extension between plain floats".into()),
            }
        }
        "arith.sitofp" | "arith.uitofp" => {
            let target = result.ok_or("no result")?;
            let d = float(target)
                .and_then(Emu::of)
                .ok_or("not an emulated float")?;
            let bits = ints(types[0]).ok_or("not an integer")?;
            let signed = name == "arith.sitofp";
            let out = if bits <= 64 {
                let wide = if bits == 64 {
                    args[0]
                } else {
                    emit.op(
                        if signed { "arith.extsi" } else { "arith.extui" },
                        &[args[0]],
                        &[i64t],
                        vec![],
                    )[0]
                };
                cx.call(
                    emit,
                    d,
                    if signed { "from_i64" } else { "from_u64" },
                    &[wide],
                    i128t,
                )
            } else {
                // the integer is written to memory and read as words
                let words = cx.constant(emit, i64::from(bits.div_ceil(64)), i64t);
                let ptr = ctx.intern_type(Type::Ptr);
                let buffer = emit.op(
                    "llvm.alloca",
                    &[words],
                    &[ptr],
                    vec![
                        ("elem_type", MlirAttr::Type(i64t)),
                        ("alignment", MlirAttr::Int(16, Some(i64t))),
                    ],
                )[0];
                emit.op(
                    "llvm.store",
                    &[args[0], buffer],
                    &[],
                    vec![("alignment", MlirAttr::Int(8, Some(i64t)))],
                );
                let (width, flag) = (
                    cx.constant(emit, i64::from(bits), i64t),
                    cx.constant(emit, signed as i64, i64t),
                );
                cx.call(emit, d, "from_wide", &[buffer, width, flag], i128t)
            };
            cx.value(emit, d, out)
        }
        "arith.fptosi" | "arith.fptoui" => {
            let target = result.ok_or("no result")?;
            let bits = ints(target).ok_or("not an integer")?;
            let signed = name == "arith.fptosi";
            let source = as_bits(emit, args[0], types[0]);
            if bits <= 64 {
                let wide = cx.call(
                    emit,
                    emu,
                    if signed { "to_i64" } else { "to_u64" },
                    &[source],
                    i64t,
                );
                if bits == 64 {
                    wide
                } else {
                    emit.op("arith.trunci", &[wide], &[target], vec![])[0]
                }
            } else {
                let words = cx.constant(emit, i64::from(bits.div_ceil(64)), i64t);
                let ptr = ctx.intern_type(Type::Ptr);
                let buffer = emit.op(
                    "llvm.alloca",
                    &[words],
                    &[ptr],
                    vec![
                        ("elem_type", MlirAttr::Type(i64t)),
                        ("alignment", MlirAttr::Int(16, Some(i64t))),
                    ],
                )[0];
                let (width, flag) = (
                    cx.constant(emit, i64::from(bits), i64t),
                    cx.constant(emit, signed as i64, i64t),
                );
                cx.call(emit, emu, "to_wide", &[source, buffer, width, flag], i32t);
                emit.op(
                    "llvm.load",
                    &[buffer],
                    &[target],
                    vec![("alignment", MlirAttr::Int(8, Some(i64t)))],
                )[0]
            }
        }
        "arith.bitcast" => {
            let target = result.ok_or("no result")?;
            match (float(types[0]), float(target)) {
                // f80 -> iN: the 80 bits of the i128
                (Some(FloatKind::F80), None) => {
                    let n = ints(target).ok_or("not an integer")?;
                    if n == 128 {
                        args[0]
                    } else {
                        emit.op("arith.trunci", &[args[0]], &[target], vec![])[0]
                    }
                }
                (None, Some(FloatKind::F80)) => {
                    let n = ints(types[0]).ok_or("not an integer")?;
                    if n == 128 {
                        args[0]
                    } else {
                        emit.op("arith.extui", &[args[0]], &[i128t], vec![])[0]
                    }
                }
                // ppcf128 <-> i128: the same bits
                (Some(FloatKind::PpcF128), None) | (None, Some(FloatKind::PpcF128)) => args[0],
                _ => return Err("this bitcast of an emulated float is not supported".into()),
            }
        }
        other => return Err(format!("`{other}` on an emulated float is not supported")),
    })
}

/// Whether a `vector` op computes with floats that need helpers (see [`convert_vector`]).
pub fn involves_emulated(ctx: &Context, module: &Module, op: OpId) -> bool {
    if !matches!(
        module.get_string(module.op(op).name),
        "vector.reduction" | "vector.fma" | "vector.outerproduct" | "vector.contract"
    ) {
        return false;
    }
    let types = module
        .op(op)
        .operands
        .iter()
        .map(|u| module.value(u.value).ty)
        .chain(result_type(module, op, 0));
    types
        .filter_map(|t| float_of(ctx, t))
        .any(|k| Emu::of(k).is_some() && (carried_as_integer(module, k) || k == FloatKind::F128))
}

/// A vector built lane by lane: a splat of zero, then each lane inserted.
fn build_vector(
    cx: &Cx<'_>,
    emit: &mut MlirEmit,
    vector_type: TypeId,
    lane: &mut dyn FnMut(&mut MlirEmit, usize) -> Result<MlirValue, String>,
) -> Result<MlirValue, String> {
    let converted = converted_vector_type(cx, vector_type);
    let (n, element) = lanes_of(cx.ctx, vector_type).ok_or("a vector of a size that is known")?;
    let zero = zero_of(cx, emit, carrier(cx, element));
    let mut built = emit.op("vector.broadcast", &[zero], &[converted], vec![])[0];
    let dims = dims_of(cx.ctx, vector_type);
    for k in 0..n {
        let value = lane(emit, k)?;
        built = emit.op(
            "vector.insert",
            &[value, built],
            &[converted],
            vec![("static_position", position(&dims, k))],
        )[0];
    }
    Ok(built)
}

fn extract_lane(
    cx: &Cx<'_>,
    emit: &mut MlirEmit,
    vector: MlirValue,
    vector_type: TypeId,
    flat: usize,
) -> MlirValue {
    let element = lanes_of(cx.ctx, vector_type)
        .map(|(_, e)| e)
        .unwrap_or(vector_type);
    emit.op(
        "vector.extract",
        &[vector],
        &[carrier(cx, element)],
        vec![(
            "static_position",
            position(&dims_of(cx.ctx, vector_type), flat),
        )],
    )[0]
}

/// The helper a vector combining kind is.
fn kind_helper(kind: &str) -> Result<&'static str, String> {
    Ok(match kind {
        "add" => "add",
        "mul" => "mul",
        "minnumf" => "minnumf",
        "maxnumf" => "maxnumf",
        "minimumf" => "minimumf",
        "maximumf" => "maximumf",
        other => return Err(format!("the kind `{other}` on emulated floats")),
    })
}

/// `reduction`, `fma`, `outerproduct` and `contract` on vectors of an emulated float: unrolled over the lanes (the shapes are static), each lane
/// operation a helper call.
pub fn convert_vector(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut MlirEmit,
) -> Result<bool, String> {
    let cx = Cx { ctx, module };
    let name = module.get_string(module.op(op).name);
    let operands = operands_of(module, op);
    let types: Vec<TypeId> = module
        .op(op)
        .operands
        .iter()
        .map(|u| module.value(u.value).ty)
        .collect();
    let result = result_type(module, op, 0).ok_or("no result")?;
    let element_of = |t: TypeId| lanes_of(ctx, t).map(|(_, e)| e).unwrap_or(t);
    let kind = float_of(ctx, types[0])
        .or_else(|| float_of(ctx, result))
        .ok_or("not a float vector")?;
    let emu = Emu::of(kind).ok_or("not an emulated float")?;
    let i128t = cx.int(128);
    let bits = |emit: &mut MlirEmit, v: MlirValue| cx.bits(emit, emu, v);
    let value = match name {
        "vector.fma" => {
            let (a, b, c) = (operands[0], operands[1], operands[2]);
            build_vector(&cx, emit, result, &mut |emit, k| {
                let (x, y, z) = (
                    extract_lane(&cx, emit, a, types[0], k),
                    extract_lane(&cx, emit, b, types[1], k),
                    extract_lane(&cx, emit, c, types[2], k),
                );
                let args = [bits(emit, x), bits(emit, y), bits(emit, z)];
                let out = cx.call(emit, emu, "fma", &args, i128t);
                Ok(cx.value(emit, emu, out))
            })?
        }
        "vector.reduction" => {
            let word = ir_attr(ctx, module, op, "kind")
                .and_then(|k| k.as_str(module))
                .ok_or("a reduction names its kind")?;
            let helper = kind_helper(word)?;
            let (n, _) = lanes_of(ctx, types[0]).ok_or("a vector of a size that is known")?;
            let mut acc = if operands.len() > 1 {
                operands[1]
            } else {
                extract_lane(&cx, emit, operands[0], types[0], 0)
            };
            for k in usize::from(operands.len() == 1)..n {
                let lane = extract_lane(&cx, emit, operands[0], types[0], k);
                let args = [bits(emit, acc), bits(emit, lane)];
                let out = cx.call(emit, emu, helper, &args, i128t);
                acc = cx.value(emit, emu, out);
            }
            acc
        }
        "vector.outerproduct" => {
            let (m, _) = lanes_of(ctx, types[0]).ok_or("a vector of a size that is known")?;
            let (n, _) = lanes_of(ctx, types[1]).ok_or("a vector of a size that is known")?;
            let _ = m;
            build_vector(&cx, emit, result, &mut |emit, k| {
                let (i, j) = (k / n, k % n);
                let (x, y) = (
                    extract_lane(&cx, emit, operands[0], types[0], i),
                    extract_lane(&cx, emit, operands[1], types[1], j),
                );
                let args = [bits(emit, x), bits(emit, y)];
                let product = cx.call(emit, emu, "mul", &args, i128t);
                let product = cx.value(emit, emu, product);
                if operands.len() > 2 {
                    let acc = extract_lane(&cx, emit, operands[2], types[2], k);
                    let args = [bits(emit, acc), bits(emit, product)];
                    let sum = cx.call(emit, emu, "add", &args, i128t);
                    Ok(cx.value(emit, emu, sum))
                } else {
                    Ok(product)
                }
            })?
        }
        "vector.contract" => {
            let plan = crate::parser::dialects::vector::contract_plan(
                ctx,
                module,
                op,
                [types[0], types[1], types[2]],
            )?;
            let helper = kind_helper(&plan.kind)?;
            let _ = element_of;
            let converted = converted_vector_type(&cx, result);
            let mut acc = operands[2];
            for [ia, ib, ic] in plan.points {
                let (x, y) = (
                    extract_lane(&cx, emit, operands[0], types[0], ia),
                    extract_lane(&cx, emit, operands[1], types[1], ib),
                );
                let args = [bits(emit, x), bits(emit, y)];
                let product = cx.call(emit, emu, "mul", &args, i128t);
                let product = cx.value(emit, emu, product);
                let current = extract_lane(&cx, emit, acc, types[2], ic);
                let args = [bits(emit, current), bits(emit, product)];
                let next = cx.call(emit, emu, helper, &args, i128t);
                let next = cx.value(emit, emu, next);
                acc = emit.op(
                    "vector.insert",
                    &[next, acc],
                    &[converted],
                    vec![("static_position", position(&dims_of(ctx, types[2]), ic))],
                )[0];
            }
            acc
        }
        _ => return Ok(false),
    };
    emit.replace_with(&[value]);
    Ok(true)
}

/// `vector.print` of lanes the runtime cannot print: integers wider than 64 bits and the emulated floats. Unrolled as the runtime prints it:
/// `( a, b )`, one nesting level for each dimension. `Ok(false)` for a type MLIR prints itself.
pub fn convert_print(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut MlirEmit,
) -> Result<bool, String> {
    let cx = Cx { ctx, module };
    let ty = module.value(module.op(op).operands[0].value).ty;
    let value = operands_of(module, op)[0];
    let element = scalar_of(ctx, ty);
    let kind = float_of(ctx, ty);
    let (i128t, void) = (cx.int(128), &[][..]);
    // how one lane is printed
    let wide_int = match ctx.get_type(element.base()) {
        Some(Type::Integer(b) | Type::Signed(b) | Type::Unsigned(b)) if *b > 64 => Some(*b),
        _ => None,
    };
    let emu = kind
        .and_then(Emu::of)
        .filter(|e| *e != Emu::F128 || true)
        .filter(|e| carried_as_integer(module, e.float()) || *e == Emu::F128);
    if wide_int.is_none() && emu.is_none() {
        // half floats print as `f32`
        if matches!(kind, Some(FloatKind::F16 | FloatKind::BF16)) {
            let f32t = cx.float(FloatKind::F32);
            let target = match ctx.get_type(ty.base()).cloned() {
                Some(Type::Vector { dims, .. }) => {
                    ctx.intern_type(Type::Vector { elem: f32t, dims })
                }
                _ => f32t,
            };
            let wide = emit.op("arith.extf", &[value], &[target], vec![])[0];
            emit.op("vector.print", &[wide], &[], vec![]);
            emit.replace_with(&[]);
            return Ok(true);
        }
        return Ok(false);
    }
    let print_lane = |emit: &mut MlirEmit, lane: MlirValue| {
        if let Some(e) = emu {
            let bits = cx.bits(emit, e, lane);
            let name = format!("__dark_{}_print", e.tag());
            emit.helpers.push(name.clone());
            emit.op(
                "func.call",
                &[bits],
                void,
                vec![("callee", MlirAttr::Symbol(name))],
            );
        } else {
            let bits = wide_int.unwrap_or(128);
            if bits > 128 {
                // too wide for a register pair: written to memory and printed from its words
                let (i64t, ptr) = (cx.int(64), ctx.intern_type(Type::Ptr));
                let words = cx.constant(emit, i64::from(bits.div_ceil(64)), i64t);
                let buffer = emit.op(
                    "llvm.alloca",
                    &[words],
                    &[ptr],
                    vec![
                        ("elem_type", MlirAttr::Type(i64t)),
                        ("alignment", MlirAttr::Int(16, Some(i64t))),
                    ],
                )[0];
                emit.op(
                    "llvm.store",
                    &[lane, buffer],
                    &[],
                    vec![("alignment", MlirAttr::Int(8, Some(i64t)))],
                );
                let width = cx.constant(emit, i64::from(bits), i64t);
                emit.helpers.push("printWide".to_owned());
                emit.op(
                    "func.call",
                    &[buffer, width],
                    void,
                    vec![("callee", MlirAttr::Symbol("printWide".to_owned()))],
                );
            } else {
                let wide = if bits == 128 {
                    lane
                } else {
                    emit.op("arith.extsi", &[lane], &[i128t], vec![])[0]
                };
                emit.helpers.push("printI128".to_owned());
                emit.op(
                    "func.call",
                    &[wide],
                    void,
                    vec![("callee", MlirAttr::Symbol("printI128".to_owned()))],
                );
            }
        }
    };
    let simple = |emit: &mut MlirEmit, name: &str| {
        emit.helpers.push(name.to_owned());
        emit.op(
            "func.call",
            &[],
            void,
            vec![("callee", MlirAttr::Symbol(name.to_owned()))],
        );
    };
    match lanes_of(ctx, ty) {
        None => print_lane(emit, value),
        Some((n, _)) => {
            let dims = dims_of(ctx, ty);
            // open and close one level per dimension around the lanes that fall in it
            fn walk(
                dims: &[usize],
                base: usize,
                stride: usize,
                emit: &mut MlirEmit,
                simple: &dyn Fn(&mut MlirEmit, &str),
                lane: &mut dyn FnMut(&mut MlirEmit, usize),
            ) {
                simple(emit, "printOpen");
                let inner = stride / dims[0].max(1);
                for i in 0..dims[0] {
                    if i > 0 {
                        simple(emit, "printComma");
                    }
                    if dims.len() == 1 {
                        lane(emit, base + i);
                    } else {
                        walk(&dims[1..], base + i * inner, inner, emit, simple, lane);
                    }
                }
                simple(emit, "printClose");
            }
            walk(&dims, 0, n, emit, &simple, &mut |emit, k| {
                let lane = extract_lane(&cx, emit, value, ty, k);
                print_lane(emit, lane);
            });
        }
    }
    simple(emit, "printNewline");
    emit.replace_with(&[]);
    Ok(true)
}

/// Whether the runtime function `name` never returns to the code that calls it (the checks that end the program: a refused access, a panic). The JIT tells LLVM
/// (`noreturn`, `cold`), which then treats the paths that lead to one as rare.
pub fn never_returns(name: &str) -> bool {
    matches!(name, "__internal_dark_panic" | "__internal_dark_index" | "__internal_dark_bounds")
}
