//! The expression ops of `wasmssa` as `arith` and `math`: WebAssembly's numeric instructions, on `i32`, `i64`, `f32` and `f64`. A comparison gives an `i32` (0 or 1), as it does in
//! WebAssembly. The ops are written in the generic form (`"wasmssa.add"(%a, %b) : (i32, i32) -> i32`), which MLIR takes as it is. Not here: the module structure (`func`, `global`, `memory`,
//! `table`, the imports), locals and globals, the structured control flow (`block`, `loop`, `if`, `branch_if`), calls, `clz`/`ctz`/`popcnt`/`rotl`/`rotr` and the saturating truncations.

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, ValueId},
        loc::TokenSpanIndex,
        types::Type,
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

use super::Hooks;

#[derive(Clone, Copy)]
enum How {
    /// A float op and an integer op (`""` for none).
    Pair(&'static str, &'static str),
    /// Compare: float predicate, signed integer predicate, unsigned integer predicate.
    Compare(&'static str, &'static str, &'static str),
    /// `x == 0`
    Eqz,
    Select,
    Constant,
    /// One op whatever the types.
    One(&'static str),
    /// Integer width change: `true` for sign extension.
    Extend(bool),
    Wrap,
    Neg,
    /// A shift: WebAssembly takes the amount modulo the width of the integer.
    Shift(&'static str),
    /// `rotl` (`true`) and `rotr`.
    Rotate(bool),
    /// `extend 16 low bits from %x`: the low bits, sign extended in place.
    ExtendBits,
    /// `trunc_sat_si` (`true`) and `trunc_sat_ui`: a float to an integer, clamped to the range of it, with NaN as 0.
    TruncSat(bool),
}

const OPS: &[(&str, How)] = &[
    ("wasmssa.add", How::Pair("arith.addf", "arith.addi")),
    ("wasmssa.sub", How::Pair("arith.subf", "arith.subi")),
    ("wasmssa.mul", How::Pair("arith.mulf", "arith.muli")),
    ("wasmssa.div", How::One("arith.divf")),
    ("wasmssa.div_si", How::One("arith.divsi")),
    ("wasmssa.div_ui", How::One("arith.divui")),
    ("wasmssa.rem_si", How::One("arith.remsi")),
    ("wasmssa.rem_ui", How::One("arith.remui")),
    ("wasmssa.and", How::One("arith.andi")),
    ("wasmssa.or", How::One("arith.ori")),
    ("wasmssa.xor", How::One("arith.xori")),
    ("wasmssa.shl", How::Shift("arith.shli")),
    ("wasmssa.shr_s", How::Shift("arith.shrsi")),
    ("wasmssa.shr_u", How::Shift("arith.shrui")),
    ("wasmssa.neg", How::Neg),
    ("wasmssa.abs", How::One("math.absf")),
    ("wasmssa.sqrt", How::One("math.sqrt")),
    ("wasmssa.ceil", How::One("math.ceil")),
    ("wasmssa.floor", How::One("math.floor")),
    ("wasmssa.trunc", How::One("math.trunc")),
    ("wasmssa.nearest", How::One("math.roundeven")),
    ("wasmssa.copysign", How::One("math.copysign")),
    ("wasmssa.min", How::One("arith.minimumf")),
    ("wasmssa.max", How::One("arith.maximumf")),
    ("wasmssa.eqz", How::Eqz),
    ("wasmssa.eq", How::Compare("oeq", "eq", "eq")),
    ("wasmssa.ne", How::Compare("une", "ne", "ne")),
    ("wasmssa.lt", How::Compare("olt", "slt", "ult")),
    ("wasmssa.gt", How::Compare("ogt", "sgt", "ugt")),
    ("wasmssa.le", How::Compare("ole", "sle", "ule")),
    ("wasmssa.ge", How::Compare("oge", "sge", "uge")),
    ("wasmssa.lt_si", How::Compare("olt", "slt", "slt")),
    ("wasmssa.gt_si", How::Compare("ogt", "sgt", "sgt")),
    ("wasmssa.le_si", How::Compare("ole", "sle", "sle")),
    ("wasmssa.ge_si", How::Compare("oge", "sge", "sge")),
    ("wasmssa.lt_ui", How::Compare("olt", "ult", "ult")),
    ("wasmssa.gt_ui", How::Compare("ogt", "ugt", "ugt")),
    ("wasmssa.le_ui", How::Compare("ole", "ule", "ule")),
    ("wasmssa.ge_ui", How::Compare("oge", "uge", "uge")),
    ("wasmssa.select", How::Select),
    ("wasmssa.const", How::Constant),
    ("wasmssa.convert_s", How::One("arith.sitofp")),
    ("wasmssa.convert_u", How::One("arith.uitofp")),
    ("wasmssa.trunc_si", How::One("arith.fptosi")),
    ("wasmssa.trunc_ui", How::One("arith.fptoui")),
    ("wasmssa.demote", How::One("arith.truncf")),
    ("wasmssa.promote", How::One("arith.extf")),
    ("wasmssa.extend_i32_s", How::Extend(true)),
    ("wasmssa.extend_i32_u", How::Extend(false)),
    ("wasmssa.wrap", How::Wrap),
    ("wasmssa.reinterpret", How::One("arith.bitcast")),
    ("wasmssa.clz", How::One("math.ctlz")),
    ("wasmssa.ctz", How::One("math.cttz")),
    ("wasmssa.popcnt", How::One("math.ctpop")),
    ("wasmssa.rotl", How::Rotate(true)),
    ("wasmssa.rotr", How::Rotate(false)),
    ("wasmssa.extend", How::ExtendBits),
    ("wasmssa.trunc_sat_si", How::TruncSat(true)),
    ("wasmssa.trunc_sat_ui", How::TruncSat(false)),
];

pub(super) fn lowered() -> &'static [&'static str] {
    static L: std::sync::OnceLock<&'static [&'static str]> = std::sync::OnceLock::new();
    L.get_or_init(|| Box::leak(OPS.iter().map(|(n, _)| *n).chain(super::wasm_flow::NAMES.iter().copied()).collect::<Vec<_>>().into_boxed_slice()))
}

pub(super) fn hooks() -> Hooks {
    Hooks {
        parse: Some(super::wasm_syntax::parse),
        convert: Some(super::wasm_syntax::convert),
        lower: Some(("arith", all_patterns)),
        exec: None,
        lowered: lowered(),
        types: Some((&["wasmssa", "wasmssa.local", "wasmssa.funcref", "wasmssa.externref"], super::wasm_syntax::builtin)),
    }
}

fn all_patterns(set: &mut PatternSet) {
    patterns(set);
    super::wasm_flow::patterns(set);
}

type Rw<'a, 'b> = Rewriter<'a, 'b>;

fn patterns(set: &mut PatternSet) {
    for &(name, how) in OPS {
        set.on(name).named("wasm-to-arith").run(move |rw, op| lower(rw, op, how));
    }
}

fn width(rw: &Rw, ty: crate::parser::ir::ids::TypeId) -> Option<u32> {
    match rw.ctx().get_type(ty.base())? {
        Type::Integer(n) => Some(*n),
        Type::Float(k) => Some(k.width()),
        _ => None,
    }
}

fn made(rw: &mut Rw, op: OpId, spec: OpSpec) -> ValueId {
    let o = rw.create_before(op, spec);
    rw.results(o)[0]
}

fn lower(rw: &mut Rw, op: OpId, how: How) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let result = *rw.results(op).first()?;
    let ty = rw.module().value(result).ty;
    let first = operands.first().map(|&v| rw.module().value(v).ty);
    let float = |rw: &Rw, t| matches!(rw.ctx().get_type(t), Some(Type::Float(_)));
    let int = |rw: &mut Rw, n: i128, t| {
        let id = rw.module().intern_int(n);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: t, span: TokenSpanIndex::INVALID });
        rw.constant(op, typed, t)
    };
    // a comparison is an `i1` here and an `i32` in WebAssembly
    let widen_bool = |rw: &mut Rw, b: ValueId| rw.replace_with(op, OpSpec::new("arith.extui").operand(b).result(ty));
    match how {
        How::Pair(f, i) => {
            let name = if float(rw, ty) { f } else { i };
            rw.replace_with(op, OpSpec::new(name).operands(&operands).result(ty))
        }
        How::One(name) => rw.replace_with(op, OpSpec::new(name).operands(&operands).result(ty)),
        How::Neg => {
            let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
            rw.replace_with(op, OpSpec::new("arith.negf").operand(x).result(ty))
        }
        How::Compare(f, s, u) => {
            let t = first?;
            let i1 = rw.ctx().intern_type(Type::Integer(1));
            let _ = u;
            let (name, word) = if float(rw, t) { ("arith.cmpf", f) } else { ("arith.cmpi", s) };
            let text = rw.module().intern_string(word);
            let p = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
            let made = rw.create_before(op, OpSpec::new(name).operands(&operands).result(i1).attr("predicate", p));
            let b = rw.results(made)[0];
            widen_bool(rw, b)
        }
        How::Eqz => {
            let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
            let t = first?;
            let i1 = rw.ctx().intern_type(Type::Integer(1));
            let zero = int(rw, 0, t);
            let text = rw.module().intern_string("eq");
            let p = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
            let made = rw.create_before(op, OpSpec::new("arith.cmpi").operands(&[x, zero]).result(i1).attr("predicate", p));
            let b = rw.results(made)[0];
            widen_bool(rw, b)
        }
        How::Select => {
            let [a, b, c] = <[ValueId; 3]>::try_from(operands).ok()?;
            let t = rw.module().value(c).ty;
            let i1 = rw.ctx().intern_type(Type::Integer(1));
            let zero = int(rw, 0, t);
            let text = rw.module().intern_string("ne");
            let p = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
            let cond = rw.create_before(op, OpSpec::new("arith.cmpi").operands(&[c, zero]).result(i1).attr("predicate", p));
            let cond = rw.results(cond)[0];
            rw.replace_with(op, OpSpec::new("arith.select").operands(&[cond, a, b]).result(ty))
        }
        How::Constant => {
            let value = rw.m().attr(op, "value")?.clone();
            let attr = rw.ctx().intern_attr(value);
            rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", attr))
        }
        How::Extend(signed) => rw.replace_with(op, OpSpec::new(if signed { "arith.extsi" } else { "arith.extui" }).operands(&operands).result(ty)),
        How::Shift(name) => {
            let [x, by] = <[ValueId; 2]>::try_from(operands).ok()?;
            let w = width(rw, ty)?;
            let mask = int(rw, i128::from(w) - 1, ty);
            let by = made(rw, op, OpSpec::new("arith.andi").operands(&[by, mask]).result(ty));
            rw.replace_with(op, OpSpec::new(name).operands(&[x, by]).result(ty))
        }
        How::Rotate(left) => {
            // `(x << n) | (x >> (w - n))`, with `n` taken modulo `w` and the second amount too, so that a rotation by 0 shifts by 0
            let [x, by] = <[ValueId; 2]>::try_from(operands).ok()?;
            let w = width(rw, ty)?;
            let mask = int(rw, i128::from(w) - 1, ty);
            let wide = int(rw, i128::from(w), ty);
            let n = made(rw, op, OpSpec::new("arith.andi").operands(&[by, mask]).result(ty));
            let rest = made(rw, op, OpSpec::new("arith.subi").operands(&[wide, n]).result(ty));
            let rest = made(rw, op, OpSpec::new("arith.andi").operands(&[rest, mask]).result(ty));
            let (first, second) = if left { (("arith.shli", n), ("arith.shrui", rest)) } else { (("arith.shrui", n), ("arith.shli", rest)) };
            let a = made(rw, op, OpSpec::new(first.0).operands(&[x, first.1]).result(ty));
            let b = made(rw, op, OpSpec::new(second.0).operands(&[x, second.1]).result(ty));
            rw.replace_with(op, OpSpec::new("arith.ori").operands(&[a, b]).result(ty))
        }
        How::ExtendBits => {
            let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
            let w = width(rw, ty)?;
            let bits = match rw.m().attr(op, "bitsToTake")? {
                AttrValue::Int(id, _) => rw.module().integer(*id)?.to_i64()?,
                AttrValue::Typed { value, .. } => match rw.ctx().get_attr(*value)? {
                    AttrValue::Int(id, _) => rw.module().integer(*id)?.to_i64()?,
                    _ => return None,
                },
                _ => return None,
            };
            let up = int(rw, i128::from(w) - i128::from(bits), ty);
            let high = made(rw, op, OpSpec::new("arith.shli").operands(&[x, up]).result(ty));
            rw.replace_with(op, OpSpec::new("arith.shrsi").operands(&[high, up]).result(ty))
        }
        How::TruncSat(signed) => {
            let [x] = <[ValueId; 1]>::try_from(operands).ok()?;
            let xty = rw.module().value(x).ty;
            let w = width(rw, ty)?;
            let bool_ty = rw.ctx().intern_type(Type::Integer(1));
            let real = |rw: &mut Rw, n: i128| {
                let r = dark_lang_common::value_store::Real::new(rug::Integer::from(n), rug::Integer::from(0), true);
                let id = rw.module().buf.value_store.intern_real(r);
                let inner = rw.ctx().intern_attr(AttrValue::Real(id, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: xty, span: TokenSpanIndex::INVALID });
                rw.constant(op, typed, xty)
            };
            let cmp = |rw: &mut Rw, word: &str, a: ValueId, b: ValueId| {
                let text = rw.module().intern_string(word);
                let p = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
                made(rw, op, OpSpec::new("arith.cmpf").operands(&[a, b]).result(bool_ty).attr("predicate", p))
            };
            let (above, below, max, min) = if signed {
                let half = 1i128 << (w - 1);
                (real(rw, half), real(rw, -half), half - 1, -half)
            } else {
                (real(rw, 1i128 << w), real(rw, 0), -1, 0)
            };
            let nan = cmp(rw, "uno", x, x);
            let high = cmp(rw, "oge", x, above);
            // an unsigned value that is not above zero is zero (the truncation of a value in (-1, 0) is too)
            let low = cmp(rw, "ole", x, below);
            let zero_f = real(rw, 0);
            let out_of_range = made(rw, op, OpSpec::new("arith.ori").operands(&[high, low]).result(bool_ty));
            let out_of_range = made(rw, op, OpSpec::new("arith.ori").operands(&[out_of_range, nan]).result(bool_ty));
            let safe = made(rw, op, OpSpec::new("arith.select").operands(&[out_of_range, zero_f, x]).result(xty));
            let converted = made(rw, op, OpSpec::new(if signed { "arith.fptosi" } else { "arith.fptoui" }).operand(safe).result(ty));
            let (zero, max, min) = (int(rw, 0, ty), int(rw, max, ty), int(rw, min, ty));
            let r = made(rw, op, OpSpec::new("arith.select").operands(&[low, min, converted]).result(ty));
            let r = made(rw, op, OpSpec::new("arith.select").operands(&[high, max, r]).result(ty));
            rw.replace_with(op, OpSpec::new("arith.select").operands(&[nan, zero, r]).result(ty))
        }
        How::Wrap => rw.replace_with(op, OpSpec::new("arith.trunci").operands(&operands).result(ty)),
    }
}

