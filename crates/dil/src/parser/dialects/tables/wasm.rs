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
    ("wasmssa.shl", How::One("arith.shli")),
    ("wasmssa.shr_s", How::One("arith.shrsi")),
    ("wasmssa.shr_u", How::One("arith.shrui")),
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
];

pub(super) fn lowered() -> &'static [&'static str] {
    static L: std::sync::OnceLock<&'static [&'static str]> = std::sync::OnceLock::new();
    L.get_or_init(|| Box::leak(OPS.iter().map(|(n, _)| *n).collect::<Vec<_>>().into_boxed_slice()))
}

pub(super) fn hooks() -> Hooks {
    Hooks { parse: None, convert: None, lower: Some(("arith", patterns)), exec: None, lowered: lowered(), types: None }
}

type Rw<'a, 'b> = Rewriter<'a, 'b>;

fn patterns(set: &mut PatternSet) {
    for &(name, how) in OPS {
        set.on(name).named("wasm-to-arith").run(move |rw, op| lower(rw, op, how));
    }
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
        How::Wrap => rw.replace_with(op, OpSpec::new("arith.trunci").operands(&operands).result(ty)),
    }
}

