//! `emitc` run as what it describes: C arithmetic and variables. The expressions are `arith` (`emitc.add` is `addi` or `addf` by its type, `emitc.cmp` a comparison,
//! `emitc.conditional` a select), `emitc.constant` a constant, and a variable is a memref of no dimensions: `!emitc.lvalue<T>` is `memref<T>`, `emitc.variable` allocates
//! it, `emitc.load` and `emitc.assign` read and write it, and `emitc.add_assign` and its kin read, compute and write. `!emitc.size_t`, `ssize_t` and `ptrdiff_t` are `index`.
//! The ops are written in the generic form (`"emitc.add"(%a, %b) : (i32, i32) -> i32`), which MLIR takes as it is. Not here: the structure of C
//! (`file`, `func`, `if`, `for`, `do`, `switch`, `class`, `include`, `verbatim`), pointers and fields, `call_opaque`.

use crate::parser::{
    ir::{
        attr::AttrValue,
        dialect::dialect::Builtin,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::Type,
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

use super::Hooks;

const LOWERED: &[&str] = &[
    "emitc.add", "emitc.sub", "emitc.mul", "emitc.div", "emitc.rem", "emitc.bitwise_and", "emitc.bitwise_or", "emitc.bitwise_xor", "emitc.bitwise_not",
    "emitc.bitwise_left_shift", "emitc.bitwise_right_shift", "emitc.logical_and", "emitc.logical_or", "emitc.logical_not", "emitc.unary_minus",
    "emitc.unary_plus", "emitc.cast", "emitc.cmp", "emitc.conditional", "emitc.constant", "emitc.variable", "emitc.load", "emitc.assign",
    "emitc.add_assign", "emitc.div_assign", "emitc.mul_assign", "emitc.rem_assign", "emitc.sub_assign",
];

pub(super) fn hooks() -> Hooks {
    Hooks {
        parse: None,
        convert: None,
        lower: Some(("arith", patterns)),
        exec: None,
        lowered: LOWERED,
        types: Some((&["emitc.lvalue", "emitc.size_t", "emitc.ssize_t", "emitc.ptrdiff_t"], builtin)),
    }
}

fn builtin(name: &str, params: &[TypeId], _text: &str) -> Option<Builtin> {
    match name {
        "emitc.size_t" | "emitc.ssize_t" | "emitc.ptrdiff_t" => Some(Builtin::New(Type::Index)),
        "emitc.lvalue" => params.first().map(|&elem| Builtin::New(Type::Memref { elem, dims: smallvec::SmallVec::new(), attrs: AttrId::INVALID })),
        _ => None,
    }
}

type Rw<'a, 'b> = Rewriter<'a, 'b>;

fn is_float(rw: &Rw, ty: TypeId) -> bool {
    matches!(rw.ctx().get_type(ty.base()), Some(Type::Float(_)))
}

fn int_bits(rw: &Rw, ty: TypeId) -> Option<u32> {
    match rw.ctx().get_type(ty.base())? {
        Type::Integer(n) => Some(*n),
        Type::Index => Some(64),
        _ => None,
    }
}

fn arithmetic(rw: &mut Rw, op: OpId, float_op: &'static str, int_op: &'static str) -> Option<()> {
    let [a, b] = rw.operands::<2>(op)?;
    let ty = rw.module().value(a).ty;
    let name = if is_float(rw, ty) { float_op } else { int_op };
    if name.is_empty() {
        return None;
    }
    rw.replace_with(op, OpSpec::new(name).operands(&[a, b]).result(ty))
}

fn all_ones(rw: &mut Rw, op: OpId, ty: TypeId) -> ValueId {
    let id = rw.module().intern_int(-1);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(op, typed, ty)
}

/// The scalar a variable holds, read, combined with `value`, and written back.
fn compound(rw: &mut Rw, op: OpId, float_op: &'static str, int_op: &'static str) -> Option<()> {
    let [var, value] = rw.operands::<2>(op)?;
    let Some(Type::Memref { elem, .. }) = rw.ctx().get_type(rw.module().value(var).ty.base()).cloned() else { return None };
    let old = rw.create_before(op, OpSpec::new("memref.load").operand(var).result(elem));
    let old = rw.results(old)[0];
    let name = if is_float(rw, elem) { float_op } else { int_op };
    let new = rw.create_before(op, OpSpec::new(name).operands(&[old, value]).result(elem));
    let new = rw.results(new)[0];
    rw.replace_with(op, OpSpec::new("memref.store").operands(&[new, var]))
}

fn patterns(set: &mut PatternSet) {
    for (name, f, i) in [
        ("emitc.add", "arith.addf", "arith.addi"),
        ("emitc.sub", "arith.subf", "arith.subi"),
        ("emitc.mul", "arith.mulf", "arith.muli"),
        ("emitc.div", "arith.divf", "arith.divsi"),
        ("emitc.rem", "arith.remf", "arith.remsi"),
        ("emitc.bitwise_and", "", "arith.andi"),
        ("emitc.bitwise_or", "", "arith.ori"),
        ("emitc.bitwise_xor", "", "arith.xori"),
        ("emitc.bitwise_left_shift", "", "arith.shli"),
        ("emitc.bitwise_right_shift", "", "arith.shrsi"),
        ("emitc.logical_and", "", "arith.andi"),
        ("emitc.logical_or", "", "arith.ori"),
    ] {
        set.on(name).named("emitc-to-arith").run(move |rw, op| arithmetic(rw, op, f, i));
    }
    for (name, f, i) in [
        ("emitc.add_assign", "arith.addf", "arith.addi"),
        ("emitc.sub_assign", "arith.subf", "arith.subi"),
        ("emitc.mul_assign", "arith.mulf", "arith.muli"),
        ("emitc.div_assign", "arith.divf", "arith.divsi"),
        ("emitc.rem_assign", "arith.remf", "arith.remsi"),
    ] {
        set.on(name).named("emitc-to-arith").run(move |rw, op| compound(rw, op, f, i));
    }
    for name in ["emitc.bitwise_not", "emitc.logical_not"] {
        set.on(name).named("emitc-to-arith").run(|rw, op| {
            let [x] = rw.operands::<1>(op)?;
            let ty = rw.module().value(x).ty;
            let ones = all_ones(rw, op, ty);
            rw.replace_with(op, OpSpec::new("arith.xori").operands(&[x, ones]).result(ty))
        });
    }
    set.on("emitc.unary_plus").named("emitc-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        rw.replace(op, &[x])
    });
    set.on("emitc.unary_minus").named("emitc-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let ty = rw.module().value(x).ty;
        if is_float(rw, ty) {
            return rw.replace_with(op, OpSpec::new("arith.negf").operand(x).result(ty));
        }
        let id = rw.module().intern_int(0);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        let zero = rw.constant(op, typed, ty);
        rw.replace_with(op, OpSpec::new("arith.subi").operands(&[zero, x]).result(ty))
    });
    set.on("emitc.cast").named("emitc-to-arith").run(|rw, op| {
        let [x] = rw.operands::<1>(op)?;
        let (from, to) = (rw.module().value(x).ty, rw.module().value(*rw.results(op).first()?).ty);
        if from == to {
            return rw.replace(op, &[x]);
        }
        let name = match (is_float(rw, from), is_float(rw, to)) {
            (true, true) => {
                let (a, b) = match (rw.ctx().get_type(from.base())?, rw.ctx().get_type(to.base())?) {
                    (Type::Float(a), Type::Float(b)) => (a.width(), b.width()),
                    _ => return None,
                };
                if b > a { "arith.extf" } else { "arith.truncf" }
            }
            (false, true) => "arith.sitofp",
            (true, false) => "arith.fptosi",
            (false, false) => {
                let (a, b) = (int_bits(rw, from)?, int_bits(rw, to)?);
                match (rw.ctx().get_type(from.base())?, rw.ctx().get_type(to.base())?) {
                    (Type::Index, _) | (_, Type::Index) => "arith.index_cast",
                    _ if b > a => "arith.extsi",
                    _ => "arith.trunci",
                }
            }
        };
        rw.replace_with(op, OpSpec::new(name).operand(x).result(to))
    });
    set.on("emitc.conditional").named("emitc-to-arith").run(|rw, op| {
        let [c, a, b] = rw.operands::<3>(op)?;
        let ty = rw.module().value(a).ty;
        rw.replace_with(op, OpSpec::new("arith.select").operands(&[c, a, b]).result(ty))
    });
    // `predicate`: 0 eq, 1 ne, 2 lt, 3 le, 4 gt, 5 ge
    set.on("emitc.cmp").named("emitc-to-arith").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        let ty = rw.module().value(a).ty;
        let n = rw.m().int_attr(op, "predicate")?.to_i64()?;
        let float = is_float(rw, ty);
        let word = match (n, float) {
            (0, true) => "oeq",
            (1, true) => "one",
            (2, true) => "olt",
            (3, true) => "ole",
            (4, true) => "ogt",
            (5, true) => "oge",
            (0, false) => "eq",
            (1, false) => "ne",
            (2, false) => "slt",
            (3, false) => "sle",
            (4, false) => "sgt",
            (5, false) => "sge",
            _ => return None,
        };
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let text = rw.module().intern_string(word);
        let p = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        rw.replace_with(op, OpSpec::new(if float { "arith.cmpf" } else { "arith.cmpi" }).operands(&[a, b]).result(i1).attr("predicate", p))
    });
    set.on("emitc.constant").named("emitc-to-arith").run(|rw, op| {
        let value = rw.m().attr(op, "value")?.clone();
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let attr = rw.ctx().intern_attr(value);
        rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", attr))
    });
    // a variable is a buffer of one element
    set.on("emitc.variable").named("emitc-to-arith").run(|rw, op| {
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let initial = rw.m().attr(op, "value").cloned();
        let made = rw.create_before(op, OpSpec::new("memref.alloca").result(ty));
        let var = rw.results(made)[0];
        if let (Some(value), Some(Type::Memref { elem, .. })) = (initial, rw.ctx().get_type(ty.base()).cloned()) {
            // `value = 0 : i32` is a literal of the element type; an opaque initializer is not a value
            if !matches!(value, AttrValue::Str(..)) {
                let attr = rw.ctx().intern_attr(value);
                let c = rw.constant(op, attr, elem);
                rw.create_before(op, OpSpec::new("memref.store").operands(&[c, var]));
            }
        }
        rw.replace(op, &[var])
    });
    set.on("emitc.load").named("emitc-to-arith").run(|rw, op| {
        let [var] = rw.operands::<1>(op)?;
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        rw.replace_with(op, OpSpec::new("memref.load").operand(var).result(ty))
    });
    set.on("emitc.assign").named("emitc-to-arith").run(|rw, op| {
        let [var, value] = rw.operands::<2>(op)?;
        rw.replace_with(op, OpSpec::new("memref.store").operands(&[value, var]))
    });
}
