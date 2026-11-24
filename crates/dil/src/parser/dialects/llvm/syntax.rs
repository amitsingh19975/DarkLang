//! The custom syntax of the `llvm` ops that work on values of one type: the integer and float arithmetic, and the intrinsics that are the same shape.
//!
//! ```text
//! %r = llvm.add %a, %b : i32                         %r = llvm.fneg %x : f32
//! %r = llvm.zext %x : i1 to i32                      the conversions: zext sext trunc fpext fptrunc fptosi fptoui sitofp uitofp bitcast
//! %r = llvm.intr.sadd.sat %a, %b : i32               %r = llvm.intr.bitreverse %x : i32
//! %p = llvm.intr.sadd.with.overflow %a, %b : i32     `%p` is `!llvm.struct<(i32, i1)>`: the wrapped result and whether it overflowed
//! ```
//!
//! MLIR prints most of these in the generic form (`"llvm.add"(%a, %b) : (i32, i32) -> i32`), which is always accepted too and is what the module is handed to
//! MLIR as, so a program may use either. The rest of the dialect is still written in the generic form.

use std::fmt;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeRule},
        ir::{
            context::Context,
            dumper::Writer,
            flags::OpFlags,
            module::Module,
            op::Op,
            types::{AggKind, Field, Repr, Type},
        },
    },
};

const TWO: OperandSpec = OperandSpec { name: "operands", arity: Arity::Exactly(2), constraint: Constraint::IntLike, ty: TypeRule::Free };
const ONE: OperandSpec = OperandSpec { name: "operand", arity: Arity::One, constraint: Constraint::IntLike, ty: TypeRule::Free };

/// `%r = <op> %a, %b : T`
macro_rules! binary {
    ($(($ident:ident, $name:literal, $constraint:expr)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[OperandSpec { constraint: $constraint, ..TWO }],
            results: &[ResultSpec { name: "result", ty: TypeRule::Same("operands"), constraint: Constraint::Any }],
            format: "$operands attr-dict : type($operands)",
            flags: OpFlags::empty(),
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

/// `%r = <op> %a : T`
macro_rules! unary {
    ($(($ident:ident, $name:literal, $constraint:expr)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[OperandSpec { constraint: $constraint, ..ONE }],
            results: &[ResultSpec { name: "result", ty: TypeRule::Same("operand"), constraint: Constraint::Any }],
            format: "$operand attr-dict : type($operand)",
            flags: OpFlags::empty(),
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

/// `%r = <op> %x : A to B`
macro_rules! cast {
    ($(($ident:ident, $name:literal)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[OperandSpec { name: "arg", arity: Arity::One, constraint: Constraint::Any, ty: TypeRule::Free }],
            results: &[ResultSpec { name: "res", ty: TypeRule::Free, constraint: Constraint::Any }],
            format: "$arg attr-dict : type($arg) to type($res)",
            flags: OpFlags::empty(),
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

cast! {
    (ZEXT, "llvm.zext"),
    (SEXT, "llvm.sext"),
    (TRUNC, "llvm.trunc"),
    (FPEXT, "llvm.fpext"),
    (FPTRUNC, "llvm.fptrunc"),
    (FPTOSI, "llvm.fptosi"),
    (FPTOUI, "llvm.fptoui"),
    (SITOFP, "llvm.sitofp"),
    (UITOFP, "llvm.uitofp"),
    (BITCAST, "llvm.bitcast"),
}

binary! {
    (ADD, "llvm.add", Constraint::IntLike),
    (SUB, "llvm.sub", Constraint::IntLike),
    (MUL, "llvm.mul", Constraint::IntLike),
    (SDIV, "llvm.sdiv", Constraint::IntLike),
    (UDIV, "llvm.udiv", Constraint::IntLike),
    (SREM, "llvm.srem", Constraint::IntLike),
    (UREM, "llvm.urem", Constraint::IntLike),
    (AND, "llvm.and", Constraint::IntLike),
    (OR, "llvm.or", Constraint::IntLike),
    (XOR, "llvm.xor", Constraint::IntLike),
    (SHL, "llvm.shl", Constraint::IntLike),
    (LSHR, "llvm.lshr", Constraint::IntLike),
    (ASHR, "llvm.ashr", Constraint::IntLike),
    (FADD, "llvm.fadd", Constraint::FloatLike),
    (FSUB, "llvm.fsub", Constraint::FloatLike),
    (FMUL, "llvm.fmul", Constraint::FloatLike),
    (FDIV, "llvm.fdiv", Constraint::FloatLike),
    (FREM, "llvm.frem", Constraint::FloatLike),
    (UADD_SAT, "llvm.intr.uadd.sat", Constraint::IntLike),
    (SADD_SAT, "llvm.intr.sadd.sat", Constraint::IntLike),
    (USUB_SAT, "llvm.intr.usub.sat", Constraint::IntLike),
    (SSUB_SAT, "llvm.intr.ssub.sat", Constraint::IntLike),
    (USHL_SAT, "llvm.intr.ushl.sat", Constraint::IntLike),
    (SSHL_SAT, "llvm.intr.sshl.sat", Constraint::IntLike),
    (SMAX, "llvm.intr.smax", Constraint::IntLike),
    (SMIN, "llvm.intr.smin", Constraint::IntLike),
    (UMAX, "llvm.intr.umax", Constraint::IntLike),
    (UMIN, "llvm.intr.umin", Constraint::IntLike),
}

unary! {
    (FNEG, "llvm.fneg", Constraint::FloatLike),
    (BITREVERSE, "llvm.intr.bitreverse", Constraint::IntLike),
}

static ALL: &[&OpSpec] = &[
    &ADD, &SUB, &MUL, &SDIV, &UDIV, &SREM, &UREM, &AND, &OR, &XOR, &SHL, &LSHR, &ASHR, &FADD, &FSUB, &FMUL, &FDIV, &FREM, &UADD_SAT, &SADD_SAT, &USUB_SAT,
    &SSUB_SAT, &USHL_SAT, &SSHL_SAT, &SMAX, &SMIN, &UMAX, &UMIN, &FNEG, &BITREVERSE,
    &ZEXT, &SEXT, &TRUNC, &FPEXT, &FPTRUNC, &FPTOSI, &FPTOUI, &SITOFP, &UITOFP, &BITCAST,
];

/// The six ops whose result is the wrapped value and whether it overflowed.
const OVERFLOW: &[&str] = &[
    "llvm.intr.uadd.with.overflow",
    "llvm.intr.sadd.with.overflow",
    "llvm.intr.usub.with.overflow",
    "llvm.intr.ssub.with.overflow",
    "llvm.intr.umul.with.overflow",
    "llvm.intr.smul.with.overflow",
];

/// The declarative description of an op of this file (the overflow ones are written by hand, below).
pub(super) fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().find(|s| s.name == name)
}

/// The ops this file knows the syntax of.
pub(super) fn handles(name: &str) -> bool {
    find(name).is_some() || OVERFLOW.contains(&name)
}

pub(super) fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    if let Some(spec) = find(name) {
        return crate::parser::declarative::parse(p, spec);
    }
    if !OVERFLOW.contains(&name) {
        return CstParserResult::Skip;
    }
    p.value_use();
    p.expect(Comma);
    p.value_use();
    p.opt_attr_dict();
    p.colon_type();
    CstParserResult::Success
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if let Some(spec) = find(name) {
        crate::parser::declarative::convert(cx, spec);
        return ConvertResult::Success;
    }
    let Some(ty) = cx.colon_type() else { return ConvertResult::Success };
    let uses = cx.find_all(NodeKind::ValueUse);
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    for n in uses {
        cx.operand(n, Some(ty));
    }
    // `!llvm.struct<(T, i1)>`: the same struct the generic form's type spells
    let i1 = cx.intern_type(Type::Integer(1));
    let fields = [ty, i1]
        .into_iter()
        .enumerate()
        .map(|(i, ty)| Field { name: cx.string_id(&i.to_string()), ty })
        .collect();
    let pair = cx.intern_type(Type::Aggregate { kind: AggKind::Struct, fields, repr: Repr::C });
    cx.results(&[pair]);
    ConvertResult::Success
}

pub(super) fn dump(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let name = module.get_string(op.name);
    if let Some(spec) = find(name) {
        return crate::parser::declarative::dump(w, ctx, module, op, spec);
    }
    // only when the operands are the same type and the result is the pair that goes with it: anything else is printed in the generic form
    let [a, b] = [op.operands.first()?, op.operands.get(1)?];
    let ty = module.value(a.value).ty;
    if op.operands.len() != 2 || module.value(b.value).ty != ty || op.results.len() != 1 {
        return None;
    }
    let Type::Aggregate { fields, .. } = ctx.get_type(module.value(op.results[0].0).ty.base())? else { return None };
    if fields.len() != 2 || fields[0].ty != ty || !matches!(ctx.get_type(fields[1].ty.base()), Some(Type::Integer(1))) {
        return None;
    }
    Some((|| {
        w.write_str(name)?;
        w.write_str(" ")?;
        w.write_uses(module, &op.operands)?;
        w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
        w.write_str(" : ")?;
        w.write_type(ctx, module, ty)
    })())
}
