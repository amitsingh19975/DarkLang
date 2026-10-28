//! The `any` ops. Everything about them — syntax, conversion, printing, checks — comes from these
//! tables.

use crate::parser::{
    declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeAttrSpec, TypeRule},
    ir::flags::OpFlags,
};

const fn operand(constraint: Constraint) -> OperandSpec {
    OperandSpec { name: "in", arity: Arity::One, constraint, ty: TypeRule::Free }
}

const fn result(constraint: Constraint, ty: TypeRule) -> ResultSpec {
    ResultSpec { name: "out", ty, constraint }
}

/// `%a = any.make %x : i32 to any`: a value of a type an `any` can hold, made into one.
static MAKE: OpSpec = OpSpec {
    name: "any.make",
    operands: &[operand(Constraint::Boxable)],
    results: &[result(Constraint::AnyValue, TypeRule::Free)],
    format: "$in attr-dict : type($in) to type($out)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// `%t = any.is %a : any to i32`: whether it holds that type. The type is kept in the `type`
/// attribute.
static IS: OpSpec = OpSpec {
    name: "any.is",
    operands: &[operand(Constraint::AnyValue)],
    results: &[result(Constraint::Any, TypeRule::I1)],
    format: "$in attr-dict : type($in) to type($ty)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[TypeAttrSpec { name: "ty", attr: "type", constraint: Constraint::Boxable }],
};

/// `%v = any.extract %a : any to i32`: the value back out. It traps when the `any` holds another
/// type: a mistake the program made at run time.
static EXTRACT: OpSpec = OpSpec {
    name: "any.extract",
    operands: &[operand(Constraint::AnyValue)],
    results: &[result(Constraint::Boxable, TypeRule::Free)],
    format: "$in attr-dict : type($in) to type($out)",
    flags: OpFlags::MAY_TRAP,
    hidden: &[],
    type_attrs: &[],
};

pub(super) static ALL: &[&OpSpec] = &[&MAKE, &IS, &EXTRACT];

pub(super) fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().find(|s| s.name == name)
}
