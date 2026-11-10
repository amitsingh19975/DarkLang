//! The builtin ops that are described declaratively: `unrealized_conversion_cast`, which MLIR has and the lowering of `memref` uses to join a
//! `memref` to its descriptor while the types change (`convert-memref-types` removes it). A program does not write it.

use crate::parser::{
    declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeRule},
    ir::flags::OpFlags,
};

const CAST: &str = "builtin.unrealized_conversion_cast";

/// `%d = builtin.unrealized_conversion_cast %m : memref<4xf32> to struct<…>`
static CAST_SPEC: OpSpec = OpSpec {
    name: CAST,
    operands: &[OperandSpec {
        name: "in",
        arity: Arity::One,
        constraint: Constraint::Any,
        ty: TypeRule::Free,
    }],
    results: &[ResultSpec {
        name: "out",
        ty: TypeRule::Free,
        constraint: Constraint::Any,
    }],
    format: "$in attr-dict : type($in) to type($out)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

pub(super) fn find(name: &str) -> Option<&'static OpSpec> {
    (name == CAST).then_some(&CAST_SPEC)
}
