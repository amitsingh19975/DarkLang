//! The `memref` ops that are described declaratively: `rank`. (What stands between a `memref` and its descriptor while `memref`
//! is being lowered is `builtin.unrealized_conversion_cast`, as in MLIR.)

use crate::parser::{
    declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeRule},
    ir::flags::OpFlags,
};

/// `%r = memref.rank %m : memref<?x4xf32>`
static RANK: OpSpec = OpSpec {
    name: "memref.rank",
    operands: &[OperandSpec {
        name: "in",
        arity: Arity::One,
        constraint: Constraint::Memref,
        ty: TypeRule::Free,
    }],
    results: &[ResultSpec {
        name: "out",
        ty: TypeRule::Index,
        constraint: Constraint::Any,
    }],
    format: "$in attr-dict : type($in)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

pub(super) static ALL: &[&OpSpec] = &[&RANK];

pub(super) fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().find(|s| s.name == name)
}
