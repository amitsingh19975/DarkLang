//! The `memref` ops that are described declaratively: `rank`, and the two ops that stand between a `memref`
//! and its descriptor while `memref` is being lowered (MLIR's `unrealized_conversion_cast`): they are made by
//! the lowering and removed by the type conversion, and a program does not write them.

use crate::parser::{
    declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeRule},
    ir::flags::OpFlags,
};

/// `%d = memref.descriptor %m : memref<4xf32> to struct<…>`
static DESCRIPTOR: OpSpec = OpSpec {
    name: "memref.descriptor",
    operands: &[OperandSpec {
        name: "in",
        arity: Arity::One,
        constraint: Constraint::Memref,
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

/// `%m = memref.from_descriptor %d : struct<…> to memref<4xf32>`
static FROM_DESCRIPTOR: OpSpec = OpSpec {
    name: "memref.from_descriptor",
    operands: &[OperandSpec {
        name: "in",
        arity: Arity::One,
        constraint: Constraint::Any,
        ty: TypeRule::Free,
    }],
    results: &[ResultSpec {
        name: "out",
        ty: TypeRule::Free,
        constraint: Constraint::Memref,
    }],
    format: "$in attr-dict : type($in) to type($out)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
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

pub(super) static ALL: &[&OpSpec] = &[&DESCRIPTOR, &FROM_DESCRIPTOR, &RANK];

pub(super) fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().find(|s| s.name == name)
}
