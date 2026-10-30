//! The `arith` ops that are described declaratively: the two operand binary ops and `negf`.
//! Everything about them — syntax, conversion, printing, checks — comes from these tables.

use crate::parser::{
    declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeRule},
    ir::flags::OpFlags,
};

const TWO: OperandSpec = OperandSpec {
    name: "operands",
    arity: Arity::Exactly(2),
    constraint: Constraint::Any,
    ty: TypeRule::Free,
};

const ONE: OperandSpec = OperandSpec {
    name: "operand",
    arity: Arity::Exactly(1),
    constraint: Constraint::FloatLike,
    ty: TypeRule::Free,
};

/// `%r = arith.<op> %a, %b : T`
macro_rules! binary {
    ($(($ident:ident, $name:literal, $constraint:expr, $flags:expr)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[OperandSpec { constraint: $constraint, ..TWO }],
            results: &[ResultSpec { name: "result", ty: TypeRule::Same("operands"), constraint: Constraint::Any }],
            format: "$operands attr-dict : type($operands)",
            flags: $flags,
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

const PURE: OpFlags = OpFlags::PURE;
const COMM: OpFlags = OpFlags::PURE.union(OpFlags::COMMUTATIVE);
// a division or remainder may trap, so it is not pure
const TRAPS: OpFlags = OpFlags::MAY_TRAP;

binary! {
    (ADDI, "arith.addi", Constraint::IntLike, COMM),
    (SUBI, "arith.subi", Constraint::IntLike, PURE),
    (MULI, "arith.muli", Constraint::IntLike, COMM),
    (DIVSI, "arith.divsi", Constraint::IntLike, TRAPS),
    (DIVUI, "arith.divui", Constraint::IntLike, TRAPS),
    (REMSI, "arith.remsi", Constraint::IntLike, TRAPS),
    (REMUI, "arith.remui", Constraint::IntLike, TRAPS),
    (CEILDIVSI, "arith.ceildivsi", Constraint::IntLike, TRAPS),
    (FLOORDIVSI, "arith.floordivsi", Constraint::IntLike, TRAPS),
    (ANDI, "arith.andi", Constraint::IntLike, COMM),
    (ORI, "arith.ori", Constraint::IntLike, COMM),
    (XORI, "arith.xori", Constraint::IntLike, COMM),
    (SHLI, "arith.shli", Constraint::IntLike, PURE),
    (SHRSI, "arith.shrsi", Constraint::IntLike, PURE),
    (SHRUI, "arith.shrui", Constraint::IntLike, PURE),
    (MAXSI, "arith.maxsi", Constraint::IntLike, COMM),
    (MAXUI, "arith.maxui", Constraint::IntLike, COMM),
    (MINSI, "arith.minsi", Constraint::IntLike, COMM),
    (MINUI, "arith.minui", Constraint::IntLike, COMM),
    (ADDF, "arith.addf", Constraint::FloatLike, COMM),
    (SUBF, "arith.subf", Constraint::FloatLike, PURE),
    (MULF, "arith.mulf", Constraint::FloatLike, COMM),
    (DIVF, "arith.divf", Constraint::FloatLike, PURE),
    (REMF, "arith.remf", Constraint::FloatLike, PURE),
    (MAXIMUMF, "arith.maximumf", Constraint::FloatLike, PURE),
    (MINIMUMF, "arith.minimumf", Constraint::FloatLike, PURE),
    (MAXNUMF, "arith.maxnumf", Constraint::FloatLike, PURE),
    (MINNUMF, "arith.minnumf", Constraint::FloatLike, PURE),
}

/// `%r = arith.negf %a : T`
static NEGF: OpSpec = OpSpec {
    name: "arith.negf",
    operands: &[ONE],
    results: &[ResultSpec {
        name: "result",
        ty: TypeRule::Same("operand"),
        constraint: Constraint::Any,
    }],
    format: "$operand attr-dict : type($operand)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

pub(super) static ALL: &[&OpSpec] = &[
    &ADDI,
    &SUBI,
    &MULI,
    &DIVSI,
    &DIVUI,
    &REMSI,
    &REMUI,
    &CEILDIVSI,
    &FLOORDIVSI,
    &ANDI,
    &ORI,
    &XORI,
    &SHLI,
    &SHRSI,
    &SHRUI,
    &MAXSI,
    &MAXUI,
    &MINSI,
    &MINUI,
    &ADDF,
    &SUBF,
    &MULF,
    &DIVF,
    &REMF,
    &MAXIMUMF,
    &MINIMUMF,
    &MAXNUMF,
    &MINNUMF,
    &NEGF,
];

pub(super) fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().find(|s| s.name == name)
}
