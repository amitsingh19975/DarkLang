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
    (CEILDIVUI, "arith.ceildivui", Constraint::IntLike, TRAPS),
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

/// `%y = arith.assume_range %x {lo = 1, hi = 4294967295} : i32`: the same integer, which the program promises is in `lo ..= hi`: both are bit patterns
/// in unsigned order, and a range with `lo > hi` wraps (`lo` up to the largest value, then the smallest up to `hi`), so `{lo = 1, hi = -1}` is every `i32` but 0.
/// It is undefined behaviour when `x` is outside, which the optimizer is told and the VM checks (`assume-ranges`, `check-ranges`). Not pure: it must not move
/// above the test that makes it true.
static ASSUME_RANGE: OpSpec = OpSpec {
    name: "arith.assume_range",
    operands: &[OperandSpec { constraint: Constraint::IntLike, ..ONE }],
    results: &[ResultSpec {
        name: "result",
        ty: TypeRule::Same("operand"),
        constraint: Constraint::Any,
    }],
    format: "$operand attr-dict : type($operand)",
    flags: OpFlags::MAY_TRAP,
    hidden: &[],
    type_attrs: &[],
};

/// `%sum, %overflow = arith.addui_extended %a, %b : i32, i1`: the sum, and whether it wrapped.
static ADDUI_EXTENDED: OpSpec = OpSpec {
    name: "arith.addui_extended",
    operands: &[OperandSpec {
        constraint: Constraint::IntLike,
        ..TWO
    }],
    results: &[
        ResultSpec {
            name: "sum",
            ty: TypeRule::Same("operands"),
            constraint: Constraint::Any,
        },
        ResultSpec {
            name: "overflow",
            ty: TypeRule::Free,
            constraint: Constraint::I1Like,
        },
    ],
    format: "$operands attr-dict : type($operands), type($overflow)",
    flags: OpFlags::PURE.union(OpFlags::COMMUTATIVE),
    hidden: &[],
    type_attrs: &[],
};

/// `%low, %high = arith.mulsi_extended %a, %b : i32`: the product at twice the width, as two halves.
macro_rules! mul_extended {
    ($(($ident:ident, $name:literal)),* $(,)?) => {$(
        static $ident: OpSpec = OpSpec {
            name: $name,
            operands: &[OperandSpec { constraint: Constraint::IntLike, ..TWO }],
            results: &[
                ResultSpec { name: "low", ty: TypeRule::Same("operands"), constraint: Constraint::Any },
                ResultSpec { name: "high", ty: TypeRule::Same("operands"), constraint: Constraint::Any },
            ],
            format: "$operands attr-dict : type($operands)",
            flags: COMM,
            hidden: &[],
            type_attrs: &[],
        };
    )*};
}

mul_extended! {
    (MULSI_EXTENDED, "arith.mulsi_extended"),
    (MULUI_EXTENDED, "arith.mului_extended"),
}

/// `%r = arith.scaleb %x, %e : f32, i32`: `x · 2ᵉ`.
static SCALEB: OpSpec = OpSpec {
    name: "arith.scaleb",
    operands: &[
        OperandSpec {
            name: "value",
            arity: Arity::One,
            constraint: Constraint::FloatLike,
            ty: TypeRule::Free,
        },
        OperandSpec {
            name: "exponent",
            arity: Arity::One,
            constraint: Constraint::IntLike,
            ty: TypeRule::Free,
        },
    ],
    results: &[ResultSpec {
        name: "result",
        ty: TypeRule::Same("value"),
        constraint: Constraint::Any,
    }],
    format: "$value, $exponent attr-dict : type($value), type($exponent)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

pub(super) static ALL: &[&OpSpec] = &[
    &SCALEB,
    &CEILDIVUI,
    &ADDUI_EXTENDED,
    &MULSI_EXTENDED,
    &MULUI_EXTENDED,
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
    &ASSUME_RANGE,
];

pub(super) fn find(name: &str) -> Option<&'static OpSpec> {
    ALL.iter().copied().find(|s| s.name == name)
}
