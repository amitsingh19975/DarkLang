//! The `arith` op set — one enum per syntactic *shape*, plus name parsing and
//! per-op flags. Concrete opcodes (`addi` vs `addf`) collapse into a shape here;
//! the exact numeric type is recovered in CST→IR from the type signature.

use crate::parser::op_flags::OpFlags;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArithOp {
    /// `%a, %b : !T` — binary arithmetic / bitwise.
    Binary,
    /// `%a : !T` — unary (negate).
    Unary,
    /// `%cond, %a, %b : !T`.
    Select,
    /// `<pred>, %a, %b : !T` — comparison (leading predicate keyword).
    Cmp,
    /// `<literal> : !T` — a constant.
    Const,
    /// `%a : !src to !dst` — a numeric cast.
    Cast,
}

impl ArithOp {
    /// Classify a full op name (`arith.addi`) → its shape, or `None` if `arith`
    /// doesn't own it.
    pub fn parse(name: &str) -> Option<Self> {
        let op = name.strip_prefix("arith.")?;
        Some(match op {
            "add" | "addi" | "addf" | "sub" | "subi" | "subf" | "mul" | "muli" | "mulf" | "div"
            | "divi" | "divsi" | "divui" | "divf" | "rem" | "remsi" | "remui" | "remf" | "and"
            | "andi" | "or" | "ori" | "xor" | "xori" | "shl" | "shli" | "shr" | "shrsi"
            | "shrui" | "max" | "min" => Self::Binary,

            "neg" | "negf" => Self::Unary,
            "select" => Self::Select,
            "cmp" | "cmpi" | "cmpf" => Self::Cmp,
            "const" | "constant" => Self::Const,

            "extsi" | "extui" | "extf" | "trunci" | "truncf" | "sitofp" | "uitofp" | "fptosi"
            | "fptoui" | "bitcast" | "index_cast" => Self::Cast,

            _ => return None,
        })
    }

    /// Structural hints. Every arith op is pure; the symmetric ones commute.
    pub fn flags(self, name: &str) -> OpFlags {
        let mut f = OpFlags::PURE;
        if matches!(self, Self::Const) {
            f |= OpFlags::IS_CONST;
        }

        if matches!(self, Self::Binary) && is_commutative(name) {
            f |= OpFlags::COMMUTATIVE;
        }
        f
    }
}

fn is_commutative(name: &str) -> bool {
    matches!(
        name.strip_prefix("arith."),
        Some(
            "add"
                | "addi"
                | "addf"
                | "mul"
                | "muli"
                | "mulf"
                | "and"
                | "andi"
                | "or"
                | "ori"
                | "xor"
                | "xori"
                | "max"
                | "min"
        )
    )
}

/// Op names `arith` exposes — the candidate list for "did you mean?".
pub const VALID_OPS: &[&str] = &[
    "arith.add",
    "arith.sub",
    "arith.mul",
    "arith.div",
    "arith.rem",
    "arith.and",
    "arith.or",
    "arith.xor",
    "arith.shl",
    "arith.shr",
    "arith.neg",
    "arith.select",
    "arith.cmp",
    "arith.const",
    "arith.extsi",
    "arith.trunci",
    "arith.sitofp",
    "arith.bitcast",
];
