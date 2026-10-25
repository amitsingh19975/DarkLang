use std::fmt;

use dark_lang_common::define_index;

define_index!(AffineExprId {});
define_index!(AffineMapId {});
define_index!(AffineSetId {});

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AffineBinOp {
    Add,
    Mul,
    /// `lhs mod rhs`, result is never negative for a positive `rhs`.
    Mod,
    /// `lhs floordiv rhs`, rounds toward negative infinity.
    FloorDiv,
    /// `lhs ceildiv rhs`, rounds toward positive infinity.
    CeilDiv,
}

impl AffineBinOp {
    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Mul => "*",
            Self::Mod => "mod",
            Self::FloorDiv => "floordiv",
            Self::CeilDiv => "ceildiv",
        }
    }
}

/// Affine expression, hash-consed in the [`AffineStore`](super::AffineStore): equal
/// expressions share an id, so comparing ids compares expressions.
///
/// Built through the store's builders, which simplify and keep expressions canonical
/// (constants on the right, folded). Subtraction and negation are `Add`/`Mul` by `-1`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AffineExpr {
    Const(i64),
    /// `d<pos>`
    Dim(u32),
    /// `s<pos>`
    Symbol(u32),
    Binary {
        op: AffineBinOp,
        lhs: AffineExprId,
        rhs: AffineExprId,
    },
}

/// Why an affine expression, map or set could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AffineError {
    /// `a * b` where neither side is symbolic-or-constant (the result is not affine).
    NonAffineMul,
    /// `floordiv` / `ceildiv` / `mod` by something that is not symbolic-or-constant.
    NonAffineDivisor,
    /// `floordiv` / `ceildiv` / `mod` by a constant that is zero or negative.
    NonPositiveDivisor(i64),
    /// Constant folding overflowed `i64`.
    Overflow,
    /// A map or set mentions `d<pos>` / `s<pos>` beyond its declared arity.
    OutOfRange {
        kind: &'static str,
        pos: u32,
        arity: u32,
    },
    /// A set needs one equality flag per constraint.
    ConstraintFlagMismatch { constraints: usize, flags: usize },
}

impl fmt::Display for AffineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonAffineMul => {
                write!(f, "product of two dimensional expressions is not affine")
            }
            Self::NonAffineDivisor => write!(
                f,
                "divisor must be a constant or a symbolic expression, not dimensional"
            ),
            Self::NonPositiveDivisor(d) => write!(f, "divisor must be positive, got {d}"),
            Self::Overflow => write!(f, "constant folding overflowed a 64-bit integer"),
            Self::OutOfRange { kind, pos, arity } => {
                write!(f, "{kind} #{pos} is out of range, only {arity} declared")
            }
            Self::ConstraintFlagMismatch { constraints, flags } => write!(
                f,
                "{constraints} constraint(s) but {flags} equality flag(s)"
            ),
        }
    }
}

impl std::error::Error for AffineError {}
