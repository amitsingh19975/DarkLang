//! Floating-point semantics attached to foldable operations.
//!
//! The policy records rounding, fast-math assumptions, and exception behavior
//! independently of any one dialect. Constant evaluation uses the rounding and
//! exception fields directly. Dialect hooks consult fast-math flags before
//! applying identities that are not valid for every IEEE value.

use rug::float::Round;

use crate::parser::ir::{context::Context, ids::AttrId, module::Module};

/// Rounding mode used by a floating-point operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum RoundMode {
    /// Round to the nearest representable value, choosing an even trailing bit
    /// when the exact result lies halfway between two values.
    #[default]
    Nearest,
    /// Round toward zero.
    Zero,
    /// Round toward positive infinity.
    Up,
    /// Round toward negative infinity.
    Down,
    /// Round to nearest, choosing the value away from zero on a tie.
    ///
    /// MPFR has no matching mode. Constant evaluation currently declines
    /// operations using this policy rather than silently using another mode.
    NearestAway,
}

impl RoundMode {
    /// Returns the closest MPFR rounding mode.
    ///
    /// [`RoundMode::NearestAway`] maps to nearest-even for callers that have
    /// already handled or rejected it.
    pub fn mpfr_round(self) -> Round {
        match self {
            RoundMode::Nearest | RoundMode::NearestAway => Round::Nearest,
            RoundMode::Zero => Round::Zero,
            RoundMode::Up => Round::Up,
            RoundMode::Down => Round::Down,
        }
    }

    /// Parses an attribute spelling used by supported IR dialects.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "rne" | "nearest" => RoundMode::Nearest,
            "rtz" | "zero" => RoundMode::Zero,
            "rtp" | "up" => RoundMode::Up,
            "rtn" | "down" => RoundMode::Down,
            "rna" | "nearest_away" => RoundMode::NearestAway,
            _ => return None,
        })
    }
}

bitflags::bitflags! {
    /// Assumptions that permit transformations outside strict IEEE semantics.
    ///
    /// These flags control algebraic rewrites; they do not change the result of
    /// evaluating an operation whose operands are all constants.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
    pub struct FastMath: u8 {
        /// Assume no NaN operands/results (enables `x - x → 0`).
        const NNAN     = 1 << 0;
        /// Assume no infinities.
        const NINF     = 1 << 1;
        /// Ignore the sign of zero (enables `x + 0 → x`).
        const NSZ      = 1 << 2;
        /// Allow reciprocal (`x / c → x * (1/c)`).
        const ARCP     = 1 << 3;
        /// Allow FMA contraction.
        const CONTRACT = 1 << 4;
        /// Allow approximate library functions.
        const AFN      = 1 << 5;
        /// Allow reassociation.
        const REASSOC  = 1 << 6;
        /// All of the above.
        const FAST     = 0x7F;
    }
}

impl FastMath {
    /// Parses a `|`-separated flag list such as `"nnan|ninf|nsz"`.
    ///
    /// Empty input is accepted as an empty flag set. An unknown token rejects
    /// the complete list.
    pub fn parse(s: &str) -> Option<Self> {
        let mut flags = FastMath::empty();
        for token in s.split('|').map(str::trim).filter(|t| !t.is_empty()) {
            flags |= match token {
                "fast" => FastMath::FAST,
                "nnan" => FastMath::NNAN,
                "ninf" => FastMath::NINF,
                "nsz" => FastMath::NSZ,
                "arcp" => FastMath::ARCP,
                "contract" => FastMath::CONTRACT,
                "afn" => FastMath::AFN,
                "reassoc" => FastMath::REASSOC,
                _ => return None,
            };
        }
        Some(flags)
    }
}

/// Visibility of floating-point exceptions produced by an operation.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ExceptionBehavior {
    /// Exceptions are not observable and constant folding is unrestricted.
    #[default]
    Ignore,
    /// The operation may trap, but does not require precise exception behavior.
    MayTrap,
    /// Exceptions are observable and must occur at runtime.
    Strict,
}

impl ExceptionBehavior {
    /// Parses an exception-behavior attribute value.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "ignore" => ExceptionBehavior::Ignore,
            "maytrap" => ExceptionBehavior::MayTrap,
            "strict" => ExceptionBehavior::Strict,
            _ => return None,
        })
    }

    /// Returns whether constant evaluation may replace the operation.
    pub fn allows_fold(self) -> bool {
        !matches!(self, ExceptionBehavior::Strict)
    }
}

/// Complete floating-point policy for an operation.
///
/// The default is nearest-even rounding, no fast-math assumptions, and ignored
/// exceptions.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct FloatPolicy {
    /// Rounding mode used for the arithmetic result.
    pub round: RoundMode,
    /// Assumptions available to algebraic folding rules.
    pub fast: FastMath,
    /// Whether evaluation must preserve runtime exceptions.
    pub except: ExceptionBehavior,
}

impl FloatPolicy {
    /// Reads a policy from an operation attribute dictionary.
    ///
    /// Recognized keys are
    /// `round = "rtz"`, `fastmath = "nnan|ninf"`, `exception = "strict"`.
    /// Missing keys use their default values. Attribute extraction is not yet
    /// wired to the IR dictionary representation, so this currently returns the
    /// default policy.
    pub fn from_attrs(_attrs: AttrId, _ctx: &Context, _module: &Module) -> Self {
        FloatPolicy::default()
    }
}
