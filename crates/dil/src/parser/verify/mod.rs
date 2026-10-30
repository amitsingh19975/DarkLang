//! Verification: what a pipeline checks, in the order it checks it.
//!
//! ```text
//! structural  ->  types  ->  target selection  ->  constant folding  ->  dialects
//!   (core)       (every op)     (target.if)            (arith)           (every dialect)
//! ```
//!
//! - [`StructuralVerifyPass`] checks what holds of any IR, whatever dialects are in it: blocks end
//!   in a terminator, branches pass what their target takes, a value is visible where it is used,
//!   symbols resolve. Everything after it may assume that.
//! - [`TypeVerifyPass`] checks the types: every value has one, an op's operands and results are what
//!   its description says, a `func.return` returns what the function declares. Types are written,
//!   never inferred, so this is all there is to know about them, and the passes after it may rely
//!   on it.
//! - The passes in between turn what is known at compile time into constants and remove the
//!   branches that cannot be taken (see `crate::parser::passes`).
//! - [`DialectVerifyPass`] runs last, on what is left, and asks every dialect to check its own
//!   ops. That is the place for checks that depend on the target (assembly against the
//!   architecture it is for), and it means a branch for another target, already removed, is never
//!   held against the module.
//!
//! A dialect takes part by implementing [`DialectVerify`] and returning itself from
//! `IrDialect::as_verifier`, or by implementing `IrConverter::check`, which the dialect pass runs
//! too, so what is checked when a file is converted is checked again on IR built some other way.

mod dialect;
mod structural;
mod types;

pub use dialect::{
    DialectVerify, DialectVerifyPass, Severity, VerifyCx, VerifyOptions, report, report_diag,
    report_rich, with_detail,
};
pub use structural::StructuralVerifyPass;
pub use types::{
    Exact, Finding, Need, TypeEnv, TypeVerify, TypeVerifyPass, bool_like, check_return,
    check_return_with, declared_returns, declared_returns_with, op_findings, type_string,
};
