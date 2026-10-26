//! Folding as part of the driver: before any pattern, ask the op's dialect whether it can fold.
//!
//! This is the seam for the constant-folding design (`fold` / `constant_value` /
//! `materialize_constant`, name-free dispatch). Folding runs first because it is the cheapest
//! rewrite there is and removes ops the patterns would otherwise have to match through.

use crate::parser::ir::{ids::{OpId, ValueId}, module::Module};

pub enum FoldOutcome {
    /// Cannot fold.
    None,
    /// The results are these existing values (`x + 0` -> `x`).
    Values(Vec<ValueId>),
    /// The results are these constants; the driver materializes them next to the op.
    Constants(Vec<crate::parser::ir::ids::AttrId>),
}

/// Implemented by dialects (or by one module-wide adapter that dispatches on the op's dialect id).
pub trait Folder: Send + Sync {
    fn fold(&self, module: &Module, op: OpId) -> FoldOutcome;
}
