//! Folding as part of the driver: before any pattern, ask whether the op can fold.
//!
//! Folding runs first because it is the cheapest rewrite there is and removes ops the patterns
//! would otherwise have to match through. This is the seam for the constant-folding design; a
//! module-wide `Folder` dispatches on the op (or on its dialect).

use crate::parser::{
    ir::ids::{AttrId, OpId, TypeId, ValueId},
    rewrite::{matchers::Matchers, rewriter::OpSpec},
};

pub enum FoldOutcome {
    /// Cannot fold.
    None,
    /// The results are these existing values (`x + 0` -> `x`), one per result.
    Values(Vec<ValueId>),
    /// The results are these constants, one `(value, type)` per result; the driver makes each with
    /// [`Folder::materialize`] next to the op.
    Constants(Vec<(AttrId, TypeId)>),
}

pub trait Folder: Send + Sync {
    /// A cheap, pure test for "might `fold` do something with `op`?", run on every op when the
    /// driver seeds its worklist (in parallel for big modules): an op it rejects is not looked at
    /// again unless a rewrite touches it. May say yes too often, never no when `fold` would
    /// succeed. The default is yes.
    fn may_fold(&self, _m: &Matchers<'_>, _op: OpId) -> bool {
        true
    }

    /// Whether `op` folds, looking only at the IR.
    fn fold(&self, m: &Matchers<'_>, op: OpId) -> FoldOutcome;

    /// The op that makes the constant `value` of type `ty` (`arith.constant`). The default cannot,
    /// which makes `Constants` outcomes not fold.
    fn materialize(&self, _value: AttrId, _ty: TypeId) -> Option<OpSpec> {
        None
    }
}
