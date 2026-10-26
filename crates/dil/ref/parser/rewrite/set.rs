//! Collections of patterns: built by the user, frozen for the driver.

use ahash::AHashMap;
use smallvec::SmallVec;

use crate::parser::{
    ir::{ids::OpId, module::Module},
    rewrite::pattern::{Pattern, PatternBuilder},
};
use dark_lang_common::value_store::StringLiteralId;

/// Patterns being collected. Cheap to build, not what the driver reads.
#[derive(Default)]
pub struct PatternSet {
    patterns: Vec<Box<dyn Pattern>>,
}

impl PatternSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Starts a closure pattern rooted at `op_name`.
    pub fn on(&mut self, op_name: &'static str) -> PatternBuilder<'_> {
        PatternBuilder { set: self, root: Some(op_name), name: op_name, benefit: 1, filter: None }
    }

    /// Starts a closure pattern tried on every op (use sparingly: it defeats the buckets).
    pub fn on_any(&mut self) -> PatternBuilder<'_> {
        PatternBuilder { set: self, root: None, name: "any", benefit: 1, filter: None }
    }

    pub fn add(&mut self, pattern: impl Pattern) -> &mut Self {
        self.patterns.push(Box::new(pattern));
        self
    }

    /// Merges another set (a dialect's canonicalization patterns into the module's).
    pub fn extend(&mut self, other: PatternSet) -> &mut Self {
        self.patterns.extend(other.patterns);
        self
    }

    /// Indexes the patterns for a module (op names are interned per module, so freezing is per
    /// module and cheap: one pass over the patterns).
    pub fn freeze(self, _module: &Module) -> FrozenPatternSet {
        todo!("sort by benefit desc then insertion order (deterministic); bucket by interned root name")
    }
}

/// What the driver reads: patterns bucketed by the interned name of their root op.
pub struct FrozenPatternSet {
    patterns: Vec<Box<dyn Pattern>>,
    /// Interned op name -> indices into `patterns`, best benefit first. Matching an op is one
    /// integer-keyed lookup, no string compare.
    by_root: AHashMap<StringLiteralId, SmallVec<[u32; 4]>>,
    /// Patterns with no root: tried after the rooted ones, on every op.
    any_root: Vec<u32>,
}

impl FrozenPatternSet {
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// The patterns to try on `op`, in order: its bucket, then the unrooted ones.
    pub fn for_op<'a>(&'a self, _module: &Module, _op: OpId) -> impl Iterator<Item = &'a dyn Pattern> + 'a {
        let _ = (&self.by_root, &self.any_root);
        std::iter::empty()
    }

    /// Whether any pattern's `filter` accepts `op` (the parallel initial worklist uses this).
    pub fn may_match(&self, _module: &Module, _op: OpId) -> bool {
        todo!()
    }

    /// Whether any pattern is rooted at `name` (lets the driver skip whole kinds of op).
    pub fn has_root(&self, _name: StringLiteralId) -> bool {
        todo!()
    }
}
