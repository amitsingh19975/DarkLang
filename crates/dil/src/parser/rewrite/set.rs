//! Collections of patterns: built by the user, frozen for the driver.

use ahash::AHashMap;
use dark_lang_common::value_store::StringLiteralId;
use smallvec::SmallVec;

use crate::parser::{
    ir::{ids::OpId, module::Module},
    rewrite::{
        matchers::Matchers,
        pattern::{Pattern, PatternBuilder},
    },
};

/// Patterns being collected. Cheap to build, not what the driver reads.
#[derive(Default)]
pub struct PatternSet {
    patterns: Vec<Box<dyn Pattern>>,
}

impl PatternSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Drops the patterns with these names (a pass that keeps some op as it is).
    pub fn without(&mut self, names: &[&str]) {
        self.patterns.retain(|p| !names.contains(&p.name()));
    }

    /// Starts a closure pattern rooted at `op_name`.
    pub fn on(&mut self, op_name: &'static str) -> PatternBuilder<'_> {
        PatternBuilder {
            set: self,
            root: Some(op_name),
            name: op_name,
            benefit: 1,
            filter: None,
        }
    }

    /// Starts a closure pattern tried on every op (use sparingly: it defeats the buckets).
    pub fn on_any(&mut self) -> PatternBuilder<'_> {
        PatternBuilder {
            set: self,
            root: None,
            name: "any",
            benefit: 1,
            filter: None,
        }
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

    /// Keeps only the patterns rooted at one of `names` (a dialect's lowering of just the ops that need it).
    pub fn retain_roots(&mut self, names: &[&str]) {
        self.patterns
            .retain(|p| p.root().is_some_and(|r| names.contains(&r)));
    }

    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// Indexes the patterns for a module (op names are interned per module, so freezing is per
    /// module and cheap: one pass over the patterns). Within a root the best benefit comes first;
    /// equal benefits keep the order they were added in, so the result is deterministic.
    pub fn freeze(self, module: &Module) -> FrozenPatternSet {
        let mut patterns = self.patterns;
        // stable: equal benefits stay in insertion order
        patterns.sort_by_key(|p| std::cmp::Reverse(p.benefit()));
        let mut by_root: AHashMap<StringLiteralId, SmallVec<[u32; 4]>> = AHashMap::new();
        let mut any_root = Vec::new();
        let mut dialect_mask: u64 = 0;
        for (index, pattern) in patterns.iter().enumerate() {
            match pattern.root() {
                Some(name) => {
                    let op_id = crate::parser::ir::dialect::op_id::DialectOpId::from_name(name);
                    let d = op_id.dialect();
                    if d < 64 {
                        dialect_mask |= 1u64 << d;
                    }
                    by_root
                        .entry(module.intern_string(name))
                        .or_default()
                        .push(index as u32);
                }
                None => any_root.push(index as u32),
            }
        }
        FrozenPatternSet {
            patterns,
            by_root,
            any_root,
            dialect_mask,
        }
    }
}

/// What the driver reads: patterns bucketed by the interned name of their root op, pre-filtered by
/// a 64-bit `DialectOpId::dialect()` bitmask so ops of unrelated dialects skip the hash table in 1 cycle.
pub struct FrozenPatternSet {
    patterns: Vec<Box<dyn Pattern>>,
    by_root: AHashMap<StringLiteralId, SmallVec<[u32; 4]>>,
    /// Patterns with no root: tried after the rooted ones, on every op.
    any_root: Vec<u32>,
    /// Bit `d` is set iff at least one rooted pattern matches `DialectOpId::dialect() == d` (`d < 64`).
    dialect_mask: u64,
}

impl FrozenPatternSet {
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    pub fn len(&self) -> usize {
        self.patterns.len()
    }

    /// The patterns to try on `op`, in order: its bucket, then the unrooted ones.
    #[inline]
    pub fn for_op<'a>(
        &'a self,
        module: &Module,
        op: OpId,
    ) -> impl Iterator<Item = &'a dyn Pattern> + 'a {
        let o = module.op(op);
        let d = o.op_id.dialect();
        let rooted: &[u32] = if d < 64 && (self.dialect_mask & (1u64 << d)) == 0 {
            &[]
        } else {
            self.by_root.get(&o.name).map_or(&[], |b| b.as_slice())
        };
        rooted
            .iter()
            .chain(&self.any_root)
            .map(|&i| self.patterns[i as usize].as_ref())
    }

    /// Whether any pattern's `filter` accepts `op` (the parallel seeding uses this).
    #[inline]
    pub fn may_match(&self, m: &Matchers<'_>, op: OpId) -> bool {
        if self.any_root.is_empty() {
            let d = m.module.op(op).op_id.dialect();
            if d < 64 && (self.dialect_mask & (1u64 << d)) == 0 {
                return false;
            }
        }
        self.for_op(m.module, op).any(|p| p.filter(m, op))
    }

    /// Whether any pattern is rooted at an op named `name`.
    pub fn has_root(&self, module: &Module, name: &str) -> bool {
        self.by_root.contains_key(&module.intern_string(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::prelude::*;

    #[test]
    fn an_op_meets_its_bucket_best_benefit_first_then_the_unrooted() {
        let mut set = PatternSet::new();
        set.on("arith.addi").named("low").run(|_, _| None);
        set.on("arith.addi")
            .named("high")
            .benefit(5)
            .run(|_, _| None);
        set.on("arith.addi").named("also-low").run(|_, _| None);
        set.on("arith.muli").named("other").run(|_, _| None);
        set.on_any().named("everywhere").run(|_, _| None);

        let mut b = Builder::new();
        let i32 = b.i32();
        let mut ops = None;
        b.func("f").arg("a", i32).define(|b, a| {
            let sum = b.addi(a[0], a[0]);
            let product = b.muli(a[0], a[0]);
            ops = Some((sum, product));
        });
        let built = b.finish().expect("builds");
        let frozen = set.freeze(&built.module);
        let op_of = |v: Value| match built.module.value(v.id).def {
            crate::parser::ir::value::ValueDef::OpResult { op } => op,
            _ => unreachable!(),
        };
        let (sum, product) = ops.unwrap();

        let names: Vec<_> = frozen
            .for_op(&built.module, op_of(sum))
            .map(|p| p.name())
            .collect();
        assert_eq!(names, ["high", "low", "also-low", "everywhere"]);
        let names: Vec<_> = frozen
            .for_op(&built.module, op_of(product))
            .map(|p| p.name())
            .collect();
        assert_eq!(names, ["other", "everywhere"]);
        assert!(
            frozen.has_root(&built.module, "arith.addi")
                && !frozen.has_root(&built.module, "arith.subi")
        );
        assert_eq!(frozen.len(), 5);
    }
}
