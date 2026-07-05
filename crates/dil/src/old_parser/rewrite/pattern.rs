//! Rewrite patterns + the root-indexed set that dispatches them.
//!
//! A pattern is a fused match-and-rewrite (MLIR learned that splitting the two
//! duplicates the structural walk). It roots at ops selected by a [`PatternRoot`]
//! — reusing the op-name / prefix / flag vocabulary the rest of the IR already
//! speaks — and mutates only through a [`Rewriter`](super::rewriter::Rewriter),
//! never the module directly, so analyses and the worklist stay coherent.
//!
//! Patterns are owned as `Box<dyn RewritePattern>` in a [`PatternSet`], so they
//! may carry state. Dialects register theirs through the (future) `IrDialect`
//! hooks; lowering passes assemble a set for a specific target.

use crate::parser::{ir::ids::OpId, op::OpFlags};

use super::rewriter::Rewriter;

/// What kind of op a pattern triggers on.
pub enum PatternRoot {
    /// Exact op name, e.g. `"scf.if"`.
    Exact(&'static str),
    /// Op-name prefix, e.g. `"scf."` — same idea as `MatchRule::Prefix`.
    Prefix(&'static str),
    /// Any op carrying (all of) these flags, e.g. `IS_TERMINATOR`.
    Flag(OpFlags),
    /// Every op (fold/canonicalize catch-alls). Tried last.
    Any,
}

/// Outcome of attempting a pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatternResult {
    /// Matched and rewrote — the driver re-examines affected ops.
    Changed,
    /// Did not apply; the pattern left the IR untouched.
    NoMatch,
}

/// A single match-and-rewrite rule.
pub trait RewritePattern: 'static {
    /// Which ops this pattern roots at — used for dispatch indexing.
    fn root(&self) -> PatternRoot;

    /// Tie-break when several patterns match the same op; higher tried first.
    fn benefit(&self) -> u16 {
        1
    }

    /// Inspect `op` (by id, read through `rw`) and rewrite if applicable. Must
    /// not mutate before it commits to matching — a `NoMatch` return must leave
    /// the IR exactly as it was, so the driver can try the next candidate.
    fn match_and_rewrite(&self, op: OpId, rw: &mut Rewriter) -> PatternResult;
}

/// Patterns indexed by their [`PatternRoot`] for O(1)-ish candidate gathering.
/// Build once per driver run, then query per op.
#[derive(Default)]
pub struct PatternSet {
    exact: ahash::AHashMap<&'static str, Vec<Box<dyn RewritePattern>>>,
    prefix: Vec<(&'static str, Box<dyn RewritePattern>)>,
    flagged: Vec<(OpFlags, Box<dyn RewritePattern>)>,
    any: Vec<Box<dyn RewritePattern>>,
}

impl PatternSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a pattern, bucketed by its declared root.
    pub fn add(&mut self, pattern: Box<dyn RewritePattern>) {
        match pattern.root() {
            PatternRoot::Exact(name) => self.exact.entry(name).or_default().push(pattern),
            PatternRoot::Prefix(p) => self.prefix.push((p, pattern)),
            PatternRoot::Flag(f) => self.flagged.push((f, pattern)),
            PatternRoot::Any => self.any.push(pattern),
        }
    }

    /// Candidate patterns for an op `name`/`flags`, ordered by `benefit` desc.
    /// Borrows: callers apply each until one returns `Changed`.
    pub fn candidates(&self, name: &str, flags: OpFlags) -> Vec<&dyn RewritePattern> {
        let mut out: Vec<&dyn RewritePattern> = Vec::new();
        if let Some(v) = self.exact.get(name) {
            out.extend(v.iter().map(|b| b.as_ref()));
        }
        for (p, pat) in &self.prefix {
            if name.starts_with(p) {
                out.push(pat.as_ref());
            }
        }
        for (f, pat) in &self.flagged {
            if flags.contains(*f) {
                out.push(pat.as_ref());
            }
        }
        out.extend(self.any.iter().map(|b| b.as_ref()));
        out.sort_by(|a, b| b.benefit().cmp(&a.benefit()));
        out
    }

    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
            && self.prefix.is_empty()
            && self.flagged.is_empty()
            && self.any.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::ir::ids::OpId;
    use crate::parser::rewrite::rewriter::Rewriter;

    /// Minimal pattern that only records its root/benefit — never rewrites.
    struct Probe {
        root: PatternRoot,
        benefit: u16,
    }

    impl RewritePattern for Probe {
        fn root(&self) -> PatternRoot {
            match self.root {
                PatternRoot::Exact(s) => PatternRoot::Exact(s),
                PatternRoot::Prefix(s) => PatternRoot::Prefix(s),
                PatternRoot::Flag(f) => PatternRoot::Flag(f),
                PatternRoot::Any => PatternRoot::Any,
            }
        }
        fn benefit(&self) -> u16 {
            self.benefit
        }
        fn match_and_rewrite(&self, _op: OpId, _rw: &mut Rewriter) -> PatternResult {
            PatternResult::NoMatch
        }
    }

    #[test]
    fn candidates_gathered_and_sorted_by_benefit() {
        let mut set = PatternSet::new();
        set.add(Box::new(Probe {
            root: PatternRoot::Exact("arith.addi"),
            benefit: 1,
        }));
        set.add(Box::new(Probe {
            root: PatternRoot::Prefix("arith."),
            benefit: 9,
        }));
        set.add(Box::new(Probe {
            root: PatternRoot::Any,
            benefit: 5,
        }));
        // Non-matching exact root — must not show up.
        set.add(Box::new(Probe {
            root: PatternRoot::Exact("scf.if"),
            benefit: 100,
        }));

        let cands = set.candidates("arith.addi", OpFlags::empty());
        let benefits: Vec<u16> = cands.iter().map(|p| p.benefit()).collect();
        // exact(1) + prefix(9) + any(5) match; scf.if(100) excluded; sorted desc.
        assert_eq!(benefits, vec![9, 5, 1]);
    }

    #[test]
    fn flag_root_matches_on_flag() {
        let mut set = PatternSet::new();
        set.add(Box::new(Probe {
            root: PatternRoot::Flag(OpFlags::IS_TERMINATOR),
            benefit: 1,
        }));
        assert_eq!(set.candidates("ctrl.ret", OpFlags::empty()).len(), 0);
        assert_eq!(
            set.candidates("ctrl.ret", OpFlags::IS_TERMINATOR).len(),
            1
        );
    }
}
