use ahash::AHashMap;

use crate::parser::{ir::ids::OpId, op_flags::OpFlags};

use super::Rewriter;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RewriteResult {
    NoMatch,
    Changed,
}

/// A pattern emitted a diagnostic and rewriting cannot continue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RewriteFailure;

pub type RewriteOutcome = Result<RewriteResult, RewriteFailure>;

#[derive(Debug, Clone, Copy)]
pub enum PatternRoot {
    Exact(&'static str),
    Prefix(&'static str),
    Flag(OpFlags),
    Any,
}

pub trait RewritePattern: Send + Sync + 'static {
    fn root(&self) -> PatternRoot;

    fn benefit(&self) -> u16 {
        1
    }

    fn match_and_rewrite(&self, op: OpId, rewriter: &mut Rewriter<'_>) -> RewriteOutcome;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Probe(PatternRoot, u16);

    impl RewritePattern for Probe {
        fn root(&self) -> PatternRoot {
            self.0
        }

        fn benefit(&self) -> u16 {
            self.1
        }

        fn match_and_rewrite(&self, _op: OpId, _rewriter: &mut Rewriter<'_>) -> RewriteOutcome {
            Ok(RewriteResult::NoMatch)
        }
    }

    #[test]
    fn gathers_matching_patterns_by_benefit() {
        let mut patterns = PatternSet::new();
        patterns.add(Probe(PatternRoot::Exact("arith.addi"), 1));
        patterns.add(Probe(PatternRoot::Prefix("arith."), 9));
        patterns.add(Probe(PatternRoot::Any, 5));
        patterns.add(Probe(PatternRoot::Exact("ctrl.ret"), 100));

        let benefits: Vec<_> = patterns
            .candidates("arith.addi", OpFlags::empty())
            .into_iter()
            .map(RewritePattern::benefit)
            .collect();
        assert_eq!(benefits, vec![9, 5, 1]);
    }
}

#[derive(Default)]
pub struct PatternSet {
    exact: AHashMap<&'static str, Vec<Box<dyn RewritePattern>>>,
    prefix: Vec<(&'static str, Box<dyn RewritePattern>)>,
    flagged: Vec<(OpFlags, Box<dyn RewritePattern>)>,
    any: Vec<Box<dyn RewritePattern>>,
}

impl PatternSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Gather patterns from the dialect registry attached to this module.
    pub fn from_module(
        module: &crate::parser::ir::module::Module,
        ctx: &crate::parser::ir::context::Context,
    ) -> Self {
        let mut patterns = Self::new();
        module
            .local_dialects
            .populate_rewrite_patterns(&mut patterns, ctx);
        patterns
    }

    pub fn add(&mut self, pattern: impl RewritePattern) -> &mut Self {
        self.add_boxed(Box::new(pattern));
        self
    }

    pub fn add_boxed(&mut self, pattern: Box<dyn RewritePattern>) {
        match pattern.root() {
            PatternRoot::Exact(name) => self.exact.entry(name).or_default().push(pattern),
            PatternRoot::Prefix(prefix) => self.prefix.push((prefix, pattern)),
            PatternRoot::Flag(flags) => self.flagged.push((flags, pattern)),
            PatternRoot::Any => self.any.push(pattern),
        }
    }

    /// Gather the patterns that could match `(name, flags)` into `out`, ordered
    /// by descending benefit.
    ///
    /// `out` is cleared first and reused across calls, so the greedy driver
    /// keeps one allocation for its whole run instead of one per operation.
    pub fn collect_candidates<'a>(
        &'a self,
        name: &str,
        flags: OpFlags,
        out: &mut Vec<&'a dyn RewritePattern>,
    ) {
        out.clear();
        if let Some(patterns) = self.exact.get(name) {
            out.extend(patterns.iter().map(Box::as_ref));
        }
        out.extend(
            self.prefix
                .iter()
                .filter(|(prefix, _)| name.starts_with(prefix))
                .map(|(_, pattern)| pattern.as_ref()),
        );
        out.extend(
            self.flagged
                .iter()
                .filter(|(required, _)| flags.contains(*required))
                .map(|(_, pattern)| pattern.as_ref()),
        );
        out.extend(self.any.iter().map(Box::as_ref));
        out.sort_by_key(|pattern| std::cmp::Reverse(pattern.benefit()));
    }

    pub fn candidates(&self, name: &str, flags: OpFlags) -> Vec<&dyn RewritePattern> {
        let mut candidates = Vec::new();
        self.collect_candidates(name, flags, &mut candidates);
        candidates
    }

    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
            && self.prefix.is_empty()
            && self.flagged.is_empty()
            && self.any.is_empty()
    }
}
