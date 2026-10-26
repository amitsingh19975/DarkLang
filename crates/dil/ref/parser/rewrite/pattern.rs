//! Patterns: a trait for the general case, a builder for the usual one.

use crate::parser::{
    ir::{ids::OpId, module::Module},
    rewrite::{rewriter::Rewriter, set::PatternSet},
};

/// What applying a pattern did. `Err`-like control flow: `?` on a `Matchers` helper returns
/// `NoMatch` early, so a pattern reads as a list of conditions followed by the rewrite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applied {
    /// The pattern did not apply. It must not have changed anything.
    NoMatch,
    /// It rewrote the IR.
    Done,
}

/// What a closure pattern returns: `Some(())` when it rewrote, `None` for "no match". Being an
/// `Option`, `?` works on every matcher helper, so a pattern reads as a list of conditions and then
/// the rewrite.
pub type Outcome = Option<()>;

/// `return no_match();`
#[inline]
pub fn no_match() -> Outcome {
    None
}

/// A rewrite rooted at one kind of op (or at any op).
///
/// The contract that makes the driver fast and simple: **decide before you mutate.** `apply` looks
/// with `rw.module()` / the matcher helpers, and only once it knows it applies calls an edit
/// method. A pattern that edits and then returns `NoMatch` would leave the driver unable to tell
/// that the IR changed; debug builds assert on it (the mutation log grew).
pub trait Pattern: Send + Sync + 'static {
    /// For `--print-patterns`, statistics (`cx.stat(name, 1)` on every application) and traces.
    fn name(&self) -> &'static str;

    /// The op name this pattern is rooted at (`"arith.addi"`), or `None` to be tried on every op.
    /// Rooted patterns are bucketed, so a module with a million ops and ten patterns does not do
    /// ten million attempts.
    fn root(&self) -> Option<&'static str>;

    /// Higher is tried first among patterns with the same root. A pattern that removes the op
    /// outright beats one that rewrites it into something else.
    fn benefit(&self) -> u16 {
        1
    }

    /// A cheap read-only test of "could this apply?", run in parallel when the driver builds its
    /// initial worklist, and again before `apply`. Must be pure. Default: yes.
    fn filter(&self, _module: &Module, _op: OpId) -> bool {
        true
    }

    fn apply(&self, rw: &mut Rewriter<'_, '_>, op: OpId) -> Applied;
}

/// `patterns.on("arith.addi")…run(closure)`.
#[must_use = "a pattern is added only when `run` is called"]
pub struct PatternBuilder<'s> {
    pub(crate) set: &'s mut PatternSet,
    pub(crate) root: Option<&'static str>,
    pub(crate) name: &'static str,
    pub(crate) benefit: u16,
    pub(crate) filter: Option<Box<dyn Fn(&Module, OpId) -> bool + Send + Sync>>,
}

impl PatternBuilder<'_> {
    pub fn named(mut self, name: &'static str) -> Self {
        self.name = name;
        self
    }

    pub fn benefit(mut self, benefit: u16) -> Self {
        self.benefit = benefit;
        self
    }

    /// A cheap pure pre-filter (see [`Pattern::filter`]).
    pub fn filter(mut self, f: impl Fn(&Module, OpId) -> bool + Send + Sync + 'static) -> Self {
        self.filter = Some(Box::new(f));
        self
    }

    /// Adds the pattern.
    pub fn run(self, _apply: impl Fn(&mut Rewriter<'_, '_>, OpId) -> Outcome + Send + Sync + 'static) {
        todo!("box a FnPattern {{ root, name, benefit, filter, apply }} and push it into self.set")
    }
}
