//! Pattern rewriting: say *what* to rewrite and into what; the driver does the *how*, fast.
//!
//! It sits on top of `pass`: edits go through its `Editor` (which keeps the use index and the
//! mutation log), and a set of patterns runs as a `Pass`.
//!
//! # What a user writes
//!
//! ```ignore
//! let mut patterns = PatternSet::new();
//!
//! // x + 0  ->  x
//! patterns.on("arith.addi").run(|rw, op| {
//!     let [lhs, rhs] = rw.operands(op)?;                   // `?` is "no match"
//!     if rw.const_int(rhs)? != 0 { return no_match(); }
//!     rw.replace(op, &[lhs])
//! });
//!
//! // x * 2^k  ->  x << k   (a pattern with a name, a benefit, and a cheap pre-filter)
//! patterns
//!     .on("arith.muli")
//!     .named("mul-pow2-to-shl")
//!     .benefit(2)
//!     .filter(|m, op| m.operand_is_const(op, 1))
//!     .run(|rw, op| { /* … rw.create(…) … rw.replace(op, …) */ });
//!
//! let result = apply_patterns_greedily(cx, target, &patterns.freeze(module), None, &GreedyConfig::default())?;
//! ```
//!
//! Or as a pass: `PatternPass::new("canonicalize", patterns)`.
//!
//! # What runs behind it
//!
//! | Cost | How it is avoided | Where |
//! |---|---|---|
//! | trying every pattern on every op | patterns are bucketed by the interned root op name; an op only meets its own bucket (benefit-sorted) | `set.rs` |
//! | revisiting ops | one dedup worklist: a stack plus a bitset, no hashing | `worklist.rs` |
//! | finding ops worth visiting | initial worklist filled by a parallel pass of the patterns' cheap `filter`s | `driver.rs` |
//! | use-def after every edit | the `pass::UseIndex`, built once and kept current by every `Editor` method | `pass/use_index.rs` |
//! | invalidating analyses per edit | each edit logs one small event; the analysis manager applies them in one sweep | `pass/changes.rs` |
//! | allocation | scratch buffers live in the driver and are reused across ops and iterations | `driver.rs` |
//! | half-applied patterns | a pattern that mutates and then says "no match" is caught in debug builds | `driver.rs` |

mod conversion;
mod driver;
mod fold;
mod matchers;
mod pass;
mod pattern;
mod rewriter;
mod set;
mod worklist;

pub use conversion::{
    ConversionResult, ConversionTarget, apply_conversion, apply_patterns_once, report_illegal,
};
pub use driver::{GreedyConfig, GreedyResult, apply_patterns_greedily};
pub use fold::{FoldOutcome, Folder};
pub use matchers::Matchers;
pub use pass::PatternPass;
pub use pattern::{Applied, Outcome, Pattern, PatternBuilder, no_match};
pub use rewriter::{OpMut, OpSpec, Rewriter};
pub use set::{FrozenPatternSet, PatternSet};
