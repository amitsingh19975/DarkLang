//! `egraph`: equality saturation on the integer arithmetic of a block (experimental, not in any pipeline).
//!
//! The canonicalizer of `arith` (`algebra.rs`) rewrites one way: it replaces `x * 1` with `x`, and what it
//! replaced is gone. This pass keeps every form it finds in one structure, an e-graph, and picks the cheapest
//! at the end, so a rewrite that only pays off after another one is not lost. See [`graph`] for the data,
//! [`rules`] for what is known, and [`extract`] for the choice.

pub mod cost;
pub mod extract;
pub mod graph;
mod float;
mod hoist;
mod pass;
pub mod rules;
mod sites;

pub use float::FloatEGraphPass;
pub use hoist::HoistPass;
pub use pass::EGraphPass;

#[cfg(test)]
mod bench;
#[cfg(test)]
mod float_tests;
#[cfg(test)]
mod pass_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod wide_tests;
