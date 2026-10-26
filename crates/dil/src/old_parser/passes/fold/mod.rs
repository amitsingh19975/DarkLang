//! Shared infrastructure for dialect-level constant folding.
//!
//! The folding driver resolves operands and result types, then delegates the
//! operation-specific decision to [`basic::DialectFold`]. Constants use a
//! dialect-independent representation from [`const_value`]; arithmetic and
//! floating-point policy are implemented in [`const_eval`] and
//! [`float_policy`] respectively. Keeping those pieces here gives every
//! dialect the same overflow, rounding, and materialization behavior.

pub mod basic;
pub mod const_eval;
pub mod const_value;
pub mod float_policy;
