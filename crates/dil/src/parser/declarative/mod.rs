//! Declarative op descriptions.
//!
//! A dialect can describe an op once, as an [`OpSpec`](spec::OpSpec) — its operands, results, type
//! constraints and a format string — instead of writing a parser, a converter and a printer by
//! hand. The three are driven by the same description, so they agree by construction.
//!
//! ```text
//! static ADDI: OpSpec = OpSpec {
//!     name: "arith.addi",
//!     operands: &[OperandSpec { name: "operands", arity: Arity::Exactly(2),
//!                               constraint: Constraint::IntLike, ty: TypeRule::Free }],
//!     results: &[ResultSpec { name: "result", ty: TypeRule::Same("operands"), constraint: Constraint::Any }],
//!     format: "$operands attr-dict : type($operands)",
//!     flags: OpFlags::PURE, hidden: &[], type_attrs: &[],
//! };
//! ```
//!
//! The dialect implements [`Declarative`](spec::Declarative) and calls [`parse`], [`convert`] and
//! [`dump`] from its `parse_op`, `convert_op` and `dump` for the names it has a spec for. Anything
//! the format language cannot say stays hand written next to it.

pub mod engine;
pub mod format;
pub mod shape;
pub mod spec;

pub use engine::{convert, dump, dump_item, parse};
pub use spec::{
    Arity, Constraint, Declarative, OpSpec, OperandSpec, ResultSpec, TypeAttrSpec, TypeRule,
};
