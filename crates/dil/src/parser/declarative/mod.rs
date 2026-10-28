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
pub use spec::{Arity, Constraint, Declarative, OpSpec, OperandSpec, ResultSpec, TypeAttrSpec, TypeRule};

/// Makes a dialect whose ops are all described by specs (`$find` looks one up by name) parse,
/// convert and answer `Declarative::spec` from them. The dialect still lists the ops, gives their
/// flags (`spec.flags`) and prints them (`dump_item`) in its `IrDialect` impl.
macro_rules! declarative_dialect {
    ($dialect:ty, $find:path) => {
        impl $crate::parser::declarative::Declarative for $dialect {
            fn spec(&self, name: &str) -> Option<&'static $crate::parser::declarative::OpSpec> {
                $find(name)
            }
        }

        impl $crate::parser::cst::dialect::IrCstParser for $dialect {
            fn parse_op(
                &self,
                p: &mut $crate::parser::cst::parser::Parser,
                name: &str,
            ) -> $crate::parser::cst::dialect::CstParserResult {
                match $find(name) {
                    Some(spec) => $crate::parser::declarative::parse(p, spec),
                    None => $crate::parser::cst::dialect::CstParserResult::Skip,
                }
            }
        }

        impl $crate::parser::convert::dialect::IrConverter for $dialect {
            fn convert_op(
                &self,
                cx: &mut $crate::parser::convert::dialect::OpConv<'_, '_>,
                name: &str,
            ) -> $crate::parser::convert::dialect::ConvertResult {
                match $find(name) {
                    Some(spec) => {
                        $crate::parser::declarative::convert(cx, spec);
                        $crate::parser::convert::dialect::ConvertResult::Success
                    }
                    None => $crate::parser::convert::dialect::ConvertResult::Skip,
                }
            }
        }
    };
}
pub(crate) use declarative_dialect;
