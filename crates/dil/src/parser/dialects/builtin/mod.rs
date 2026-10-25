//! The builtin dialect: syntax of the parametric builtin types and attributes that a bare
//! identifier introduces (`tensor<4x?xf32>`, `dense<[1, 2]> : tensor<2xi32>`, `unit`,
//! `loc(...)`), and the builtin `module` op.
//!
//! Scalar types (`i32`, `i7`, `f16`, `index`, ...) are not here: the core grammar turns any
//! bare identifier into a `BuiltinType`, and integer widths are arbitrary (`i4096`).

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::dialect::{dialect::IrDialect, match_rule::MatchRule},
};

mod cst_parser;

#[derive(Debug, Default)]
pub struct BuiltinDialect;

impl IrDialect for BuiltinDialect {
    fn name(&self) -> &'static str {
        "builtin"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Exacts(&[
            "tensor",
            "memref",
            "vector",
            "complex",
            "tuple",
            "dense",
            "dense_resource",
            "sparse",
            "unit",
            "loc",
            "module",
        ])]
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }
}
