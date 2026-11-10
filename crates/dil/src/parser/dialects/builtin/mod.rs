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

mod convert;
mod cst_parser;
mod specs;

#[derive(Debug, Default)]
pub struct BuiltinDialect;

impl IrDialect for BuiltinDialect {
    fn mlir_ops(&self) -> &'static [&'static str] {
        &["builtin.module", "builtin.unrealized_conversion_cast"]
    }

    fn name(&self) -> &'static str {
        "builtin"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Exacts(&[
            "tensor",
            "memref",
            "vector",
            "array",
            "complex",
            "tuple",
            "struct",
            "union",
            "dense",
            "dense_resource",
            "sparse",
            "unit",
            "loc",
            "module",
            "builtin.module",
            "builtin.unrealized_conversion_cast",
        ])]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["builtin.unrealized_conversion_cast"]
    }

    fn op_spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        specs::find(name)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        crate::parser::declarative::dump_item(writer, ctx, module, item, specs::find)
    }

    fn op_flags(&self, name: &str) -> crate::parser::ir::flags::OpFlags {
        use crate::parser::ir::flags::OpFlags;
        match name {
            "module" | "builtin.module" => OpFlags::ISOLATED_FROM_ABOVE | OpFlags::SYMBOL_TABLE,
            "builtin.unrealized_conversion_cast" => OpFlags::PURE,
            _ => OpFlags::empty(),
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }
}
