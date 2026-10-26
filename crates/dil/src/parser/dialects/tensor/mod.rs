//! The `tensor` dialect: immutable shaped values.
//!
//! ```text
//! %t = tensor.empty() : tensor<4x4xf32>            %d = tensor.empty(%n) : tensor<?x4xf32>
//! %v = tensor.extract %t[%i, %j] : tensor<4x4xf32>
//! %u = tensor.insert %v into %t[%i, %j] : tensor<4x4xf32>
//! %s = tensor.splat %v : tensor<4xf32>
//! %f = tensor.from_elements %a, %b : tensor<2xf32>
//! %n = tensor.dim %t, %c0 : tensor<?x4xf32>
//! %c = tensor.cast %t : tensor<4xf32> to tensor<?xf32>
//! ```
//!
//! Indices are `index`, one per dimension. `empty` is given one size per `?`.

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

mod convert;
mod cst_parser;
mod dump;

#[derive(Debug, Default)]
pub struct TensorDialect;

pub(crate) const OPS: &[&str] = &[
    "tensor.empty",
    "tensor.extract",
    "tensor.insert",
    "tensor.splat",
    "tensor.from_elements",
    "tensor.dim",
    "tensor.cast",
];

impl IrDialect for TensorDialect {
    fn name(&self) -> &'static str {
        "tensor"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("tensor.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        OPS
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        if OPS.contains(&name) {
            OpFlags::PURE
        } else {
            OpFlags::empty()
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        dump::dump(writer, ctx, module, item)
    }
}
