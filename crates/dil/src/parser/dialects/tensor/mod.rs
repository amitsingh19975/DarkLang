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
//! %r = tensor.rank %t : tensor<?x4xf32>
//! %s = tensor.extract_slice %t[%i, 0][4, %n][1, 2] : tensor<8x16xf32> to tensor<4x?xf32>
//! %u = tensor.insert_slice %s into %t[%i, 0][4, %n][1, 2] : tensor<4x?xf32> into tensor<8x16xf32>
//! %k = tensor.concat dim(0) %a, %b : (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<5x4xf32>
//! %f = tensor.collapse_shape %t [[0, 1], [2]] : tensor<2x3x4xf32> into tensor<6x4xf32>
//! %g = tensor.expand_shape %t [[0, 1], [2]] [2, 3, 4] : tensor<6x4xf32> into tensor<2x3x4xf32>
//! %g = tensor.generate %n { ^bb0(%i: index): tensor.yield %v : f32 } : tensor<?xf32>
//! %d = tensor.pad %t low[1] high[2] { ^bb0(%i: index): tensor.yield %c : f32 } : tensor<4xf32> to tensor<7xf32>
//! %h = tensor.reshape %t(%shape) : (tensor<4x4xf32>, tensor<2xindex>) -> tensor<?x?xf32>
//! ```
//!
//! Indices are `index`, one per dimension. `empty` is given one size per `?`.
//!
//! A slice is `[offsets][sizes][strides]`, one entry per dimension in each: an integer, or an `index` value.
//! A slice may drop dimensions of size 1 (its result has a lower rank). `concat` joins its operands
//! along `dim`; the other dimensions are the same.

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
pub(crate) mod more;
mod regions;
#[cfg(test)]
mod tests;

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
    "tensor.rank",
    "tensor.extract_slice",
    "tensor.insert_slice",
    "tensor.concat",
    "tensor.collapse_shape",
    "tensor.expand_shape",
    "tensor.reshape",
    "tensor.generate",
    "tensor.pad",
    "tensor.yield",
    "tensor.parallel_insert_slice",
    "tensor.gather",
    "tensor.scatter",
    "tensor.bitcast",
    "tensor.pack",
    "tensor.unpack",
];

impl IrDialect for TensorDialect {
    fn mlir_ops(&self) -> &'static [&'static str] {
        self.valid_ops()
    }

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
        if name == "tensor.yield" {
            OpFlags::TERMINATOR | OpFlags::YIELD
        } else if name == "tensor.parallel_insert_slice" {
            OpFlags::MAY_STORE
        } else if OPS.contains(&name) {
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
