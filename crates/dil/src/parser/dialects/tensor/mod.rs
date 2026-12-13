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

crate::define_dialect_ops!(
    TensorOp,
    crate::parser::ir::dialect::op_id::DialectKind::Tensor,
    "tensor",
    {
        EMPTY => "empty",
        EXTRACT => "extract",
        INSERT => "insert",
        SPLAT => "splat",
        FROM_ELEMENTS => "from_elements",
        DIM => "dim",
        CAST => "cast",
        RANK => "rank",
        EXTRACT_SLICE => "extract_slice",
        INSERT_SLICE => "insert_slice",
        CONCAT => "concat",
        COLLAPSE_SHAPE => "collapse_shape",
        EXPAND_SHAPE => "expand_shape",
        RESHAPE => "reshape",
        GENERATE => "generate",
        PAD => "pad",
        YIELD => "yield",
        PARALLEL_INSERT_SLICE => "parallel_insert_slice",
        GATHER => "gather",
        SCATTER => "scatter",
        BITCAST => "bitcast",
        PACK => "pack",
        UNPACK => "unpack",
    }
);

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
    fn op_dialect_id(&self) -> u16 {
        TensorOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        TensorOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        TensorOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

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

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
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

impl crate::parser::ir::dialect::lsp::DialectLsp for TensorDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match op_name {
            "tensor.empty" => "Creates an uninitialized immutable `tensor` of the given shape (one `index` operand per `?`).",
            "tensor.extract" => "Reads a scalar element from a `tensor` at `[indices...]`.",
            "tensor.insert" => "Returns a new `tensor` with one element updated at `[indices...]`.",
            "tensor.splat" => "Broadcasts a scalar value to fill every element of a `tensor`.",
            "tensor.from_elements" => "Constructs a `tensor` from explicit scalar element operands.",
            "tensor.dim" => "Returns the runtime extent (`index`) of dimension `%idx` of a `tensor`.",
            "tensor.rank" => "Returns the rank (`index`) of a `tensor`.",
            "tensor.cast" => "Casts between compatible static/dynamic `tensor` shapes.",
            "tensor.extract_slice" => "Extracts a sub-tensor `[offsets][sizes][strides]` (may drop unit dimensions).",
            "tensor.insert_slice" => "Returns a new `tensor` with a sub-tensor written at `[offsets][sizes][strides]`.",
            "tensor.parallel_insert_slice" => "Inserts a sub-tensor into a `shared_outs` destination inside `scf.forall.in_parallel`.",
            "tensor.concat" => "Concatenates tensors along `dim(N)`.",
            "tensor.collapse_shape" => "Collapses contiguous tensor dimensions into lower rank.",
            "tensor.expand_shape" => "Expands tensor dimensions into higher rank.",
            "tensor.reshape" => "Reshapes a tensor using a 1D shape tensor.",
            "tensor.generate" => "Builds a tensor by evaluating a body region per element coordinate (`tensor.yield`).",
            "tensor.pad" => "Pads a tensor with `low[...]` and `high[...]` widths using a fill region (`tensor.yield`).",
            "tensor.yield" => "Yields an element value from `tensor.generate` or `tensor.pad`.",
            "tensor.gather" => "Gathers slices from a source tensor according to an index tensor.",
            "tensor.scatter" => "Scatters source slices into a destination tensor according to an index tensor.",
            "tensor.bitcast" => "Reinterprets the element bit pattern of a tensor to another equal-width element type.",
            "tensor.pack" => "Packs inner tile dimensions of a tensor into tiled layout.",
            "tensor.unpack" => "Unpacks a tiled tensor back to untiled layout.",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{
            LspCompletionKind, push_matching_items, push_matching_snippets,
        };
        if line_prefix.contains("tensor.insert")
            || line_prefix.contains("tensor.insert_slice")
            || line_prefix.contains("tensor.parallel_insert_slice")
        {
            push_matching_items(
                &[("into", "destination tensor")],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if line_prefix.contains("tensor.concat") {
            push_matching_snippets(
                &[("dim", "dim(${1:0})", "concatenation dimension")],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if line_prefix.contains("tensor.pad") {
            push_matching_snippets(
                &[
                    ("low", "low[${1:0}]", "low padding per dimension"),
                    ("high", "high[${1:0}]", "high padding per dimension"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        }
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{
            LspSignature, active_comma_index, line_op_and_rest,
        };
        let (op, rest) = line_op_and_rest(line_prefix)?;
        if rest.is_empty() {
            return None;
        }
        let (label, params): (&str, &[&str]) = match op {
            "tensor.extract" => ("tensor.extract %t[%i, ...] : tensor<...>", &["%t[indices]"]),
            "tensor.insert" => ("tensor.insert %val into %t[%i, ...] : tensor<...>", &["%val into %t[indices]"]),
            "tensor.extract_slice" => ("tensor.extract_slice %t[offsets][sizes][strides] : src to dst", &["%t[offsets][sizes][strides]"]),
            "tensor.insert_slice" => ("tensor.insert_slice %src into %dst[offsets][sizes][strides] : src into dst", &["%src into %dst[offsets][sizes][strides]"]),
            "tensor.concat" => ("tensor.concat dim(N) %a, %b : (t0, t1) -> out", &["%a", "%b"]),
            "tensor.pad" => ("tensor.pad %t low[...] high[...] { ^bb0(%i: index): tensor.yield %v } : src to dst", &["%t", "low[...]", "high[...]"]),
            _ => return None,
        };
        let active = active_comma_index(rest).min(params.len().saturating_sub(1) as u32);
        Some(LspSignature {
            label: label.to_owned(),
            documentation: None,
            parameters: params.iter().map(|s| (*s).to_owned()).collect(),
            active_parameter: Some(active),
        })
    }
}
