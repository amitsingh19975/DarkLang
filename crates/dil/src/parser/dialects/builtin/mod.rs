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

crate::define_dialect_ops!(
    BuiltinOp,
    crate::parser::ir::dialect::op_id::DialectKind::Builtin,
    "builtin",
    {
        MODULE => "module",
        UNREALIZED_CONVERSION_CAST => "unrealized_conversion_cast",
    }
);

#[derive(Debug, Default)]
pub struct BuiltinDialect;

impl IrDialect for BuiltinDialect {
    fn op_dialect_id(&self) -> u16 {
        BuiltinOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        BuiltinOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        BuiltinOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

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
            "opaque",
            "distinct",
            "struct",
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

    /// `unrealized_conversion_cast` in the VM: the values pass through (the types it joins share a representation here: `i8` and `ui8`).
    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        if frame.op_name() != "builtin.unrealized_conversion_cast" {
            return Ok(None);
        }
        for (i, v) in frame.operands(op)?.into_iter().enumerate() {
            frame.set(op, i, v)?;
        }
        Ok(Some(crate::vm::Flow::Next))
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

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for BuiltinDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match op_name {
            "module" | "builtin.module" => {
                "Top-level symbol-table container isolated from enclosing SSA values."
            }
            "builtin.unrealized_conversion_cast" => {
                "Temporary type-conversion bridge between dialects during lowering."
            }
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
        use crate::parser::ir::dialect::lsp::{LspCompletionKind, push_matching_snippets};
        let before = line_prefix[..line_prefix.len() - token.len()].trim_end();
        if before.ends_with(':') || before.ends_with("->") || before.ends_with(" to") {
            push_matching_snippets(
                &[
                    ("struct", "struct<${1:x}: ${2:f32}>", "aggregate struct type"),
                    ("array", "array<${1:4}x${2:f32}>", "fixed-length value array type"),
                ],
                LspCompletionKind::Type,
                token,
                out,
            );
        }
    }
}

#[cfg(test)]
mod element_tests {
    use crate::testing::convert::run;

    /// A shaped type's element is read by its own syntax: a struct's fields, not shape parameters.
    #[test]
    fn a_shaped_type_of_structs_and_tuples_parses() {
        for ty in [
            "memref<?xstruct<reorder, at: i32, text: memref<?xi8>>>",
            "memref<4xtuple<i32, i8>>",
            "tensor<?xcomplex<f32>>",
            "memref<?xstruct<a: i32>, 1>",
        ] {
            let c = run(&format!("func.func private @f({ty})"));
            assert!(!c.has_error, "{ty}: {}", c.diagnostics);
        }
    }
}
