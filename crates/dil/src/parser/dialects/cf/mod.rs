//! The `cf` dialect: unstructured control flow between blocks.
//!
//! ```text
//! cf.br ^bb1(%x : i32)
//! cf.cond_br %c, ^then(%a : i32), ^else
//! cf.switch %flag : i32, [default: ^other, 0: ^zero(%a : i32), 7: ^seven]
//! cf.assert %ok, "what was wrong"                  traps with the message when %ok is false
//! cf.panic "what was wrong"                         ends the call with the message (never comes back)
//! cf.assert %ok, "index {%i} of {%n:u}" label index "is {%i}"   ~table
//!                                                  a format string: `{%v}` is a value (`:u` unsigned, `:x` hex), `{(%p, %n):str}` a string,
//!                                                  `{part:src}` the source under a part of the `~table` (a capture table the op is tagged
//!                                                  with); each `label part` marks that part of the source with the text
//! ```
//!
//! All three are terminators. The values passed to a block must match the arguments it declares
//! (`E068` count, `E069` types), which the converter checks for every branching op.

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

pub(crate) mod convert;
pub(crate) mod cst_parser;
pub(crate) mod dump;

mod mlir;

crate::define_dialect_ops!(
    CfOp,
    crate::parser::ir::dialect::op_id::DialectKind::Cf,
    "cf",
    {
        BR => "br",
        COND_BR => "cond_br",
        SWITCH => "switch",
        ASSERT => "assert",
        PANIC => "panic",
    }
);

/// An op that traps with a message when its first operand is false: `cf.assert`, and the clauses of the `contract` dialect.
pub fn is_assert(name: &str) -> bool {
    matches!(name, "cf.assert" | "contract.requires" | "contract.ensures")
}

#[derive(Debug, Default)]
pub struct CfDialect;

pub(crate) mod verify;
pub(crate) mod vm;

impl IrDialect for CfDialect {
    fn op_dialect_id(&self) -> u16 {
        CfOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        CfOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        CfOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
    }

    fn mlir_op_attrs(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        mlir::attrs(ctx, module, op, attrs)
    }

    fn mlir_convert(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        mlir::convert(ctx, module, op, emit)
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        self.valid_ops()
    }

    fn name(&self) -> &'static str {
        "cf"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("cf.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["cf.br", "cf.cond_br", "cf.switch", "cf.assert", "cf.panic"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "cf.br" | "cf.cond_br" | "cf.switch" => OpFlags::TERMINATOR | OpFlags::BRANCH,
            "cf.assert" => OpFlags::MAY_TRAP,
            // never comes back: it ends the call with a report
            "cf.panic" => OpFlags::TERMINATOR | OpFlags::NORETURN | OpFlags::MAY_TRAP,
            _ => OpFlags::empty(),
        }
    }

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        Some(self)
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

impl crate::parser::ir::dialect::lsp::DialectLsp for CfDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match op_name {
            "cf.br" => "Unconditional branch to successor block `^dest(%args : types...)`.",
            "cf.cond_br" => "Conditional branch on `i1`: `cf.cond_br %cond, ^true_bb(...), ^false_bb(...)`.",
            "cf.switch" => "Multi-way integer switch to successor blocks: `cf.switch %flag : i32, [default: ^bb0, 0: ^bb1]`.",
            "cf.assert" => "Runtime assertion: traps with message/format string when `%cond` (`i1`) is false.",
            "cf.panic" => "Unconditional runtime trap with message/format string (never returns).",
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
        if line_prefix.contains("cf.switch") {
            push_matching_snippets(
                &[("default", "default: ^${1:bb0}", "default switch target")],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if line_prefix.contains("cf.assert") || line_prefix.contains("cf.panic") {
            push_matching_snippets(
                &[("label", "label ${1:part} \"${2:message}\"", "attach source-span label to trap")],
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
            "cf.br" => ("cf.br ^dest(%args : types...)", &["^dest"]),
            "cf.cond_br" => (
                "cf.cond_br %cond, ^true_dest(...), ^false_dest(...)",
                &["%cond: i1", "^true_dest", "^false_dest"],
            ),
            "cf.switch" => (
                "cf.switch %flag : <int>, [default: ^bb, case: ^bb, ...]",
                &["%flag : <int>", "[cases...]"],
            ),
            "cf.assert" => ("cf.assert %ok, \"message\"", &["%ok: i1", "message"]),
            "cf.panic" => ("cf.panic \"message\"", &["message"]),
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
