//! The `contract` dialect: a function's `pre` and `post` clauses, kept apart from the asserts it writes itself so a verifier can tell
//! what a caller owes from what the function owes.
//!
//! ```text
//! contract.requires %ok, "what was wrong"     a `pre`: at the top of the function, owed by its caller
//! contract.ensures %ok, "what was wrong"      a `post`: before a return, owed by the function
//! ```
//!
//! Both are written, printed, checked and run as `cf.assert` is (`lower-asserts` makes them the same branch for native code): until a
//! verifier has proved one, it is a run-time check in every build.

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::{
        dialect::{CstParserResult, IrCstParser},
        node::NodeKind,
        parser::Parser,
    },
    dialects::cf,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        dumper::{DumpItem, Writer},
        flags::OpFlags,
        ids::OpId,
        types::Type,
    },
    verify::{DialectVerify, VerifyCx},
};
use crate::lexer::Tok::Comma;

crate::define_dialect_ops!(
    ContractOp,
    crate::parser::ir::dialect::op_id::DialectKind::Contract,
    "contract",
    {
        REQUIRES => "requires",
        ENSURES => "ensures",
    }
);

#[derive(Debug, Default)]
pub struct ContractDialect;

impl IrCstParser for ContractDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match name {
            "contract.requires" | "contract.ensures" => {
                p.value_use();
                p.expect(Comma);
                cf::cst_parser::message(p);
                cf::cst_parser::panic_tail(p);
                CstParserResult::Success
            }
            _ => CstParserResult::Skip,
        }
    }
}

impl IrConverter for ContractDialect {
    fn convert_op(&self, cx: &mut OpConv, name: &str) -> ConvertResult {
        match name {
            "contract.requires" | "contract.ensures" => {
                let i1 = cx.intern_type(Type::Integer(1));
                if let Some(cond) = cx.find(NodeKind::ValueUse) {
                    cx.operand(cond, Some(i1));
                }
                cf::convert::panic_parts(cx);
                cx.results(&[]);
                ConvertResult::Success
            }
            _ => ConvertResult::Skip,
        }
    }
}

impl DialectVerify for ContractDialect {
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        for &op in ops {
            if cf::is_assert(cx.module().get_string(cx.module().op(op).name)) {
                cf::verify::check(cx, op, true);
            }
        }
    }
}

impl IrDialect for ContractDialect {
    fn op_dialect_id(&self) -> u16 {
        ContractOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        ContractOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        ContractOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn name(&self) -> &'static str {
        "contract"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("contract.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["contract.requires", "contract.ensures"]
    }

    fn op_flags(&self, _name: &str) -> OpFlags {
        OpFlags::MAY_TRAP
    }

    fn vm_exec(&self, frame: &mut crate::vm::VmFrame<'_>, op: OpId) -> Result<Option<crate::vm::Flow>, String> {
        cf::vm::assert(frame, op).map(Some)
    }

    fn as_verifier(&self) -> Option<&dyn DialectVerify> {
        Some(self)
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn IrConverter> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        let DumpItem::Operation(op) = item else {
            return None;
        };
        if !op.results.is_empty() || op.operands.is_empty() {
            return None;
        }
        let name = match module.get_string(op.name) {
            "contract.requires" => "contract.requires ",
            "contract.ensures" => "contract.ensures ",
            _ => return None,
        };
        Some(cf::dump::panic_form(writer, ctx, module, op, name, 1))
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for ContractDialect {
    fn hover_op(&self, _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>, _op: OpId, op_name: &str) -> Option<String> {
        let doc = match op_name {
            "contract.requires" => "A `pre` clause, owed by the caller: traps when `%cond` (`i1`) is false.",
            "contract.ensures" => "A `post` clause, owed by the function: traps when `%cond` (`i1`) is false.",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{LspSignature, active_comma_index, line_op_and_rest};
        let (op, rest) = line_op_and_rest(line_prefix)?;
        if rest.is_empty() || !matches!(op, "contract.requires" | "contract.ensures") {
            return None;
        }
        let params = ["%ok: i1", "message"];
        Some(LspSignature {
            label: format!("{op} %ok, \"message\""),
            documentation: None,
            parameters: params.iter().map(|s| (*s).to_owned()).collect(),
            active_parameter: Some(active_comma_index(rest).min(params.len() as u32 - 1)),
        })
    }
}
