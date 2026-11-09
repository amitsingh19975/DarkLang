//! The `cf` dialect: unstructured control flow between blocks.
//!
//! ```text
//! cf.br ^bb1(%x : i32)
//! cf.cond_br %c, ^then(%a : i32), ^else
//! cf.switch %flag : i32, [default: ^other, 0: ^zero(%a : i32), 7: ^seven]
//! cf.assert %ok, "what was wrong"                  traps with the message when %ok is false
//! cf.panic "what was wrong"                         ends the call with the message (never comes back)
//! cf.assert %ok, "index {i} of {n}" with (i = %idx, n = %len) label index "is {i}"   ~table
//!                                                  the message is filled in with the named values, and the parts of the source the
//!                                                  `~table` names (a capture table) are marked with the labels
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

mod convert;
mod cst_parser;
mod dump;

mod mlir;

#[derive(Debug, Default)]
pub struct CfDialect;

mod vm;

impl IrDialect for CfDialect {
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
