use std::fmt::Write as _;

use dark_lang_common::index::Index as _;

use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CtrlDialect;

impl IrDialect for CtrlDialect {
    fn name(&self) -> &'static str {
        "ctrl"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("ctrl.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "ctrl.ret",
            "ctrl.br",
            "ctrl.cond_br",
            "ctrl.switch",
            "ctrl.unreachable",
            "ctrl.trap",
            "ctrl.phi",
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name)
    }

    fn flags(&self, name: &str) -> OpFlags {
        match name {
            "ctrl.br" | "ctrl.cond_br" | "ctrl.switch" | "ctrl.ret" => OpFlags::IS_TERMINATOR,
            "ctrl.unreachable" | "ctrl.trap" => OpFlags::IS_TERMINATOR | OpFlags::NORETURN,
            "ctrl.phi" => OpFlags::PURE | OpFlags::PHI,
            _ => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &IrOp,
        func: &crate::parser::ir::func::IrFunction,
    ) -> std::fmt::Result {
        let op_name = Writer::string(module, op.op_name);

        // ctrl.phi has non-standard operand syntax: `[^bb: %val, ...]`
        // All other ctrl ops use generic operand layout (block refs dump as `^label(args)`).
        if op_name == "ctrl.phi" {
            write_phi_op(writer, ctx, module, op)
        } else {
            writer.write_generic_op(ctx, module, op, func)
        }
    }
}

/// Dump `ctrl.phi [^bb1: %val1, ^bb2: %val2, ...] : !T`
fn write_phi_op(
    writer: &mut Writer<'_, '_>,
    ctx: &Context,
    module: &IrModule,
    op: &IrOp,
) -> std::fmt::Result {
    write!(writer, "ctrl.phi")?;
    writer.write_phi_entries(ctx, module, &op.operands)?;
    if let Some(sig) = &op.type_sig {
        writer.write_type_sig(ctx, module, sig)?;
    }
    if op.attrs.is_valid() {
        write!(writer, " ")?;
        writer.write_attrs(ctx, module, op.attrs)?;
    }
    if op.meta.is_valid() {
        write!(writer, " ")?;
        writer.write_meta(ctx, module, op.meta)?;
    }
    if let Some(loc) = &op.loc {
        write!(
            writer,
            " #loc({}, {}, {})",
            Writer::ident(module, loc.file),
            loc.offset,
            loc.len,
        )?;
    }
    Ok(())
}
