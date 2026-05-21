use std::fmt::Write as _;

use dark_lang_common::index::Index as _;

use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// ── Op enum ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CtrlOp {
    Ret,
    Br,
    CondBr,
    Switch,
    Unreachable,
    Trap,
    Phi,
}

impl CtrlOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "ctrl.ret" => Self::Ret,
            "ctrl.br" => Self::Br,
            "ctrl.cond_br" => Self::CondBr,
            "ctrl.switch" => Self::Switch,
            "ctrl.unreachable" => Self::Unreachable,
            "ctrl.trap" => Self::Trap,
            "ctrl.phi" => Self::Phi,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Ret => "ctrl.ret",
            Self::Br => "ctrl.br",
            Self::CondBr => "ctrl.cond_br",
            Self::Switch => "ctrl.switch",
            Self::Unreachable => "ctrl.unreachable",
            Self::Trap => "ctrl.trap",
            Self::Phi => "ctrl.phi",
        }
    }
}

// ── Dialect ───────────────────────────────────────────────────────────────────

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
        const OPS: &[&str] = &[
            CtrlOp::Ret.as_str(),
            CtrlOp::Br.as_str(),
            CtrlOp::CondBr.as_str(),
            CtrlOp::Switch.as_str(),
            CtrlOp::Unreachable.as_str(),
            CtrlOp::Trap.as_str(),
            CtrlOp::Phi.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str) -> bool {
        CtrlOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match CtrlOp::parse(name) {
            Some(CtrlOp::Br | CtrlOp::CondBr | CtrlOp::Switch | CtrlOp::Ret) => {
                OpFlags::IS_TERMINATOR
            }
            Some(CtrlOp::Unreachable | CtrlOp::Trap) => {
                OpFlags::IS_TERMINATOR | OpFlags::NORETURN
            }
            Some(CtrlOp::Phi) => OpFlags::PURE | OpFlags::PHI,
            None => OpFlags::empty(),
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
        match CtrlOp::parse(Writer::string(module, op.op_name)) {
            Some(CtrlOp::Phi) => write_phi_op(writer, ctx, module, op),
            _ => writer.write_generic_op(ctx, module, op, func),
        }
    }
}

// ── Phi dump helper ───────────────────────────────────────────────────────────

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
