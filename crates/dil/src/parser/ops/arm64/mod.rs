use std::sync::OnceLock;

use dark_lang_common::index::Index;

use crate::{
    isa::{mc::McContext, target::Target},
    parser::{
        ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule, operand::IrOperand},
        op::{IrCstParser, IrDialect, MatchRule, OpFlags},
    },
};

pub mod cst_parser;

//  MARK: LLVM MC context (loaded once)

static AARCH64: OnceLock<McContext> = OnceLock::new();

pub(crate) fn mc() -> &'static McContext {
    AARCH64.get_or_init(|| {
        Target::AArch64.init();
        McContext::open(Target::AArch64, "generic", "").unwrap()
    })
}

//  MARK: Op kind

/// Known arm64 ops.  Arch ops (add, ldr, …) are looked up dynamically
/// via [`mc()`] and represented as [`Arm64Op::Arch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Arm64Op {
    /// `arm64.from_ir reg = %ssa : !type`  — move SSA value into physical register.
    FromIr,
    /// `arm64.to_ir reg : !type`  — move physical register into SSA result.
    ToIr,
    /// Any LLVM-backed mnemonic (`add`, `ldr`, `mul`, …).
    Arch,
}

impl Arm64Op {
    pub(crate) fn parse(full_name: &str, mc: &McContext) -> Option<Self> {
        let suffix = full_name.strip_prefix("arm64.")?;
        match suffix {
            "from_ir" => Some(Self::FromIr),
            "to_ir" => Some(Self::ToIr),
            s if mc.supported_mnemonics.contains_key(s) => Some(Self::Arch),
            _ => None,
        }
    }
}

//  MARK: Dialect

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Arm64Dialect;

impl IrDialect for Arm64Dialect {
    fn name(&self) -> &'static str {
        "arm64"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("arm64.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["arm64.from_ir", "arm64.to_ir"]
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        Arm64Op::parse(name, mc()).is_some()
    }

    fn flags(&self, _name: &str) -> OpFlags {
        OpFlags::default()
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
        _func: &crate::parser::ir::func::IrFunction,
    ) -> std::fmt::Result {
        use std::fmt::Write as _;

        let name = Writer::string(module, op.op_name);
        let suffix = name.strip_prefix("arm64.").unwrap_or(name);

        match suffix {
            // arm64.from_ir x0 = %a : !type
            "from_ir" => {
                write!(writer, "{name}")?;
                // operands: [PhysReg(dest_reg), Ssa(src_value)]
                if let Some(IrOperand::PhysReg(reg)) = op.operands.first() {
                    write!(writer, " {}", Writer::ident(module, *reg))?;
                }
                write!(writer, " =")?;
                if let Some(ssa) = op.operands.get(1) {
                    write!(writer, " ")?;
                    writer.write_operand(ctx, module, ssa)?;
                }
                if let Some(sig) = &op.type_sig {
                    writer.write_type_sig(ctx, module, sig)?;
                }
            }

            // arm64.to_ir x0 : !type
            "to_ir" => {
                write!(writer, "{name}")?;
                // operands: [PhysReg(src_reg)]
                if let Some(IrOperand::PhysReg(reg)) = op.operands.first() {
                    write!(writer, " {}", Writer::ident(module, *reg))?;
                }
                if let Some(sig) = &op.type_sig {
                    writer.write_type_sig(ctx, module, sig)?;
                }
            }

            // arm64.<mnemonic> op0[, op1, ...] : !type
            //
            // PhysReg operands print as bare names (x0, w1, …).
            // IntLit  operands print with `#` prefix (#1, #-4, …).
            // Other operands fall back to the generic writer.
            _ => {
                write!(writer, "{name}")?;
                for (i, operand) in op.operands.iter().enumerate() {
                    write!(writer, "{}", if i == 0 { " " } else { ", " })?;
                    match operand {
                        IrOperand::PhysReg(reg) => {
                            write!(writer, "{}", Writer::ident(module, *reg))?;
                        }
                        IrOperand::IntLit { id, neg, .. } => {
                            let sign = if *neg { "-" } else { "" };
                            write!(writer, "{sign}{}", Writer::int_str(module, *id))?;
                        }
                        IrOperand::RealLit { id, neg, .. } => {
                            let sign = if *neg { "-" } else { "" };
                            write!(writer, "{sign}{}", Writer::real_str(module, *id))?;
                        }
                        other => writer.write_operand(ctx, module, other)?,
                    }
                }
                if let Some(sig) = &op.type_sig {
                    writer.write_type_sig(ctx, module, sig)?;
                }
            }
        }

        // Attr dict (rare for asm ops, but forward-compatible).
        if op.attrs.is_valid() {
            write!(writer, " ")?;
            writer.write_attrs(ctx, module, op.attrs)?;
        }
        // Loc annotation.
        if let Some(loc) = &op.loc {
            write!(writer, " ")?;
            writer.write_loc(ctx, module, loc)?;
        }

        Ok(())
    }
}
