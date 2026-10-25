use std::sync::OnceLock;

use dark_lang_common::index::Index;

use crate::{
    isa::{mc::McContext, target::Target},
    old_parser::{
        ir::{block::Op, context::Context, dumper::Writer, module::IrModule, operand::IrOperand},
        op::{IrCstParser, IrDialect, MatchRule, OpFlags},
    },
};

pub mod cst_parser;

//  MARK: LLVM MC context (loaded once)

static AARCH64: OnceLock<McContext> = OnceLock::new();

pub fn mc() -> &'static McContext {
    AARCH64.get_or_init(|| {
        Target::AArch64.init();
        McContext::open(Target::AArch64, "generic", "").unwrap()
    })
}

/// Max number of leading operands a bare `mnemonic` *writes* (defs), across its
/// encoding forms. The first `max_defs` register operands of an instruction are
/// (conservatively) written — so for `asm.block` clobber tracking the allocator
/// treats them as modified. `0` for stores/branches (no explicit def).
pub fn max_defs(mnemonic: &str) -> usize {
    let ctx = mc();
    ctx.mnemonic_forms
        .get(mnemonic)
        .map(|forms| {
            forms
                .iter()
                .map(|&opc| ctx.instrs[opc].num_defs as usize)
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0)
}

/// Physical registers a bare `mnemonic` *implicitly* writes (e.g. `adds`/`subs`
/// → `NZCV`; `bl` → `LR`), unioned across all of its encoding forms. These are
/// the clobbers an `asm.block` body forces — the register allocator must keep
/// them free across the block. `mnemonic` is the bare form (no `arm64.` prefix).
pub fn implicit_clobbers(mnemonic: &str) -> Vec<&'static str> {
    let ctx = mc();
    let mut out: Vec<&'static str> = Vec::new();
    if let Some(forms) = ctx.mnemonic_forms.get(mnemonic) {
        for &opc in forms {
            for &r in &ctx.instrs[opc].implicit_defs {
                if !out.contains(&r) {
                    out.push(r);
                }
            }
        }
    }
    out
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
    /// `arm64.inst 0xNNNNNNNN`  — raw 32-bit encoded instruction word.
    Inst,
    /// Any LLVM-backed mnemonic (`add`, `ldr`, `mul`, …).
    Arch,
}

impl Arm64Op {
    pub(crate) fn parse(full_name: &str, mc: &McContext) -> Option<Self> {
        // Accept both prefixed (`arm64.adds`, normal ops) and bare (`adds`,
        // `asm.block` bodies) forms — the caller's context gates which is allowed.
        let suffix = full_name.strip_prefix("arm64.").unwrap_or(full_name);
        match suffix {
            "from_ir" => Some(Self::FromIr),
            "to_ir" => Some(Self::ToIr),
            "inst" => Some(Self::Inst),
            s if mc.supported_mnemonics.contains_key(s) => Some(Self::Arch),
            _ => None,
        }
    }
}

//  MARK: Dialect

#[derive(Debug, Clone, Copy, Default)]
pub struct Arm64Dialect;

impl IrDialect for Arm64Dialect {
    fn name(&self) -> &'static str {
        "arm64"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("arm64.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["arm64.from_ir", "arm64.to_ir", "arm64.inst"]
    }

    fn matches(&self, name: &str, ctx: crate::old_parser::op::ParseContext) -> bool {
        use dark_lang_features::cpu::CpuArch;
        // Inside an aarch64 `asm.block`, body mnemonics are BARE (`adds`).
        // Elsewhere they must carry the `arm64.` prefix.
        match ctx {
            crate::old_parser::op::ParseContext::AsmBody(arch) => {
                arch == CpuArch::AArch64 && Arm64Op::parse(name, mc()).is_some()
            }
            _ => name.starts_with("arm64.") && Arm64Op::parse(name, mc()).is_some(),
        }
    }

    fn flags(&self, name: &str) -> OpFlags {
        let suffix = name.strip_prefix("arm64.").unwrap_or(name);

        // arm64.inst — raw encoded word, semantics unknown; conservatively dirty.
        if suffix == "inst" {
            return OpFlags::MAY_LOAD
                | OpFlags::MAY_STORE
                | OpFlags::WRITES_FLAGS
                | OpFlags::MAY_RAISE_FP_EXC;
        }

        let ctx = mc();

        let Some(forms) = ctx.mnemonic_forms.get(suffix) else {
            return OpFlags::empty();
        };

        let mut result = OpFlags::empty();

        // Helper: true if ANY form has the predicate.
        let any = |pred: &dyn Fn(&crate::isa::mc::McInstrDesc) -> bool| {
            forms.iter().any(|&opc| pred(&ctx.instrs[opc]))
        };
        // Helper: true if ALL forms have the predicate.
        let all = |pred: &dyn Fn(&crate::isa::mc::McInstrDesc) -> bool| {
            forms.iter().all(|&opc| pred(&ctx.instrs[opc]))
        };

        //  MARK: Control flow

        // IS_TERMINATOR: terminates a basic block (branch, return, trap).
        if any(&|d| d.flags.is_term()) {
            result |= OpFlags::IS_TERMINATOR;
        }
        // IS_BRANCH: transfers control to another block (conditional or unconditional).
        if any(&|d| d.flags.is_branch()) {
            result |= OpFlags::IS_BRANCH;
        }
        // IS_RETURN: returns from the current function to its caller.
        if any(&|d| d.flags.is_return()) {
            result |= OpFlags::IS_RETURN;
        }
        // IS_CALL: calls a function and returns.
        if any(&|d| d.flags.is_call()) {
            result |= OpFlags::IS_CALL;
        }
        // IS_INDIRECT_BRANCH: branch target computed at runtime (br x1, blr x3, …).
        if any(&|d| d.flags.is_indirect_br()) {
            result |= OpFlags::IS_INDIRECT_BRANCH;
        }
        // IS_TRAP | NORETURN: undefined/halt/syscall — control never resumes.
        if any(&|d| d.flags.is_trap()) {
            result |= OpFlags::IS_TRAP | OpFlags::IS_TERMINATOR | OpFlags::NORETURN;
        }

        //  MARK: Memory
        if any(&|d| d.flags.may_load()) {
            result |= OpFlags::MAY_LOAD;
        }
        if any(&|d| d.flags.may_store()) {
            result |= OpFlags::MAY_STORE;
        }

        //  MARK: Side effects

        // WRITES_FLAGS: writes a condition-flag register (NZCV).
        // Covers IS_COMPARE (cmp/tst) and flag-setting arithmetic (adds/subs/…).
        if any(&|d| d.flags.is_compare() || d.writes_flags()) {
            result |= OpFlags::WRITES_FLAGS;
        }
        // MAY_RAISE_FP_EXC: can raise an IEEE 754 FP exception.
        if any(&|d| d.flags.may_raise_fp_exc()) {
            result |= OpFlags::MAY_RAISE_FP_EXC;
        }

        //  MARK: Optimisation hints

        // IS_COMMUTABLE: source operands commutable in ALL forms.
        if all(&|d| d.flags.is_commutable()) {
            result |= OpFlags::IS_COMMUTABLE;
        }
        // PURE: no side effects in ALL forms, and not a terminator.
        // An op is pure only when every encoding variant is safe to
        // eliminate, duplicate, or reorder freely.
        if !result.contains(OpFlags::IS_TERMINATOR)
            && !result.intersects(
                OpFlags::MAY_LOAD
                    | OpFlags::MAY_STORE
                    | OpFlags::IS_CALL
                    | OpFlags::WRITES_FLAGS
                    | OpFlags::IS_TRAP
                    | OpFlags::MAY_RAISE_FP_EXC,
            )
            && all(&|d| d.is_pure())
        {
            result |= OpFlags::PURE;
        }

        result
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        use std::fmt::Write as _;

        let name = Writer::string(module, op.op_name);
        let suffix = name.strip_prefix("arm64.").unwrap_or(name);

        match suffix {
            // arm64.inst 0xNNNNNNNN  |  arm64.inst %val
            "inst" => {
                write!(writer, "{name}")?;
                match op.operands.first() {
                    Some(IrOperand::IntLit { id, neg, .. }) => {
                        let sign = if *neg { "-" } else { "" };
                        let raw = Writer::int_str(module, *id);
                        // Normalise to 0x… hex when value fits in u32.
                        if !*neg {
                            if let Ok(v) = raw.parse::<u32>() {
                                write!(writer, " 0x{v:08x}")?;
                            } else {
                                write!(writer, " {raw}")?;
                            }
                        } else {
                            write!(writer, " {sign}{raw}")?;
                        }
                    }
                    Some(IrOperand::RealLit { id, neg, .. }) => {
                        let sign = if *neg { "-" } else { "" };
                        write!(writer, " {sign}{}", Writer::real_str(module, *id))?;
                    }
                    Some(other) => {
                        write!(writer, " ")?;
                        writer.write_operand(ctx, module, other)?;
                    }
                    None => {}
                }
                if let Some(sig) = &op.type_sig {
                    writer.write_type_sig(ctx, module, sig)?;
                }
            }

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
                        IrOperand::RegList(regs) => {
                            write!(writer, "{{")?;
                            for (j, reg) in regs.iter().enumerate() {
                                if j > 0 {
                                    write!(writer, ", ")?;
                                }
                                write!(writer, "{}", Writer::ident(module, *reg))?;
                            }
                            write!(writer, "}}")?;
                        }
                        IrOperand::IntLit { id, neg, .. } => {
                            let sign = if *neg { "-" } else { "" };
                            write!(writer, "{sign}{}", Writer::int_str(module, *id))?;
                        }
                        IrOperand::RealLit { id, neg, .. } => {
                            let sign = if *neg { "-" } else { "" };
                            write!(writer, "{sign}{}", Writer::real_str(module, *id))?;
                        }
                        // Symbolic immediate (condition code / barrier): bare name.
                        IrOperand::SymImm(id) => {
                            write!(writer, "{}", Writer::ident(module, *id))?;
                        }
                        // Global function reference: `@name`.
                        IrOperand::Global(id) => {
                            write!(writer, "@{}", Writer::ident(module, *id))?;
                        }
                        // Block-label branch target: `^label`.
                        IrOperand::BlockRef { label, .. } => {
                            write!(writer, "^{}", Writer::ident(module, *label))?;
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

#[cfg(test)]
mod clobber_tests {
    use super::implicit_clobbers;

    #[test]
    fn flag_setting_ops_clobber_flags() {
        // `adds`/`subs` write the condition flags; `add` does not.
        assert!(
            !implicit_clobbers("adds").is_empty(),
            "adds implicitly writes the flag register"
        );
        assert!(
            implicit_clobbers("add").is_empty(),
            "plain add has no implicit clobbers"
        );
    }
}
