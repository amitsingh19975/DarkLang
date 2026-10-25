//! [`VmFunction`] — a lowered function in flat register-bytecode form, and
//! [`VmProgram`] — the table of lowered functions (one per monomorphic instance).

use std::fmt;

use dark_lang_common::value_store::IdentifierId;

use crate::old_parser::ir::loc::TokenSpanIndex;

use super::insn::{ConstVal, InsnOp, Slot, VmInsn};

/// An entry parameter: its register slot, source name + span (for diagnostics /
/// the debugger), in signature order.
#[derive(Debug, Clone, Copy)]
pub struct VmParam {
    pub slot: Slot,
    pub name: IdentifierId,
    pub span: TokenSpanIndex,
}

/// A function lowered to flat register bytecode: a linear instruction array
/// (index = `Pc`), a register-window frame size, a constant pool, and a line
/// table for diagnostics. The tier-0 interpreter runs this directly; the JIT
/// emits it to LLVM (slots→allocas, mem2reg rebuilds SSA).
#[derive(Debug, Default)]
pub struct VmFunction {
    pub name: String,
    pub code: Vec<VmInsn>,
    /// Register-window frame size (number of distinct slots).
    pub num_slots: u16,
    /// Constants referenced by `vm.const` (insn `imm` = pool index).
    pub const_pool: Vec<ConstVal>,
    /// Entry params (slot + name + span), in signature order.
    pub params: Vec<VmParam>,
    /// `Pc` → source span, for trap/diagnostic mapping (always emitted).
    pub line_table: Vec<(u32, TokenSpanIndex)>,
}

/// The whole lowered program: every monomorphic instance, plus a name index.
#[derive(Debug, Default)]
pub struct VmProgram {
    pub funcs: Vec<VmFunction>,
}

impl VmFunction {
    /// Write the instruction listing (one `<pad>PC: op dst, srcs…` line each),
    /// each line prefixed by `indent` spaces. Shared by `Display` and the IR
    /// dumper (which embeds it in a `func.def @name(...) { … }` block).
    ///
    /// `resolve_callee` turns a callee `IdentifierId` into its symbol name (so a
    /// `vm.call` prints `@compute_type`, not the raw index); `None` (standalone
    /// `Display`, no interner) falls back to `@<index>`.
    pub fn fmt_body(
        &self,
        f: &mut dyn fmt::Write,
        indent: usize,
        resolve_callee: Option<&dyn Fn(IdentifierId) -> String>,
    ) -> fmt::Result {
        for (pc, insn) in self.code.iter().enumerate() {
            for _ in 0..indent {
                f.write_str(" ")?;
            }
            write!(f, "{pc:>3}: ")?;
            if let Some(d) = insn.dst {
                write!(f, "s{} = ", d.0)?;
            }
            match insn.op {
                InsnOp::Vm(vm) => write!(f, "{}", vm.as_str())?,
                InsnOp::Move => write!(f, "move")?,
            }
            for (i, s) in insn.srcs.iter().enumerate() {
                write!(f, "{}s{}", if i == 0 { " " } else { ", " }, s.0)?;
            }
            if let Some(t) = insn.target {
                write!(f, " -> @{}", t.0)?;
            }
            if let Some(c) = insn.callee {
                match resolve_callee {
                    Some(r) => write!(f, " @{}", r(c))?,
                    None => write!(f, " @{}", c.index())?,
                }
            }
            if matches!(insn.op, InsnOp::Vm(crate::old_parser::ops::vm::VmOp::Const)) {
                write!(f, " #{}", insn.imm)?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

impl fmt::Display for VmFunction {
    /// Disassembly: a `fn name(slots) [N slots]` header then the instruction body.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fn {}(", self.name)?;
        for (i, p) in self.params.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "s{}", p.slot.0)?;
        }
        writeln!(f, ")  [{} slots]", self.num_slots)?;
        self.fmt_body(f, 2, None)
    }
}

use dark_lang_common::index::Index;
