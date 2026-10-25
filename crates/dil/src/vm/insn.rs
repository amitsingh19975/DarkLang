//! Flat register-machine instruction — the post-SSA, post-regalloc form of a
//! `vm.*` op. SSA values become register [`Slot`]s, branch targets become [`Pc`]
//! indices, block args dissolve into register `Move`s on edges.

use dark_lang_common::value_store::{IdentifierId, IntId, RealId};
use smallvec::SmallVec;

use crate::old_parser::ops::vm::VmOp;

/// A register-window slot index (the `a`/`b`/`c` fields of the eventual 16-byte
/// word). Post-regalloc; multiple SSA values may map to one slot over time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Slot(pub u16);

/// An instruction index into `VmFunction::code` — a branch target / label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Pc(pub u32);

/// A function index into `VmProgram` — the resolved callee of a `vm.call`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VmFnId(pub u32);

/// The operation of a [`VmInsn`]: either a real `vm.*` opcode, or a bare register
/// `Move` (post-SSA edge copy — not a dialect op; exists only in the flat form).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsnOp {
    Vm(VmOp),
    /// `dst ← srcs[0]` — register-to-register copy (from out-of-SSA edge moves).
    /// Distinct from the ownership `vm.copy` (which duplicates a value).
    Move,
}

/// A constant materialized by `vm.const` — kept in `VmFunction::const_pool`
/// (the `imm` of the const insn is the pool index). Avoids packing bignums into
/// the 16-byte word and defers the IntId→bits decode to the interp/JIT.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstVal {
    Int(IntId),
    Real(RealId),
    Bool(bool),
}

/// One flat instruction. Richer than the final 16-byte word (calls/switch carry
/// variable operands); packs to the word at a later encode step.
#[derive(Debug, Clone)]
pub struct VmInsn {
    pub op: InsnOp,
    /// Destination slot (the op's result), if it produces a value.
    pub dst: Option<Slot>,
    /// Source operand slots (SSA inputs), in order.
    pub srcs: SmallVec<[Slot; 3]>,
    /// Immediate: const-pool index for `vm.const`, otherwise op-specific (0 if
    /// unused).
    pub imm: u64,
    /// Branch target (`vm.br`/`cond_br`), resolved to an instruction index.
    pub target: Option<Pc>,
    /// Callee symbol for `vm.call`/`vm.ref` (resolved to a `VmFnId` by mono).
    pub callee: Option<IdentifierId>,
}

impl VmInsn {
    /// A bare instruction with only its op set — fill the rest after.
    pub fn new(op: InsnOp) -> Self {
        Self {
            op,
            dst: None,
            srcs: SmallVec::new(),
            imm: 0,
            target: None,
            callee: None,
        }
    }

    /// A register move `dst ← src`.
    pub fn mov(dst: Slot, src: Slot) -> Self {
        let mut i = Self::new(InsnOp::Move);
        i.dst = Some(dst);
        i.srcs.push(src);
        i
    }
}
