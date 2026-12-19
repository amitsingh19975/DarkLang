//! Thread boundaries: a function that says `@semantics(spawns_thread)` hands its caller's context to another thread, so the allocator in
//! that context must be `Send` and `Sync` (`regions.md`, section 7.1). Stage 1: what is checked is an allocator assigned in the same
//! function as the call; one that was inherited is left to the run-time check.
//!
//! The context is a pointer kept in a slot, and every assignment to it forks a copy, so "the allocator at this call" is found by following
//! the stores that dominate it: the slot's last one gives the context object, and that object's last one gives the handle. The handle's
//! vtable is a constant global whose fourth word holds the `Send` / `Sync` bits.

use super::*;
use crate::parser::{analysis::DominanceInfo, dialects::llvm::memory::global_data, ir::value::ValueDef};
use dark_lang_common::value_store::IdentifierId;

/// The vtable header word with the thread-safety bits, and the bits (the front end's `VTABLE_SLOT_FLAGS`, `VTABLE_FLAG_SEND | _SYNC`).
const FLAGS_WORD: usize = 3;
const SEND_AND_SYNC: u8 = 0b11;

struct Boundary<'c, 'a> {
    c: &'c Checks<'a>,
    ops: Vec<OpId>,
    dom: DominanceInfo,
}

impl Boundary<'_, '_> {
    fn name(&self, op: OpId) -> &str {
        self.c.module.get_string(self.c.module.op(op).name)
    }

    fn def_op(&self, v: ValueId) -> Option<OpId> {
        match self.c.module.value(v).def {
            ValueDef::OpResult { op } => Some(op),
            _ => None,
        }
    }

    /// The last store into the memory `is_into` accepts that dominates `user`.
    fn last_store(&self, user: OpId, is_into: impl Fn(ValueId) -> bool) -> Option<(OpId, ValueId)> {
        let module = self.c.module;
        self.ops.iter().rev().find_map(|&op| {
            if self.name(op) != "llvm.store" {
                return None;
            }
            let d = module.op(op);
            let (value, into) = (d.operands.first()?.value, d.operands.get(1)?.value);
            (self.dom.properly_dominates(module, op, user) && is_into(into)).then_some((op, value))
        })
    }

    /// The context object (a stack slot holding a `Context`) the pointer `v` is, at `user`. `None` when it is one the caller passed.
    fn context_object(&self, v: ValueId, depth: u32) -> Option<ValueId> {
        if depth > 16 {
            return None;
        }
        let op = self.def_op(v)?;
        match self.name(op) {
            "llvm.alloca" => Some(v),
            "llvm.load" => {
                let slot = self.c.module.op(op).operands.first()?.value;
                let (_, stored) = self.last_store(op, |into| into == slot)?;
                self.context_object(stored, depth + 1)
            }
            // `currentContext(p)`: hands back its argument
            "func.call" => {
                let callee = self.c.callee_op(op)?;
                let at = self.c.returns_param(callee)?;
                let arg = self.c.module.op(op).operands.get(at)?.value;
                self.context_object(arg, depth + 1)
            }
            _ => None,
        }
    }

    /// The vtable global the handle `h` was made with: a `struct.make` of an `addressof`, or a constructor that returns one.
    fn vtable_of(&self, h: ValueId, depth: u32) -> Option<IdentifierId> {
        let module = self.c.module;
        let op = self.def_op(h)?;
        match self.name(op) {
            "struct.make" => {
                let vtable = module.op(op).operands.get(1)?.value;
                let address = self.def_op(vtable)?;
                if self.name(address) != "llvm.mlir.addressof" {
                    return None;
                }
                match Matchers::new(module, self.c.ctx).attr(address, "global_name")? {
                    AttrValue::SymbolRef(path, _) => path.last().copied(),
                    _ => None,
                }
            }
            "func.call" if depth < 4 => {
                let callee = self.c.callee_op(op)?;
                let mut found = None;
                for ret in ops_under(module, callee) {
                    if self.name(ret) != "func.return" {
                        continue;
                    }
                    let one = self.vtable_of(module.op(ret).operands.first()?.value, depth + 1)?;
                    if found.is_some_and(|f| f != one) {
                        return None;
                    }
                    found = Some(one);
                }
                found
            }
            _ => None,
        }
    }

    /// Whether the type behind the vtable `sym` is `Send` and `Sync`; `None` when the word cannot be read as flags.
    fn shareable(&self, sym: IdentifierId) -> Option<bool> {
        let module = self.c.module;
        let global = module.block_ops(module.module_block()).into_iter().find(|&op| {
            self.name(op) == "llvm.mlir.global" && module.op(op).sym_name == sym
        })?;
        Matchers::new(module, self.c.ctx).attr(global, "vtable_trait")?;
        let data = global_data(self.c.ctx, module, global).ok()?;
        // every header word is pointer sized: size, align, type info, flags
        let word = std::mem::size_of::<u64>();
        let at = FLAGS_WORD * word;
        // (a vtable whose words were renumbered has an address here)
        if data.relocs.iter().any(|(offset, _, _)| *offset == at) {
            return None;
        }
        data.bytes.get(at).map(|b| b & SEND_AND_SYNC == SEND_AND_SYNC)
    }
}

impl Checks<'_> {
    pub(super) fn check_thread_boundary(&self, f: OpId, out: &mut Vec<rep::Report>) {
        let module = self.module;
        let spawns = |call: OpId| {
            let callee = self.callee_op(call)?;
            match Matchers::new(module, self.ctx).attr(callee, "semantics")? {
                AttrValue::Str(s, _) => module.get_string(*s).split(',').any(|w| w == "spawns_thread").then_some(callee),
                _ => None,
            }
        };
        let calls: Vec<OpId> = ops_under(module, f)
            .into_iter()
            .filter(|&op| module.get_string(module.op(op).name) == "func.call" && spawns(op).is_some())
            .collect();
        if calls.is_empty() {
            return;
        }
        let b = Boundary { c: self, ops: ops_under(module, f), dom: DominanceInfo::default() };
        for call in calls {
            let Some(context) = self.context_operand(call).and_then(|i| module.op(call).operands.get(i)) else { continue };
            let Some(object) = b.context_object(context.value, 0) else { continue };
            // the last thing stored at the start of the context object: the allocator handle, or a whole context (then unknown)
            let Some((store, handle)) = b.last_store(call, |into| b.context_object(into, 0) == Some(object)) else {
                continue;
            };
            if !self.is_dyn_handle(module.value(handle).ty) {
                continue;
            }
            if b.vtable_of(handle, 0).and_then(|vt| b.shareable(vt)) == Some(false) {
                let mut r = report(rep::Kind::ContextNotThreadSafe, PassLoc::Op(call));
                r.labels.push((rep::Role::ContextSet, PassLoc::Op(store)));
                out.push(r);
            }
        }
    }
}
