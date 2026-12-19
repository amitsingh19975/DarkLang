//! Which of its caller's allocators a thread uses (`regions.md`, section 7.1), and `drop-unused-thread-checks`, which removes the run-time
//! check of one it does not.
//!
//! A function that says `@semantics(spawns_thread)` starts a thread: its thread code is what the functions it takes the address of
//! (`func.constant`, the entry given to the C library) reach. The thread is handed the context, so it uses `context.allocator` or
//! `context.tempAllocator` when something there reads that handle from a context. Anything that cannot be followed (an indirect or `Dyn`
//! call that is given the context, a body that is not here) counts as using both. A function that says `@semantics(no_allocator)` is not
//! looked into: its author promises it uses neither.
//!
//! The answer is what `verify-ownership` checks at compile time, and the `pre` clauses of the spawning function that ask for an unused
//! handle to be thread-safe are removed (the `assert`, or the `assume` it is without safety checks). That function is compiled for each thread it starts, so what is removed is that thread's check.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::value_store::IdentifierId;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, TypeId, ValueId},
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult},
    passes::devirt::gep_const_byte_offset,
    rewrite::Matchers,
};

/// The handles of a `Context` a thread is given: `allocator` first, then `tempAllocator` (a `Dyn` is two pointers).
pub(crate) const HANDLES: [(&str, usize); 2] = [("allocator", 0), ("tempAllocator", 16)];

/// The functions of a module by name, and what is asked of them here.
pub(crate) struct Threads<'a> {
    module: &'a Module,
    ctx: &'a Context,
    funcs: AHashMap<IdentifierId, OpId>,
}

impl<'a> Threads<'a> {
    pub(crate) fn new(module: &'a Module, ctx: &'a Context) -> Self {
        let funcs = module
            .block_ops(module.module_block())
            .into_iter()
            .filter(|&op| module.get_string(module.op(op).name) == "func.func")
            .map(|op| (module.op(op).sym_name, op))
            .collect();
        Self { module, ctx, funcs }
    }

    fn name(&self, op: OpId) -> &str {
        self.module.get_string(self.module.op(op).name)
    }

    fn attr(&self, op: OpId, key: &str) -> Option<&AttrValue> {
        Matchers::new(self.module, self.ctx).attr(op, key)
    }

    /// Whether `f` says `word` in `@semantics(..)`.
    pub(crate) fn says(&self, f: OpId, word: &str) -> bool {
        match self.attr(f, "semantics") {
            Some(AttrValue::Str(s, _)) => self.module.get_string(*s).split(',').any(|w| w == word),
            _ => false,
        }
    }

    /// The function `op` names in its attribute `key` (`callee`, or `value` of a `func.constant`).
    fn named(&self, op: OpId, key: &str) -> Option<OpId> {
        match self.attr(op, key)? {
            AttrValue::SymbolRef(path, _) => self.funcs.get(path.last()?).copied(),
            _ => None,
        }
    }

    fn takes_context(&self, f: OpId) -> bool {
        self.attr(f, "context_param").is_some()
    }

    /// The fields of a struct type that are handles, when it is a context: its first two fields are `Dyn`s.
    fn is_context_ty(&self, ty: TypeId) -> bool {
        matches!(self.ctx.get_type(ty.base()), Some(Type::Struct { fields, .. })
            if fields.len() > 2 && self.is_handle_ty(fields[0].ty) && self.is_handle_ty(fields[1].ty))
    }

    /// `struct<data: !llvm.ptr, vtable: !llvm.ptr>`.
    fn is_handle_ty(&self, ty: TypeId) -> bool {
        matches!(self.ctx.get_type(ty.base()), Some(Type::Struct { fields, .. })
            if matches!(fields.as_slice(), [a, b] if self.module.get_string(a.name) == "data" && self.module.get_string(b.name) == "vtable"))
    }

    /// Whether the pointer `p`, in the function `f`, points at a context: the one `f` was passed, one a slot holds, or a copy.
    fn is_context(&self, f: OpId, ops: &[OpId], p: ValueId, depth: u32) -> bool {
        if depth > 16 {
            return true;
        }
        match self.module.value(p).def {
            ValueDef::BlockArg { .. } => {
                let entry = self.module.op(f).regions.first().and_then(|&r| self.module.region(r).blocks.first().copied());
                self.takes_context(f) && entry.is_some_and(|b| self.module.block(b).args.last() == Some(&p))
            }
            ValueDef::OpResult { op } => match self.name(op) {
                "llvm.alloca" => match self.attr(op, "elem_type") {
                    Some(AttrValue::Type(t, _)) => self.is_context_ty(*t),
                    _ => false,
                },
                "llvm.load" => {
                    let Some(slot) = self.module.op(op).operands.first().map(|u| u.value) else { return false };
                    ops.iter().any(|&store| {
                        let d = self.module.op(store);
                        self.name(store) == "llvm.store"
                            && d.operands.get(1).is_some_and(|u| u.value == slot)
                            && d.operands.first().is_some_and(|u| self.is_context(f, ops, u.value, depth + 1))
                    })
                }
                // `currentContext(p)`: hands back a pointer it was given
                "func.call" => self.module.op(op).operands.iter().any(|u| {
                    matches!(self.ctx.get_type(self.module.value(u.value).ty.base()), Some(Type::Ptr))
                        && self.is_context(f, ops, u.value, depth + 1)
                }),
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether the thread code that `spawn` starts uses each of [`HANDLES`].
    pub(crate) fn uses(&self, spawn: OpId) -> [bool; 2] {
        // the entries: what the functions `spawn` calls directly take the address of
        let mut spawning = vec![spawn];
        let mut seen: AHashSet<OpId> = AHashSet::from_iter([spawn]);
        let mut thread = Vec::new();
        while let Some(f) = spawning.pop() {
            for op in ops_under(self.module, f) {
                match self.name(op) {
                    "func.call" => {
                        if let Some(callee) = self.named(op, "callee")
                            && seen.insert(callee)
                        {
                            spawning.push(callee);
                        }
                    }
                    "func.constant" => thread.extend(self.named(op, "value")),
                    _ => {}
                }
            }
        }
        if thread.is_empty() {
            return [true; 2];
        }
        let mut used = [false; 2];
        let mut seen: AHashSet<OpId> = thread.iter().copied().collect();
        while let Some(f) = thread.pop() {
            if self.says(f, "no_allocator") {
                continue;
            }
            if self.module.op(f).regions.is_empty() {
                if self.takes_context(f) {
                    return [true; 2];
                }
                continue;
            }
            let ops = ops_under(self.module, f);
            for &op in &ops {
                let data = self.module.op(op);
                match self.name(op) {
                    "func.call" | "func.constant" => {
                        let key = if self.name(op) == "func.call" { "callee" } else { "value" };
                        match self.named(op, key) {
                            Some(callee) if seen.insert(callee) => thread.push(callee),
                            Some(_) => {}
                            None if key == "callee" => return [true; 2],
                            None => {}
                        }
                    }
                    "func.call_indirect" | "dyn.call" => {
                        if data.operands.last().is_some_and(|u| self.is_context(f, &ops, u.value, 0)) {
                            return [true; 2];
                        }
                    }
                    "llvm.load" => {
                        let (Some(p), Some(&(r, _))) = (data.operands.first(), data.results.first()) else { continue };
                        if !self.is_handle_ty(self.module.value(r).ty) {
                            continue;
                        }
                        let (base, offset) = self.field(p.value);
                        if self.is_context(f, &ops, base, 0) {
                            for (i, &(_, at)) in HANDLES.iter().enumerate() {
                                used[i] |= offset == at;
                            }
                        }
                    }
                    // a handle taken out of a whole context that was loaded
                    "struct.extract" | "llvm.extractvalue" => {
                        let Some(from) = data.operands.first() else { continue };
                        if self.is_context_ty(self.module.value(from.value).ty)
                            && data.results.first().is_some_and(|&(r, _)| self.is_handle_ty(self.module.value(r).ty))
                        {
                            return [true; 2];
                        }
                    }
                    _ => {}
                }
            }
        }
        used
    }

    /// The pointer and the constant byte offset `p` adds to it.
    fn field(&self, p: ValueId) -> (ValueId, usize) {
        if let ValueDef::OpResult { op } = self.module.value(p).def
            && self.name(op) == "llvm.getelementptr"
            && let Some(base) = self.module.op(op).operands.first()
            && let Some(offset) = gep_const_byte_offset(self.module, self.ctx, op).and_then(|o| usize::try_from(o).ok())
        {
            return (base.value, offset);
        }
        (p, 0)
    }

    /// The asserts of the spawning function `spawn` that check a handle of the context its thread does not use: the condition is a call
    /// on the handle as loaded from that field.
    fn unused_checks(&self, spawn: OpId) -> Vec<OpId> {
        let used = self.uses(spawn);
        if used == [true; 2] {
            return Vec::new();
        }
        let ops = ops_under(self.module, spawn);
        ops.iter()
            .copied()
            // (without safety checks a clause is an `llvm.intr.assume`, which must go too: what it would assume is not true)
            .filter(|&op| matches!(self.name(op), "cf.assert" | "llvm.intr.assume"))
            .filter(|&op| {
                let handle = || {
                    let condition = self.module.op(op).operands.first()?.value;
                    let ValueDef::OpResult { op: call } = self.module.value(condition).def else { return None };
                    if self.name(call) != "func.call" {
                        return None;
                    }
                    let argument = self.module.op(call).operands.first()?.value;
                    let ValueDef::OpResult { op: load } = self.module.value(argument).def else { return None };
                    if self.name(load) != "llvm.load" || !self.is_handle_ty(self.module.value(argument).ty) {
                        return None;
                    }
                    let (base, offset) = self.field(self.module.op(load).operands.first()?.value);
                    self.is_context(spawn, &ops, base, 0).then_some(offset)
                };
                handle().is_some_and(|offset| HANDLES.iter().enumerate().any(|(i, &(_, at))| at == offset && !used[i]))
            })
            .collect()
    }
}

/// `drop-unused-thread-checks` (see the module documentation).
#[derive(Default, Clone, Copy)]
pub struct DropUnusedThreadChecksPass;

impl Pass for DropUnusedThreadChecksPass {
    fn name(&self) -> &'static str {
        "drop-unused-thread-checks"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        if target != cx.module().root {
            return Ok(());
        }
        let unused: Vec<OpId> = {
            let threads = Threads::new(cx.module(), ctx);
            threads
                .funcs
                .values()
                .filter(|&&f| threads.says(f, "spawns_thread"))
                .flat_map(|&f| threads.unused_checks(f))
                .collect()
        };
        if !unused.is_empty() {
            let mut ed = cx.edit()?;
            for op in unused {
                ed.erase_op(op);
            }
        }
        Ok(())
    }
}
