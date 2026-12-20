//! What a module's functions are to a thread: what each says of itself, whom it calls, and which of its caller's allocators the thread a
//! function starts uses (`regions.md`, section 7.0).
//!
//! A function that says `@semantics(spawns_thread)` starts a thread: its thread code is what the functions it takes the address of
//! (`func.constant`, the entry given to the C library) reach. The thread is handed the context, so it uses `context.allocator` or
//! `context.temp` when something there reads that handle from a context. Anything that cannot be followed (an indirect or `Dyn`
//! call that is given the context, a body that is not here) counts as using both. A function that says `@semantics(no_allocator)` is not
//! looked into: its author promises it uses neither.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::value_store::IdentifierId;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    passes::{region_tree::HANDLES, devirt::gep_const_byte_offset},
    rewrite::Matchers,
};

/// The functions of a module by name, and what is asked of them here.
pub(crate) struct Threads<'a> {
    module: &'a Module,
    ctx: &'a Context,
    /// The functions and globals of every module, by the path of their name from the top.
    symbols: AHashMap<Vec<IdentifierId>, OpId>,
    /// The functions, in the order they are written.
    funcs: Vec<OpId>,
}

impl<'a> Threads<'a> {
    pub(crate) fn new(module: &'a Module, ctx: &'a Context) -> Self {
        let mut threads = Self { module, ctx, symbols: AHashMap::new(), funcs: Vec::new() };
        threads.collect(module.module_block(), &mut Vec::new());
        threads
    }

    fn collect(&mut self, block: BlockId, path: &mut Vec<IdentifierId>) {
        for op in self.module.block_ops(block) {
            let name = self.name(op);
            match name {
                "func.func" | "llvm.mlir.global" => {
                    path.push(self.module.op(op).sym_name);
                    self.symbols.insert(path.clone(), op);
                    path.pop();
                    if name == "func.func" {
                        self.funcs.push(op);
                    }
                }
                "builtin.module" | "module" => {
                    let inner = self.module.op(op).regions.first().and_then(|&r| self.module.region(r).blocks.first().copied());
                    if let Some(inner) = inner {
                        path.push(self.module.op(op).sym_name);
                        self.collect(inner, path);
                        path.pop();
                    }
                }
                _ => {}
            }
        }
    }

    /// The symbol `path` names where `from` stands: in its own module, or else in one around it.
    pub(crate) fn resolve(&self, from: OpId, path: &[IdentifierId]) -> Option<OpId> {
        let mut scope = Vec::new();
        let mut op = from;
        loop {
            let block = self.module.op(op).parent;
            if !block.is_valid() || block == self.module.module_block() {
                break;
            }
            op = self.module.region(self.module.block(block).parent).parent;
            if matches!(self.name(op), "builtin.module" | "module") {
                scope.insert(0, self.module.op(op).sym_name);
            }
        }
        (0..=scope.len()).rev().find_map(|n| {
            let full: Vec<IdentifierId> = scope[..n].iter().chain(path).copied().collect();
            self.symbols.get(&full).copied()
        })
    }

    pub(crate) fn name(&self, op: OpId) -> &'a str {
        self.module.get_string(self.module.op(op).name)
    }

    pub(crate) fn attr(&self, op: OpId, key: &str) -> Option<&'a AttrValue> {
        Matchers::new(self.module, self.ctx).attr(op, key)
    }

    pub(crate) fn functions(&self) -> impl Iterator<Item = OpId> + use<'_> {
        self.funcs.iter().copied()
    }

    pub(crate) fn globals(&self) -> impl Iterator<Item = OpId> + use<'_> {
        self.symbols.values().copied().filter(|&op| self.name(op) == "llvm.mlir.global")
    }

    pub(crate) fn is_pointer(&self, v: ValueId) -> bool {
        matches!(self.ctx.get_type(self.module.value(v).ty.base()), Some(Type::Ptr))
    }

    /// Whether the `llvm.alloca` `op` is a context object.
    pub(crate) fn is_context_alloca(&self, op: OpId) -> bool {
        matches!(self.attr(op, "elem_type"), Some(AttrValue::Type(t, _)) if self.is_context_ty(*t))
    }


    /// The argument `call` hands back, when every return of its callee returns that parameter (`currentContext(p)`).
    pub(crate) fn returned_argument(&self, call: OpId) -> Option<ValueId> {
        let f = self.named(call, "callee")?;
        let entry = self.module.op(f).regions.first().and_then(|&r| self.module.region(r).blocks.first().copied())?;
        let args = &self.module.block(entry).args;
        let mut which = None;
        for op in ops_under(self.module, f) {
            if self.name(op) != "func.return" {
                continue;
            }
            let [value] = self.module.op(op).operands.as_slice() else { return None };
            let at = args.iter().position(|a| *a == value.value)?;
            if which.is_some_and(|w| w != at) {
                return None;
            }
            which = Some(at);
        }
        self.module.op(call).operands.get(which?).map(|u| u.value)
    }

    /// Whether `f` says `word` in `@semantics(..)`.
    pub(crate) fn says(&self, f: OpId, word: &str) -> bool {
        match self.attr(f, "semantics") {
            Some(AttrValue::Str(s, _)) => self.module.get_string(*s).split(',').any(|w| w == word),
            _ => false,
        }
    }

    /// The function `op` names in its attribute `key` (`callee`, or `value` of a `func.constant`).
    pub(crate) fn named(&self, op: OpId, key: &str) -> Option<OpId> {
        match self.attr(op, key)? {
            AttrValue::SymbolRef(path, _) => self.resolve(op, path).filter(|&f| self.name(f) == "func.func"),
            _ => None,
        }
    }

    pub(crate) fn takes_context(&self, f: OpId) -> bool {
        self.attr(f, "context_param").is_some()
    }

    /// The position of the context among the parameters of `f`: the last, not counting the result slots `rls` adds after it.
    pub(crate) fn context_position(&self, f: OpId) -> Option<usize> {
        if !self.takes_context(f) {
            return None;
        }
        // the signature says how many, also for a function with no body
        let Some(AttrValue::Type(ty, _)) = self.attr(f, "function_type") else { return None };
        let Some(Type::Func(sig)) = self.ctx.get_type(ty.base()) else { return None };
        sig.inputs.len().checked_sub(1 + self.result_slots(f))
    }

    /// How many of `f`'s parameters are result slots (`rls`).
    pub(crate) fn result_slots(&self, f: OpId) -> usize {
        let Some(AttrValue::List(items, _)) = self.attr(f, "arg_attrs") else { return 0 };
        let key = self.module.attr_key("result_slot");
        items.iter().filter(|item| matches!(item, AttrValue::Dict(entries, _) if entries.iter().any(|(k, _)| *k == key))).count()
    }

    /// Whether the call `op` hands its operand `at` to a parameter the callee may only read through (`in`).
    pub(crate) fn reads_only(&self, op: OpId, at: usize) -> bool {
        let Some(callee) = self.named(op, "callee") else { return false };
        let Some(AttrValue::List(items, _)) = self.attr(callee, "arg_attrs") else { return false };
        let key = self.module.attr_key("borrow");
        matches!(items.get(at), Some(AttrValue::Dict(entries, _)) if entries.iter().any(|(k, _)| *k == key))
    }

    /// The operand of the call `op` that is the context, when it passes one.
    pub(crate) fn context_argument(&self, op: OpId) -> Option<ValueId> {
        let operands = &self.module.op(op).operands;
        match self.name(op) {
            "func.call" => operands.get(self.context_position(self.named(op, "callee")?)?).map(|u| u.value),
            "func.call_indirect" | "dyn.call" => {
                self.attr(op, "contextless").is_none().then(|| operands.last().map(|u| u.value)).flatten()
            }
            _ => None,
        }
    }

    /// The fields of a struct type that are handles, when it is a context: its first two fields are `Dyn`s.
    fn is_context_ty(&self, ty: TypeId) -> bool {
        matches!(self.ctx.get_type(ty.base()), Some(Type::Struct { fields, .. })
            if fields.len() > 2 && self.is_handle_ty(fields[0].ty) && self.is_handle_ty(fields[1].ty))
    }

    /// `struct<data: !llvm.ptr, vtable: !llvm.ptr>`.
    pub(crate) fn is_handle_ty(&self, ty: TypeId) -> bool {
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
                entry.zip(self.context_position(f)).is_some_and(|(b, at)| self.module.block(b).args.get(at) == Some(&p))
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

    /// The functions the thread `spawn` starts begins in: what the functions `spawn` calls directly take the address of.
    pub(crate) fn thread_entries(&self, spawn: OpId) -> Vec<OpId> {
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
        thread
    }

    /// Whether `f` starts a thread, a task, or a detached task.
    pub(crate) fn spawns(&self, f: OpId) -> bool {
        self.says(f, "spawns_thread") || self.says(f, "spawns_task") || self.says(f, "spawns_detached")
    }

    /// The functions the code started by the call `call` of `spawn` begins in. A thread's are the library's own; a task's is
    /// the function the call hands over.
    pub(crate) fn entries(&self, call: OpId, spawn: OpId) -> Vec<OpId> {
        if !self.says(spawn, "spawns_task") && !self.says(spawn, "spawns_detached") {
            return self.thread_entries(spawn);
        }
        self.handed(call)
    }

    /// The functions the call `call` hands over: what the started code runs of the caller's.
    pub(crate) fn handed(&self, call: OpId) -> Vec<OpId> {
        let mut found = Vec::new();
        for u in &self.module.op(call).operands {
            self.functions_in(u.value, &mut found, 0);
        }
        found
    }

    /// The functions whose address is part of the value `v`, or of what is stored in the slot it names.
    fn functions_in(&self, v: ValueId, found: &mut Vec<OpId>, depth: u32) {
        let ValueDef::OpResult { op } = self.module.value(v).def else { return };
        if depth > 8 {
            return;
        }
        match self.name(op) {
            "func.constant" => found.extend(self.named(op, "value")),
            // a slot: what was stored in it (a closure that is dropped after the call is passed out of one)
            "llvm.alloca" => {
                let mut outer = op;
                for _ in 0..32 {
                    let block = self.module.op(outer).parent;
                    if !block.is_valid() || self.name(outer) == "func.func" {
                        break;
                    }
                    outer = self.module.region(self.module.block(block).parent).parent;
                }
                for store in ops_under(self.module, outer) {
                    if self.name(store) == "llvm.store"
                        && let [value, slot] = self.module.op(store).operands.as_slice()
                        && slot.value == v
                    {
                        self.functions_in(value.value, found, depth + 1);
                    }
                }
            }
            _ => {
                for u in &self.module.op(op).operands {
                    self.functions_in(u.value, found, depth + 1);
                }
            }
        }
    }

    /// Whether the code that begins in `thread` uses each of [`HANDLES`].
    pub(crate) fn uses(&self, mut thread: Vec<OpId>) -> [bool; 2] {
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
                        if self.context_argument(op).is_some_and(|v| self.is_context(f, &ops, v, 0)) {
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
    pub(crate) fn field(&self, p: ValueId) -> (ValueId, usize) {
        if let ValueDef::OpResult { op } = self.module.value(p).def
            && self.name(op) == "llvm.getelementptr"
            && let Some(base) = self.module.op(op).operands.first()
            && let Some(offset) = gep_const_byte_offset(self.module, self.ctx, op).and_then(|o| usize::try_from(o).ok())
        {
            return (base.value, offset);
        }
        (p, 0)
    }
}
