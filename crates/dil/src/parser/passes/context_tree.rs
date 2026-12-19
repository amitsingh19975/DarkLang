//! The context tree (`regions.md`, section 7.0): what each version of the context holds, and whether a thread may be given it.
//!
//! A node is a context version: the one a function is called with, and each copy an assignment makes. For each of its handles (`allocator`,
//! `tempAllocator`) a node knows [`Facts`]: whether the allocator behind it cannot be shared between threads, lives in some function's
//! frame, or cannot be told, each with the op that gave it. A callee cannot change its caller's context, so facts only flow down: the node a
//! function is called with is the union over its callers, and nothing is duplicated. `Dyn` parameters take the union of the arguments.
//!
//! A handle is followed back to the `struct.make` that paired its data with a vtable; the vtable global says `thread = "send,sync"`. At a
//! call of a function that `spawns_thread`, every handle the thread uses must be shareable and known, and unless the thread `joins_thread`
//! before its scope ends, not in a frame. What cannot be followed is an error, which `assumeShareable` (`@semantics(assume_shareable)`)
//! answers.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::value_store::IdentifierId;

use crate::parser::{
    dialects::dyn_::{slot_of, trait_of},
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, TypeId, ValueId},
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    passes::{forward_context::Objects, threads::Threads},
    rewrite::Matchers,
};

/// The handles of a `Context` a thread is given: each one's name and byte offset (`allocator` is first, a `Dyn` is two pointers).
pub(crate) const HANDLES: [(&str, usize); 2] = [("allocator", 0), ("tempAllocator", 16)];

/// What is wrong with a handle, as far as threads go: nothing, when every field is empty. Each names the op that made it so.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Facts {
    /// The type is not `Send + Sync`.
    unshared: Option<OpId>,
    /// The allocator is in some function's frame.
    local: Option<OpId>,
    /// The type cannot be told.
    unknown: Option<OpId>,
}

impl Facts {
    fn unknown(at: OpId) -> Self {
        Self { unknown: Some(at), ..Self::default() }
    }

    fn join(&mut self, other: Facts) -> bool {
        let before = *self;
        self.unshared = self.unshared.or(other.unshared);
        self.local = self.local.or(other.local);
        self.unknown = self.unknown.or(other.unknown);
        *self != before
    }
}

/// Why a thread may not be given a handle of its context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    Unshared,
    Local,
    Unknown,
}

/// A call that starts a thread with a handle it may not have.
pub(crate) struct Finding {
    /// The function the call is in.
    pub func: OpId,
    pub call: OpId,
    pub field: &'static str,
    pub why: Why,
    /// The op that gave the context that handle.
    pub given: OpId,
}

/// The arguments of the calls being looked through, innermost last: a constructor's `data` is the caller's argument.
type Frame<'f> = &'f [(OpId, Vec<ValueId>)];

struct Function<'t, 'a> {
    objects: Objects<'t, 'a>,
    params: Vec<ValueId>,
}

struct Tree<'t, 'a> {
    module: &'a Module,
    ctx: &'a Context,
    threads: &'t Threads<'a>,
    funcs: AHashMap<OpId, Function<'t, 'a>>,
    /// The vtable globals, by symbol.
    vtables: AHashMap<IdentifierId, OpId>,
    /// The functions a `dyn.call` of a trait and slot can reach.
    slots: AHashMap<(String, u32), Vec<OpId>>,
    /// The functions whose address is taken.
    taken: Vec<OpId>,
    /// The functions a thread starts in: the context they make from what they are given is the one the spawn was checked for.
    entries: AHashSet<OpId>,
    /// The node each function is called with.
    incoming: AHashMap<OpId, [Facts; 2]>,
    /// What each handle parameter is given.
    arguments: AHashMap<(OpId, usize), Facts>,
}

impl<'t, 'a> Tree<'t, 'a> {
    fn new(module: &'a Module, ctx: &'a Context, threads: &'t Threads<'a>) -> Self {
        let mut tree = Tree {
            module,
            ctx,
            threads,
            funcs: AHashMap::new(),
            vtables: AHashMap::new(),
            slots: AHashMap::new(),
            taken: Vec::new(),
            entries: AHashSet::new(),
            incoming: AHashMap::new(),
            arguments: AHashMap::new(),
        };
        let by_name: AHashMap<IdentifierId, OpId> = threads.functions().map(|f| (module.op(f).sym_name, f)).collect();
        for f in threads.functions() {
            let Some(entry) = module.op(f).regions.first().and_then(|&r| module.region(r).blocks.first().copied()) else { continue };
            let params = module.block(entry).args.to_vec();
            tree.funcs.insert(f, Function { objects: Objects::of(threads, module, f), params });
        }
        let ptr = 8;
        for op in module.block_ops(module.module_block()) {
            if module.get_string(module.op(op).name) != "llvm.mlir.global" {
                continue;
            }
            tree.vtables.insert(module.op(op).sym_name, op);
            let Some(AttrValue::Str(name, _)) = tree.attr(op, "vtable_trait") else { continue };
            let name = module.get_string(*name).to_owned();
            let Some(AttrValue::List(relocs, _)) = tree.attr(op, "relocs") else { continue };
            for reloc in relocs {
                let AttrValue::Dict(items, _) = reloc else { continue };
                let (mut offset, mut target) = (None, None);
                for (key, value) in items {
                    match (module.get_string(*key), ctx.get_attr(*value)) {
                        ("offset", Some(AttrValue::Int(v, _))) => offset = module.get_int(*v).and_then(|v| u32::try_from(v).ok()),
                        ("symbol", Some(AttrValue::SymbolRef(path, _))) => target = path.last().and_then(|s| by_name.get(s).copied()),
                        _ => {}
                    }
                }
                if let (Some(offset), Some(target)) = (offset, target) {
                    tree.slots.entry((name.clone(), offset / ptr)).or_default().push(target);
                }
            }
        }
        for f in threads.functions() {
            for op in ops_under(module, f) {
                if module.get_string(module.op(op).name) == "func.constant"
                    && let Some(AttrValue::SymbolRef(path, _)) = tree.attr(op, "value")
                    && let Some(&target) = path.last().and_then(|s| by_name.get(s))
                {
                    tree.taken.push(target);
                }
            }
            if threads.says(f, "spawns_thread") {
                tree.entries.extend(threads.thread_entries(f));
            }
        }
        tree
    }

    fn attr(&self, op: OpId, key: &str) -> Option<&'a AttrValue> {
        Matchers::new(self.module, self.ctx).attr(op, key)
    }

    fn name(&self, op: OpId) -> &'a str {
        self.module.get_string(self.module.op(op).name)
    }

    fn def_op(&self, v: ValueId) -> Option<OpId> {
        match self.module.value(v).def {
            ValueDef::OpResult { op } => Some(op),
            _ => None,
        }
    }

    fn callee(&self, call: OpId) -> Option<OpId> {
        self.threads.named(call, "callee")
    }

    /// Whether the signature of `target` is that of the indirect call `call` (whose first operand is the function called).
    fn same_signature(&self, call: OpId, target: OpId) -> bool {
        let Some(f) = self.funcs.get(&target) else { return false };
        let operands = &self.module.op(call).operands;
        operands.len() == f.params.len() + 1
            && operands.iter().skip(1).zip(&f.params).all(|(u, &p)| self.module.value(u.value).ty.base() == self.module.value(p).ty.base())
    }

    /// The functions the call `op` can reach, and where their parameters start among its operands.
    fn targets(&self, op: OpId) -> (Vec<OpId>, usize) {
        match self.name(op) {
            "func.call" => (self.callee(op).into_iter().collect(), 0),
            "func.call_indirect" => (self.taken.iter().copied().filter(|&t| self.same_signature(op, t)).collect(), 1),
            "dyn.call" => {
                let found = trait_of(self.ctx, self.module, op)
                    .zip(slot_of(self.ctx, self.module, op))
                    .and_then(|(name, slot)| self.slots.get(&(name.to_owned(), slot)));
                // (operand 0 is the receiver's data, operand 1 its vtable)
                (found.cloned().unwrap_or_default(), 1)
            }
            _ => (Vec::new(), 0),
        }
    }

    /// The node of the context object `object` (of `f`), as it is at `at`, for the handle at `offset`.
    fn node(&self, f: OpId, object: ValueId, field: usize, at: OpId, depth: u32) -> Facts {
        let Some(function) = self.funcs.get(&f) else { return Facts::unknown(at) };
        let objects = &function.objects;
        if objects.incoming == Some(object) {
            return self.incoming.get(&f).map_or_else(Facts::default, |n| n[field]);
        }
        if depth > 24 || objects.escaped.contains(&object) {
            return Facts::unknown(at);
        }
        // the last write that comes before on every path, and every write that may have come on some path
        let mut last = None;
        let mut facts = Facts::default();
        for write in objects.writes(object, HANDLES[field].1) {
            if objects.dom.properly_dominates(self.module, write, at) {
                last = Some(write);
            } else if write != at {
                facts.join(self.written(f, write, field, depth));
            }
        }
        match last {
            Some(write) => {
                facts.join(self.written(f, write, field, depth));
            }
            None => {
                facts.join(Facts::unknown(at));
            }
        }
        facts
    }

    /// What the write `write` puts in the handle field `field` of the object it writes.
    fn written(&self, f: OpId, write: OpId, field: usize, depth: u32) -> Facts {
        let objects = &self.funcs[&f].objects;
        let operands = &self.module.op(write).operands;
        // what a whole context copied from `source` holds there
        let copied = |source: ValueId, at: OpId| match objects.places.get(&source) {
            Some(&(from, 0)) => self.node(f, from, field, at, depth + 1),
            // a thread's own context is made from what it was handed, which the spawn was checked for
            _ if self.entries.contains(&f) => Facts::default(),
            _ => Facts::unknown(at),
        };
        match self.name(write) {
            "llvm.store" => {
                let value = operands[0].value;
                if self.threads.is_handle_ty(self.module.value(value).ty) {
                    return self.handle(f, value, write, &[], depth + 1);
                }
                let Some(made) = self.def_op(value) else { return Facts::unknown(write) };
                match self.name(made) {
                    "llvm.load" => copied(self.module.op(made).operands[0].value, made),
                    "func.call" => {
                        // `fork(current, ..)` copies the context it is given; a function that makes one says what is in it
                        let first = self.module.op(made).operands.first().map(|u| u.value);
                        match first.filter(|v| objects.places.contains_key(v)) {
                            Some(source) => copied(source, made),
                            None => self.built(made, field, depth),
                        }
                    }
                    "struct.make" => match self.module.op(made).operands.get(field) {
                        Some(u) => self.handle(f, u.value, write, &[], depth + 1),
                        None => Facts::unknown(write),
                    },
                    _ => Facts::unknown(write),
                }
            }
            "llvm.intr.memcpy" | "llvm.intr.memmove" => copied(operands[1].value, write),
            _ => Facts::unknown(write),
        }
    }

    /// The handle field of the context `call` makes and returns (the default context a program starts with).
    fn built(&self, call: OpId, field: usize, depth: u32) -> Facts {
        let Some(callee) = self.callee(call) else { return Facts::unknown(call) };
        let mut facts = Facts::default();
        for ret in ops_under(self.module, callee) {
            if self.name(ret) != "func.return" {
                continue;
            }
            let Some(value) = self.module.op(ret).operands.first().map(|u| u.value) else { continue };
            match self.def_op(value).map(|d| (d, self.name(d))) {
                Some((made, "struct.make")) => match self.module.op(made).operands.get(field) {
                    Some(u) => facts.join(self.handle(callee, u.value, call, &[], depth + 1)),
                    None => facts.join(Facts::unknown(call)),
                },
                Some((load, "llvm.load")) => {
                    let source = self.module.op(load).operands[0].value;
                    match self.funcs.get(&callee).and_then(|c| c.objects.places.get(&source)) {
                        Some(&(from, 0)) => facts.join(self.node(callee, from, field, load, depth + 1)),
                        _ => facts.join(Facts::unknown(call)),
                    }
                }
                _ => facts.join(Facts::unknown(call)),
            };
        }
        facts
    }

    /// What the handle `v` of `f` is, read at `at`.
    fn handle(&self, f: OpId, v: ValueId, at: OpId, frame: Frame<'_>, depth: u32) -> Facts {
        if depth > 24 {
            return Facts::unknown(at);
        }
        let Some(function) = self.funcs.get(&f) else { return Facts::unknown(at) };
        if let Some(i) = function.params.iter().position(|&p| p == v) {
            return match frame.split_last() {
                Some(((caller, args), rest)) => {
                    args.get(i).map_or_else(|| Facts::unknown(at), |&a| self.handle(*caller, a, at, rest, depth + 1))
                }
                None => self.arguments.get(&(f, i)).copied().unwrap_or_default(),
            };
        }
        let Some(op) = self.def_op(v) else { return Facts::unknown(at) };
        match self.name(op) {
            "struct.make" => {
                let operands = &self.module.op(op).operands;
                let (Some(data), Some(vtable)) = (operands.first(), operands.get(1)) else { return Facts::unknown(at) };
                let shared = self
                    .def_op(vtable.value)
                    .filter(|&d| self.name(d) == "llvm.mlir.addressof")
                    .and_then(|d| match self.attr(d, "global_name")? {
                        AttrValue::SymbolRef(path, _) => self.vtables.get(path.last()?).copied(),
                        _ => None,
                    })
                    .map(|global| match self.attr(global, "thread") {
                        Some(AttrValue::Str(s, _)) => {
                            let marks = self.module.get_string(*s);
                            marks.split(',').any(|m| m == "send") && marks.split(',').any(|m| m == "sync")
                        }
                        _ => false,
                    });
                let Some(shared) = shared else { return Facts::unknown(at) };
                let mut facts = Facts::default();
                if !shared {
                    facts.unshared = Some(at);
                }
                if self.in_a_frame(f, data.value, frame, 0) {
                    facts.local = Some(at);
                }
                facts
            }
            "func.call" => {
                let Some(callee) = self.callee(op) else { return Facts::unknown(at) };
                if self.threads.says(callee, "assume_shareable") {
                    return Facts::default();
                }
                let args: Vec<ValueId> = self.module.op(op).operands.iter().map(|u| u.value).collect();
                let mut inner = frame.to_vec();
                inner.push((f, args));
                let mut facts = Facts::default();
                let mut returns = false;
                for ret in ops_under(self.module, callee) {
                    if self.name(ret) != "func.return" {
                        continue;
                    }
                    let Some(value) = self.module.op(ret).operands.first() else { continue };
                    returns = true;
                    facts.join(self.handle(callee, value.value, at, &inner, depth + 1));
                }
                if !returns {
                    facts.join(Facts::unknown(at));
                }
                facts
            }
            "llvm.load" => {
                let source = self.module.op(op).operands[0].value;
                // a handle read back from a context
                if let Some(&(object, offset)) = function.objects.places.get(&source) {
                    return match HANDLES.iter().position(|h| h.1 == offset) {
                        Some(field) => self.node(f, object, field, op, depth + 1),
                        None => Facts::unknown(at),
                    };
                }
                // or from a local slot nothing else is given
                self.slot(f, source, at, frame, depth)
            }
            _ => Facts::unknown(at),
        }
    }

    /// What the local slot `slot` of `f` may hold: every handle stored into it, when nothing else can write it.
    fn slot(&self, f: OpId, slot: ValueId, at: OpId, frame: Frame<'_>, depth: u32) -> Facts {
        let objects = &self.funcs[&f].objects;
        if self.def_op(slot).is_none_or(|d| self.name(d) != "llvm.alloca") {
            return Facts::unknown(at);
        }
        let mut facts = Facts::default();
        let mut stored = false;
        for &op in &objects.ops {
            for (i, u) in self.module.op(op).operands.iter().enumerate() {
                if u.value != slot {
                    continue;
                }
                match (self.name(op), i) {
                    ("llvm.load", 0) => {}
                    ("llvm.store", 1) => {
                        stored = true;
                        facts.join(self.handle(f, self.module.op(op).operands[0].value, at, frame, depth + 1));
                    }
                    _ => return Facts::unknown(at),
                }
            }
        }
        if !stored {
            facts.join(Facts::unknown(at));
        }
        facts
    }

    /// Whether the pointer `v` of `f` may point into a function's frame.
    fn in_a_frame(&self, f: OpId, v: ValueId, frame: Frame<'_>, depth: u32) -> bool {
        if depth > 16 {
            return true;
        }
        let Some(function) = self.funcs.get(&f) else { return true };
        if let Some(i) = function.params.iter().position(|&p| p == v) {
            return match frame.split_last() {
                Some(((caller, args), rest)) => args.get(i).is_none_or(|&a| self.in_a_frame(*caller, a, rest, depth + 1)),
                None => true,
            };
        }
        let Some(op) = self.def_op(v) else { return true };
        match self.name(op) {
            "llvm.mlir.addressof" | "llvm.mlir.zero" | "llvm.inttoptr" => false,
            // a value of no size is the same wherever it is (the heap, the default scratch allocator)
            "llvm.alloca" => match self.attr(op, "elem_type") {
                Some(AttrValue::Type(t, _)) => !self.empty(*t, 0),
                _ => true,
            },
            "llvm.getelementptr" => self.in_a_frame(f, self.module.op(op).operands[0].value, frame, depth + 1),
            _ => true,
        }
    }

    fn empty(&self, ty: TypeId, depth: u32) -> bool {
        depth < 8
            && matches!(self.ctx.get_type(ty.base()), Some(Type::Struct { fields, .. }) if fields.iter().all(|f| self.empty(f.ty, depth + 1)))
    }

    /// Carries facts down the call graph until nothing changes: it ends because a fact is only ever set, never cleared.
    fn flow(&mut self) {
        loop {
            let mut changed = false;
            let funcs: Vec<OpId> = self.threads.functions().filter(|f| self.funcs.contains_key(f)).collect();
            for f in funcs {
                let ops = self.funcs[&f].objects.ops.clone();
                for op in ops {
                    if !matches!(self.name(op), "func.call" | "func.call_indirect" | "dyn.call") {
                        continue;
                    }
                    let (targets, skip) = self.targets(op);
                    if targets.is_empty() {
                        continue;
                    }
                    let operands: Vec<ValueId> = self.module.op(op).operands.iter().map(|u| u.value).collect();
                    let object = operands.last().and_then(|v| self.funcs[&f].objects.places.get(v)).map(|p| p.0);
                    let given: Option<[Facts; 2]> = object.map(|o| [self.node(f, o, 0, op, 0), self.node(f, o, 1, op, 0)]);
                    let handles: Vec<(usize, Facts)> = operands
                        .iter()
                        .enumerate()
                        .skip(skip)
                        .filter(|&(_, &v)| self.threads.is_handle_ty(self.module.value(v).ty))
                        .map(|(i, &v)| (i - skip, self.handle(f, v, op, &[], 0)))
                        .collect();
                    for target in targets {
                        if let Some(given) = given
                            && self.threads.takes_context(target)
                        {
                            let node = self.incoming.entry(target).or_default();
                            for (into, from) in node.iter_mut().zip(given) {
                                changed |= into.join(from);
                            }
                        }
                        for &(i, facts) in &handles {
                            changed |= self.arguments.entry((target, i)).or_default().join(facts);
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn findings(&self) -> Vec<Finding> {
        let mut found = Vec::new();
        for func in self.threads.functions() {
            // (what a spawning function calls is the library's own, checked where it is called)
            if !self.funcs.contains_key(&func) || self.threads.says(func, "spawns_thread") {
                continue;
            }
            let function = &self.funcs[&func];
            for &call in &function.objects.ops {
                if self.name(call) != "func.call" {
                    continue;
                }
                let Some(spawn) = self.callee(call).filter(|&c| self.threads.says(c, "spawns_thread")) else { continue };
                let uses = self.threads.uses(spawn);
                let joined = self.threads.says(spawn, "joins_thread");
                let object = self.module.op(call).operands.last().and_then(|u| function.objects.places.get(&u.value)).map(|p| p.0);
                for (field, &(name, _)) in HANDLES.iter().enumerate() {
                    if !uses[field] {
                        continue;
                    }
                    let facts = object.map_or_else(|| Facts::unknown(call), |o| self.node(func, o, field, call, 0));
                    let wrong = facts
                        .unshared
                        .map(|at| (Why::Unshared, at))
                        .or_else(|| facts.local.filter(|_| !joined).map(|at| (Why::Local, at)))
                        .or_else(|| facts.unknown.map(|at| (Why::Unknown, at)));
                    if let Some((why, given)) = wrong {
                        found.push(Finding { func, call, field: name, why, given });
                        break;
                    }
                }
            }
        }
        found
    }
}

/// The calls of `module` that start a thread with a handle it may not have.
pub(crate) fn check(module: &Module, ctx: &Context) -> Vec<Finding> {
    let threads = Threads::new(module, ctx);
    // the program is judged as it was written: a module `rls` has rewritten was checked before it was
    if !threads.functions().any(|f| threads.says(f, "spawns_thread")) || threads.functions().any(|f| threads.result_slots(f) > 0) {
        return Vec::new();
    }
    let mut tree = Tree::new(module, ctx, &threads);
    tree.flow();
    tree.findings()
}
