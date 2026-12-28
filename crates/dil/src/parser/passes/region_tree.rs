//! The region tree (`regions.md`, section 7.0): what each region holds, and what may be done with it.
//!
//! A region is serial (a context split: a version of the context), unordered (a task, interleaving where it suspends) or parallel (a
//! thread). An allocator may be reset only in the region that made it, once nothing it was handed to is running; a parallel region
//! must also be handed only what is `Send + Sync` and outlives it.
//!
//! A node is a context version: the one a function is called with, and each copy an assignment makes. For its `allocator`,
//! `temp` and chain of `user` data a node knows [`Facts`]: whether the allocator behind it cannot be shared between threads, lives in some function's
//! frame, or cannot be told, each with the op that gave it. A callee cannot change its caller's context, so facts only flow down: the node a
//! function is called with is the union over its callers, and nothing is duplicated. `Dyn` parameters take the union of the arguments.
//!
//! A handle is followed back to the `struct.make` that paired its data with a vtable; the vtable global says `thread = "send,sync"`. At a
//! call of a function that `spawns_thread`, every handle the thread uses must be shareable and known, and unless the thread `joins_thread`
//! before its scope ends, not in a frame. What cannot be followed is an error, which `assumeShareable` (`@semantics(assume_shareable)`)
//! answers.

use std::cell::OnceCell;
use std::collections::BTreeSet;

use ahash::{AHashMap, AHashSet};
use dark_lang_common::value_store::IdentifierId;

use crate::parser::{
    dialects::dyn_::{slot_of, trait_of},
    ir::{
        attr::AttrValue,
        context::Context,
        loc::TokenSpanIndex,
        ids::{OpId, TypeId, ValueId},
        module::Module,
        types::Type,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassLoc, PassResult},
    passes::{forward_context::Objects, place_infer, place_tree, threads::Threads},
    report as rep,
    rewrite::Matchers,
    verify::declared_returns,
};

/// The handles of a `Context` a thread is given: each one's name and byte offset (`allocator` is first, a `Dyn` is two pointers).
pub(crate) const HANDLES: [(&str, usize); 2] = [("allocator", 0), ("temp", 16)];

/// How a region a call starts is ordered against the code that started it. A context split is the third kind, serial: it is a
/// version of the context, and nothing runs beside it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::parser::passes) enum Region {
    /// A task: on the same thread, interleaving where either suspends.
    Unordered,
    /// A detached task: interleaving, never joined in the caller, requires Static + Send + Sync.
    Detached,
    /// A thread: at the same time.
    Parallel,
}

/// An allocator that cannot be traced to where it was made (captured by a closure, read out of data): every region takes it to be
/// another's, and the same as any other such.
pub(in crate::parser::passes) const ELSEWHERE: OpId = OpId::INVALID;

/// The index of `user` among the fields of a context a node knows about (the handles come first).
const USER: usize = 2;

/// The byte offsets of those fields.
pub(in crate::parser::passes) const OFFSETS: [usize; 3] = [HANDLES[0].1, HANDLES[1].1, 32];

/// What a value holds: a handle, a chain of user data, or an erased view of one value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Handle,
    Chain,
    View,
}

/// What is wrong with a field, as far as threads go: nothing, when every part is empty. Each names the op that made it so.
#[derive(Clone, Default)]
pub(in crate::parser::passes) struct Facts {
    /// The type is not `Send + Sync`.
    pub(in crate::parser::passes) unshared: Option<OpId>,
    /// The allocator is in some function's frame.
    pub(in crate::parser::passes) local: Option<OpId>,
    /// The type cannot be told.
    pub(in crate::parser::passes) unknown: Option<OpId>,
    /// The types a chain of user data holds, by the symbol of their type information.
    pub(in crate::parser::passes) holds: Vec<(IdentifierId, OpId)>,
    /// The types a chain holds on every path to it; `None` while no path is known.
    pub(in crate::parser::passes) surely: Option<Vec<IdentifierId>>,
    /// The allocators a handle may be: the slot each was made in. A default one has none, and each task has its own.
    pub(in crate::parser::passes) objects: Vec<OpId>,
    /// While a function is summarized: which of what it is given this may be (bit 0 and 1 the context's handles, then its parameters).
    pub(in crate::parser::passes) from: u64,
}

impl Facts {
    fn unknown(at: OpId) -> Self {
        Self { unknown: Some(at), surely: Some(Vec::new()), ..Self::default() }
    }

    /// Why a thread may not be given this handle; `outlives` when it may outlive the one that starts it.
    fn wrong(&self, outlives: bool) -> Option<(Why, OpId)> {
        self.unshared
            .map(|at| (Why::Unshared, at))
            .or_else(|| self.local.filter(|_| outlives).map(|at| (Why::Local, at)))
            .or_else(|| self.unknown.map(|at| (Why::Unknown, at)))
    }

    /// Adds what `other` knows, and says whether that was anything new.
    fn join(&mut self, other: &Facts) -> bool {
        let mut changed = other.from & !self.from != 0;
        self.from |= other.from;
        for (into, from) in [(&mut self.unshared, other.unshared), (&mut self.local, other.local), (&mut self.unknown, other.unknown)] {
            if into.is_none() && from.is_some() {
                *into = from;
                changed = true;
            }
        }
        for &(ty, at) in &other.holds {
            if !self.holds.iter().any(|h| h.0 == ty) {
                self.holds.push((ty, at));
                changed = true;
            }
        }
        for &object in &other.objects {
            if !self.objects.contains(&object) {
                self.objects.push(object);
                changed = true;
            }
        }
        match (&mut self.surely, &other.surely) {
            (_, None) => {}
            (into @ None, Some(_)) => {
                into.clone_from(&other.surely);
                changed = true;
            }
            (Some(into), Some(from)) => {
                let before = into.len();
                into.retain(|t| from.contains(t));
                changed |= into.len() != before;
            }
        }
        changed
    }
}

/// Why a thread may not be given a handle of its context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    Unshared,
    Local,
    Unknown,
    /// A chain of user data holds a value the thread looks for, of a type it may not be given.
    Bound,
    /// A chain of user data is asked for a value that not every path has put there.
    Missing,
    /// A task resets an allocator it did not make.
    ResetInTask,
    /// An allocator tasks were handed is reset while they may be running.
    ResetWhileShared,
    /// What a task or thread returns may point into its scratch memory, which ends with it.
    ScratchResult,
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
type Frame<'f> = &'f [(OpId, Vec<ValueId>, OpId)];

pub(in crate::parser::passes) struct Function<'t, 'a> {
    pub(in crate::parser::passes) objects: Objects<'t, 'a>,
    pub(in crate::parser::passes) params: Vec<ValueId>,
}

pub(in crate::parser::passes) struct Tree<'t, 'a> {
    pub(in crate::parser::passes) module: &'a Module,
    pub(in crate::parser::passes) ctx: &'a Context,
    pub(in crate::parser::passes) threads: &'t Threads<'a>,
    pub(in crate::parser::passes) funcs: AHashMap<OpId, Function<'t, 'a>>,
    /// The functions a `dyn.call` of a trait and slot can reach.
    slots: AHashMap<(String, u32), Vec<OpId>>,
    /// The functions whose address is taken.
    taken: Vec<OpId>,
    /// What each indirect call asked about so far reaches: finding it goes through every function whose address is taken.
    indirect: std::cell::RefCell<AHashMap<OpId, Vec<OpId>>>,
    /// The functions a thread starts in: the context they make from what they are given is the one the spawn was checked for.
    entries: AHashSet<OpId>,
    /// The types of a chain of user data and of an erased view, when the module adds to a chain at all.
    chain_types: Option<(TypeId, TypeId)>,
    /// The node each function is called with.
    pub(in crate::parser::passes) incoming: AHashMap<OpId, [Facts; 3]>,
    /// The functions facts are carried through: all of them, but for a summary only what the function summarized reaches.
    scope: Option<AHashSet<OpId>>,
    /// What each handle, chain and view parameter is given.
    pub(in crate::parser::passes) arguments: AHashMap<(OpId, usize), Facts>,
}

impl<'t, 'a> Tree<'t, 'a> {
    pub(in crate::parser::passes) fn new(module: &'a Module, ctx: &'a Context, threads: &'t Threads<'a>) -> Self {
        let mut tree = Tree {
            module,
            ctx,
            threads,
            funcs: AHashMap::new(),
            slots: AHashMap::new(),
            taken: Vec::new(),
            indirect: Default::default(),
            entries: AHashSet::new(),
            chain_types: None,
            scope: None,
            incoming: AHashMap::new(),
            arguments: AHashMap::new(),
        };
        for f in threads.functions() {
            let Some(entry) = module.op(f).regions.first().and_then(|&r| module.region(r).blocks.first().copied()) else { continue };
            let params = module.block(entry).args.to_vec();
            tree.funcs.insert(f, Function { objects: Objects::of(threads, module, f), params });
        }
        let ptr = 8;
        for op in threads.globals() {
            let Some(AttrValue::Str(name, _)) = tree.attr(op, "vtable_trait") else { continue };
            let name = module.get_string(*name).to_owned();
            let Some(AttrValue::List(relocs, _)) = tree.attr(op, "relocs") else { continue };
            for reloc in relocs {
                let AttrValue::Dict(items, _) = reloc else { continue };
                let (mut offset, mut target) = (None, None);
                for (key, value) in items {
                    // (read from text, a number carries its type)
                    let value = match ctx.get_attr(*value) {
                        Some(AttrValue::Typed { value, .. }) => ctx.get_attr(*value),
                        other => other,
                    };
                    match (module.get_string(*key), value) {
                        ("offset", Some(AttrValue::Int(v, _))) => offset = module.get_int(*v).and_then(|v| u32::try_from(v).ok()),
                        ("symbol", Some(AttrValue::SymbolRef(path, _))) => target = threads.resolve(op, path),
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
                    && let Some(target) = threads.named(op, "value")
                {
                    tree.taken.push(target);
                }
            }
            if threads.says(f, "spawns_thread") {
                tree.entries.extend(threads.thread_entries(f));
            }
            if threads.says(f, "user_with")
                && let Some(params) = tree.funcs.get(&f).map(|x| x.params.clone())
                && let [_, view, ..] = params[..]
                && let Some(AttrValue::Type(sig, _)) = tree.attr(f, "function_type")
                && let Some(Type::Func(sig)) = ctx.get_type(sig.base())
                && let Some(chain) = sig.outputs.first()
            {
                tree.chain_types = Some((chain.base(), module.value(view).ty.base()));
            }
        }
        tree
    }

    pub(in crate::parser::passes) fn attr(&self, op: OpId, key: &str) -> Option<&'a AttrValue> {
        Matchers::new(self.module, self.ctx).attr(op, key)
    }

    pub(in crate::parser::passes) fn name(&self, op: OpId) -> &'a str {
        self.module.get_string(self.module.op(op).name)
    }

    pub(in crate::parser::passes) fn def_op(&self, v: ValueId) -> Option<OpId> {
        match self.module.value(v).def {
            ValueDef::OpResult { op } => Some(op),
            _ => None,
        }
    }

    pub(in crate::parser::passes) fn callee(&self, call: OpId) -> Option<OpId> {
        self.threads.named(call, "callee")
    }

    /// Whether the signature of `target`, parameters and results, is that of the indirect call `call` (whose first operand is the
    /// function called).
    fn same_signature(&self, call: OpId, target: OpId) -> bool {
        let Some(f) = self.funcs.get(&target) else { return false };
        let data = self.module.op(call);
        let of = |v: ValueId| self.module.value(v).ty.base();
        let params = data.operands.len() == f.params.len() + 1 && data.operands.iter().skip(1).zip(&f.params).all(|(u, &p)| of(u.value) == of(p));
        // (a function that does not say what it returns is taken to return what is asked)
        let results = || {
            self.module.op(target).regions.first().and_then(|&r| declared_returns(self.module, self.ctx, r)).is_none_or(|returns| {
                returns.len() == data.results.len() && returns.iter().zip(&data.results).all(|(t, &(r, _))| t.base() == of(r))
            })
        };
        params && results()
    }

    /// The functions the call `op` can reach, and where their parameters start among its operands.
    pub(in crate::parser::passes) fn targets(&self, op: OpId) -> (Vec<OpId>, usize) {
        match self.name(op) {
            "func.call" => (self.callee(op).into_iter().collect(), 0),
            // a resumed function goes on with the context it had: the runtime restores it, which adds nothing
            "func.call_indirect" if self.owner(op).is_some_and(|f| self.threads.says(f, "resumes")) => (Vec::new(), 1),
            // (a call of what drops a closure environment reaches only such functions, and no other call does)
            "func.call_indirect" => {
                if let Some(found) = self.indirect.borrow().get(&op) {
                    return (found.clone(), 1);
                }
                let drops = self.attr(op, "env_drop").is_some();
                let reached = self.taken.iter().copied().filter(|&t| self.attr(t, "env_drop").is_some() == drops && self.same_signature(op, t));
                let reached: Vec<OpId> = reached.collect();
                self.indirect.borrow_mut().insert(op, reached.clone());
                (reached, 1)
            }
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

    /// The node of the context object `object` (of `f`), as it is at `at`, for the field `field`.
    fn node(&self, f: OpId, object: ValueId, field: usize, at: OpId, depth: u32) -> Facts {
        let Some(function) = self.funcs.get(&f) else { return Facts::unknown(at) };
        let objects = &function.objects;
        if objects.incoming == Some(object) {
            return self.incoming.get(&f).map_or_else(Facts::default, |n| n[field].clone());
        }
        if depth > 24 || objects.escaped.contains(&object) {
            return Facts::unknown(at);
        }
        // the last write that comes before on every path, and every write that may have come on some path
        let mut last = None;
        let mut facts = Facts::default();
        for write in objects.writes(object, OFFSETS[field]) {
            if objects.dom.properly_dominates(self.module, write, at) {
                last = Some(write);
            } else if write != at && objects.may_come_before(write, at) {
                facts.join(&self.written(f, write, field, depth));
            }
        }
        match last {
            Some(write) => {
                facts.join(&self.written(f, write, field, depth));
            }
            None => {
                facts.join(&Facts::unknown(at));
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
            _ if self.entries.contains(&f) => self.incoming.get(&f).map_or_else(Facts::default, |n| n[field].clone()),
            _ => Facts::unknown(at),
        };
        match self.name(write) {
            "llvm.store" => {
                let value = operands[0].value;
                let whole = objects.places.get(&operands[1].value).is_some_and(|p| p.1 == 0);
                if !whole || self.threads.is_handle_ty(self.module.value(value).ty) {
                    return self.field_value(field, f, value, write, &[], depth + 1);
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
                        Some(u) => self.field_value(field, f, u.value, write, &[], depth + 1),
                        None => Facts::unknown(write),
                    },
                    _ => Facts::unknown(write),
                }
            }
            "llvm.intr.memcpy" | "llvm.intr.memmove" => copied(operands[1].value, write),
            _ => Facts::unknown(write),
        }
    }

    /// What `v`, put in the field `field` of a context, is.
    fn field_value(&self, field: usize, f: OpId, v: ValueId, at: OpId, frame: Frame<'_>, depth: u32) -> Facts {
        let kind = if field == USER { Kind::Chain } else { Kind::Handle };
        self.value(kind, f, v, at, frame, depth)
    }

    fn value(&self, kind: Kind, f: OpId, v: ValueId, at: OpId, frame: Frame<'_>, depth: u32) -> Facts {
        if depth > 24 {
            return Facts::unknown(at);
        }
        let Some(function) = self.funcs.get(&f) else { return Facts::unknown(at) };
        if let Some(i) = function.params.iter().position(|&p| p == v) {
            return match frame.split_last() {
                Some(((caller, args, call), rest)) => {
                    args.get(i).map_or_else(|| Facts::unknown(at), |&a| self.value(kind, *caller, a, *call, rest, depth + 1))
                }
                None => self.arguments.get(&(f, i)).cloned().unwrap_or_default(),
            };
        }
        let Some(op) = self.def_op(v) else { return Facts::unknown(at) };
        match self.name(op) {
            "struct.make" => match kind {
                Kind::Handle => self.made_handle(f, op, at, frame),
                Kind::View => match self.type_of_view(op) {
                    Some(ty) => Facts { holds: vec![(ty, at)], ..Facts::default() },
                    None => Facts::unknown(at),
                },
                Kind::Chain => Facts::unknown(at),
            },
            "func.call" => {
                let Some(callee) = self.callee(op) else { return Facts::unknown(at) };
                if self.threads.says(callee, "user_empty") || (kind == Kind::Chain && self.threads.says(callee, "assume_shareable")) {
                    return Facts { surely: Some(Vec::new()), ..Facts::default() };
                }
                if self.threads.says(callee, "assume_shareable") {
                    return Facts::default();
                }
                if self.threads.says(callee, "lives_forever") {
                    let mut facts = self
                        .module
                        .op(op)
                        .operands
                        .first()
                        .map_or_else(Facts::default, |u| self.value(kind, f, u.value, op, frame, depth + 1));
                    facts.local = None;
                    return facts;
                }
                let args: Vec<ValueId> = self.module.op(op).operands.iter().map(|u| u.value).collect();
                if self.threads.says(callee, "user_with") {
                    let [link, view, ..] = args[..] else { return Facts::unknown(at) };
                    let mut facts = self.read(Kind::Chain, f, link, op, frame, depth + 1);
                    let added = self.value(Kind::View, f, view, op, frame, depth + 1);
                    let surely = match (facts.surely.take(), added.holds.as_slice()) {
                        (Some(mut before), [(ty, _)]) if added.unknown.is_none() => {
                            before.push(*ty);
                            Some(before)
                        }
                        (before, _) => before,
                    };
                    facts.join(&added);
                    facts.surely = surely;
                    return facts;
                }
                let mut inner = frame.to_vec();
                inner.push((f, args, op));
                let mut facts = Facts::default();
                let mut returns = false;
                for ret in ops_under(self.module, callee) {
                    if self.name(ret) != "func.return" {
                        continue;
                    }
                    let Some(value) = self.module.op(ret).operands.first() else { continue };
                    returns = true;
                    facts.join(&self.value(kind, callee, value.value, at, &inner, depth + 1));
                }
                if !returns {
                    facts.join(&Facts::unknown(at));
                }
                facts
            }
            // read back from a context, or from a local slot nothing else is given
            "llvm.load" => self.read(kind, f, self.module.op(op).operands[0].value, op, frame, depth),
            _ => Facts::unknown(at),
        }
    }

    /// What is read through `source` at `at`: a field of a context, or a local slot.
    fn read(&self, kind: Kind, f: OpId, source: ValueId, at: OpId, frame: Frame<'_>, depth: u32) -> Facts {
        match self.funcs[&f].objects.places.get(&source) {
            Some(&(object, offset)) => match OFFSETS.iter().position(|&o| o == offset) {
                Some(field) if (field == USER) == (kind == Kind::Chain) && kind != Kind::View => {
                    self.node(f, object, field, at, depth + 1)
                }
                // (a slot holding a chain or a view is a place of its own, at its start)
                _ if offset == 0 && kind != Kind::Handle => self.slot(kind, f, source, at, frame, depth),
                _ => Facts::unknown(at),
            },
            None => self.slot(kind, f, source, at, frame, depth),
        }
    }

    /// The symbol of the type information an erased view made by `op` names.
    fn type_of_view(&self, op: OpId) -> Option<IdentifierId> {
        let info = self.module.op(op).operands.get(1)?.value;
        self.global_of(info)
    }

    /// The global itself, where `v` is its address.
    fn global_named_by(&self, v: ValueId) -> Option<OpId> {
        let op = self.def_op(v).filter(|&d| self.name(d) == "llvm.mlir.addressof")?;
        match self.attr(op, "global_name")? {
            AttrValue::SymbolRef(path, _) => self.threads.resolve(op, path),
            _ => None,
        }
    }

    fn global_of(&self, v: ValueId) -> Option<IdentifierId> {
        let op = self.def_op(v).filter(|&d| self.name(d) == "llvm.mlir.addressof")?;
        match self.attr(op, "global_name")? {
            AttrValue::SymbolRef(path, _) => path.last().copied(),
            _ => None,
        }
    }

    /// What the call of the handle-pairing `struct.make` `op` of `f` is.
    fn made_handle(&self, f: OpId, op: OpId, at: OpId, frame: Frame<'_>) -> Facts {
        let operands = &self.module.op(op).operands;
        let (Some(data), Some(vtable)) = (operands.first(), operands.get(1)) else { return Facts::unknown(at) };
        let shared = self.global_named_by(vtable.value).map(|global| {
            match self.attr(global, "thread") {
                Some(AttrValue::Str(s, _)) => {
                    let marks = self.module.get_string(*s);
                    marks.split(',').any(|m| m == "send") && marks.split(',').any(|m| m == "sync")
                }
                _ => false,
            }
        });
        let Some(shared) = shared else { return Facts::unknown(at) };
        let mut facts = Facts::default();
        if !shared {
            facts.unshared = Some(at);
        }
        if self.in_a_frame(f, data.value, frame, 0) {
            facts.local = Some(at);
        }
        match self.objects_of(f, data.value, frame, 0) {
            Some(objects) => facts.objects = objects,
            None if facts.unknown.is_none() => facts.objects = vec![ELSEWHERE],
            None => {}
        }
        facts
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
                    Some(u) => facts.join(&self.field_value(field, callee, u.value, call, &[], depth + 1)),
                    None => facts.join(&Facts::unknown(call)),
                },
                Some((load, "llvm.load")) => {
                    let source = self.module.op(load).operands[0].value;
                    match self.funcs.get(&callee).and_then(|c| c.objects.places.get(&source)) {
                        Some(&(from, 0)) => facts.join(&self.node(callee, from, field, load, depth + 1)),
                        _ => facts.join(&Facts::unknown(call)),
                    }
                }
                _ => facts.join(&Facts::unknown(call)),
            };
        }
        facts
    }

    /// What the local slot `slot` of `f` may hold: everything stored into it, when nothing else can write it.
    fn slot(&self, kind: Kind, f: OpId, slot: ValueId, at: OpId, frame: Frame<'_>, depth: u32) -> Facts {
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
                        facts.join(&self.value(kind, f, self.module.op(op).operands[0].value, at, frame, depth + 1));
                    }
                    // a link put in front of this one reads it
                    ("func.call", 0) if self.callee(op).is_some_and(|c| self.threads.says(c, "user_with")) => {}
                    ("func.call", _) if self.threads.reads_only(op, i) => {}
                    _ => return Facts::unknown(at),
                }
            }
        }
        if !stored {
            facts.join(&Facts::unknown(at));
        }
        facts
    }

    /// The type the instance `f` searches a chain for, and whether it may be handed between threads.
    fn searched(&self, f: OpId) -> Option<(IdentifierId, bool)> {
        let mut ty = None;
        let mut shared = true;
        for op in ops_under(self.module, f) {
            if self.name(op) != "func.call" {
                continue;
            }
            let Some(callee) = self.callee(op) else { continue };
            if self.threads.says(callee, "user_search") {
                ty = self.module.op(op).operands.first().and_then(|u| self.global_of(u.value));
            }
            shared &= !self.threads.says(callee, "user_bound");
        }
        Some((ty?, shared))
    }

    /// The types the thread started by `spawn` searches for that it may not be given.
    fn searches_of(&self, mut todo: Vec<OpId>) -> AHashSet<String> {
        let mut seen: AHashSet<OpId> = todo.iter().copied().collect();
        let mut found = AHashSet::new();
        while let Some(f) = todo.pop() {
            found.extend(self.listed(f, SEARCHES));
            let Some(function) = self.funcs.get(&f) else { continue };
            if let Some((ty, false)) = self.searched(f) {
                found.insert(self.module.get_ident(ty).to_owned());
            }
            for &op in &function.objects.ops {
                let mut next = match self.name(op) {
                    "func.call" | "func.call_indirect" | "dyn.call" => self.targets(op).0,
                    "func.constant" => self.threads.named(op, "value").into_iter().collect(),
                    _ => continue,
                };
                // a scoped thread it starts is handed the same chain
                let nested: Vec<OpId> = next
                    .iter()
                    .filter(|&&t| self.threads.says(t, "joins_thread"))
                    .flat_map(|&t| self.threads.thread_entries(t))
                    .collect();
                next.extend(nested);
                todo.extend(next.into_iter().filter(|&t| seen.insert(t)));
            }
        }
        found
    }

    /// Whether the pointer `v` of `f` may point into a function's frame.
    fn in_a_frame(&self, f: OpId, v: ValueId, frame: Frame<'_>, depth: u32) -> bool {
        if depth > 16 {
            return true;
        }
        let Some(function) = self.funcs.get(&f) else { return true };
        if let Some(i) = function.params.iter().position(|&p| p == v) {
            return match frame.split_last() {
                Some(((caller, args, _), rest)) => args.get(i).is_none_or(|&a| self.in_a_frame(*caller, a, rest, depth + 1)),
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
            "func.call" => self
                .callee(op)
                .is_none_or(|c| !self.threads.says(c, "lives_forever") && !self.threads.says(c, "assume_shareable")),
            _ => true,
        }
    }

    pub(in crate::parser::passes) fn empty(&self, ty: TypeId, depth: u32) -> bool {
        depth < 8
            && matches!(self.ctx.get_type(ty.base()), Some(Type::Struct { fields, .. }) if fields.iter().all(|f| self.empty(f.ty, depth + 1)))
    }

    /// The node the call `op` of `f` passes on, when it passes a context.
    pub(in crate::parser::passes) fn given(&self, f: OpId, op: OpId) -> Option<[Facts; 3]> {
        let context = self.threads.context_argument(op)?;
        let object = self.funcs[&f].objects.places.get(&context)?.0;
        Some(std::array::from_fn(|field| self.node(f, object, field, op, 0)))
    }

    fn enter(&mut self, f: OpId, given: &[Facts; 3]) -> bool {
        let node = self.incoming.entry(f).or_default();
        let mut changed = false;
        for (into, from) in node.iter_mut().zip(given) {
            changed |= into.join(from);
        }
        changed
    }

    /// The slots the pointer `v` of `f` may point into, none for a global or a value of no size; `None` when it cannot be told.
    fn objects_of(&self, f: OpId, v: ValueId, frame: Frame<'_>, depth: u32) -> Option<Vec<OpId>> {
        if depth > 16 {
            return None;
        }
        let function = self.funcs.get(&f)?;
        if let Some(i) = function.params.iter().position(|&p| p == v) {
            let ((caller, args, _), rest) = frame.split_last()?;
            return self.objects_of(*caller, *args.get(i)?, rest, depth + 1);
        }
        let op = self.def_op(v)?;
        match self.name(op) {
            "llvm.mlir.zero" | "llvm.inttoptr" => Some(Vec::new()),
            // a global is one object for everyone who names it
            "llvm.mlir.addressof" => {
                let empty = self.global_named_by(v).and_then(|g| self.attr(g, "global_type")).is_some_and(|a| {
                    matches!(a, AttrValue::Type(t, _) if self.empty(*t, 0))
                });
                Some(if empty { Vec::new() } else { vec![op] })
            }
            "llvm.alloca" => match self.attr(op, "elem_type") {
                Some(AttrValue::Type(t, _)) if self.empty(*t, 0) => Some(Vec::new()),
                _ => Some(vec![op]),
            },
            "llvm.getelementptr" => self.objects_of(f, self.module.op(op).operands[0].value, frame, depth + 1),
            // the data of a handle
            "struct.extract" | "llvm.extractvalue" => {
                let handle = self.module.op(op).operands.first()?.value;
                let facts = self.value(Kind::Handle, f, handle, op, frame, depth + 1);
                facts.unknown.is_none().then_some(facts.objects)
            }
            "func.call" => {
                let callee = self.callee(op)?;
                let args: Vec<ValueId> = self.module.op(op).operands.iter().map(|u| u.value).collect();
                let mut inner = frame.to_vec();
                inner.push((f, args, op));
                let mut all = Vec::new();
                for ret in ops_under(self.module, callee) {
                    if self.name(ret) == "func.return" {
                        all.extend(self.objects_of(callee, self.module.op(ret).operands.first()?.value, &inner, depth + 1)?);
                    }
                }
                Some(all)
            }
            _ => None,
        }
    }

    /// The function `op` is in.
    pub(in crate::parser::passes) fn owner(&self, mut op: OpId) -> Option<OpId> {
        loop {
            let block = self.module.op(op).parent;
            if !block.is_valid() || block == self.module.module_block() {
                return None;
            }
            op = self.module.region(self.module.block(block).parent).parent;
            if self.name(op) == "func.func" {
                return Some(op);
            }
        }
    }

    /// The kind of region a call of `f` starts, if it starts one.
    pub(in crate::parser::passes) fn region_of(&self, f: OpId) -> Option<Region> {
        if self.threads.says(f, "spawns_task") {
            Some(Region::Unordered)
        } else if self.threads.says(f, "spawns_detached") {
            Some(Region::Detached)
        } else {
            self.threads.says(f, "spawns_thread").then_some(Region::Parallel)
        }
    }

    /// Carries facts down the call graph until nothing changes: it ends because a fact is only ever set, never cleared.
    fn flow(&mut self) {
        loop {
            let mut changed = false;
            let funcs: Vec<OpId> = self
                .threads
                .functions()
                .filter(|f| self.funcs.contains_key(f) && self.scope.as_ref().is_none_or(|s| s.contains(f)))
                .collect();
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
                    let given = self.given(f, op);
                    let values: Vec<(usize, Facts)> = operands
                        .iter()
                        .enumerate()
                        .skip(skip)
                        .filter_map(|(i, &v)| {
                            let ty = self.module.value(v).ty;
                            let kind = match self.chain_types {
                                _ if self.threads.is_handle_ty(ty) => Kind::Handle,
                                Some((chain, _)) if ty.base() == chain => Kind::Chain,
                                Some((_, view)) if ty.base() == view => Kind::View,
                                _ => return None,
                            };
                            Some((i - skip, self.value(kind, f, v, op, &[], 0)))
                        })
                        .collect();
                    for target in targets {
                        if let Some(given) = &given {
                            if self.threads.takes_context(target) {
                                changed |= self.enter(target, given);
                            }
                            // the thread starts with what its starter has, but for the chain when it may outlive it
                            if self.threads.says(target, "spawns_thread") {
                                let mut handed = given.clone();
                                if !self.threads.says(target, "joins_thread") {
                                    handed[USER] = Facts { surely: Some(Vec::new()), ..Facts::default() };
                                }
                                for entry in self.threads.thread_entries(target) {
                                    changed |= self.enter(entry, &handed);
                                }
                            }
                        }
                        for (i, facts) in &values {
                            changed |= self.arguments.entry((target, *i)).or_default().join(facts);
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// What is wrong with starting a thread by calling `spawn` at `call`, if anything: the first field that is.
    fn spawn_finding(&self, func: OpId, call: OpId, spawn: OpId) -> Option<Finding> {
        let finding = |field, why, given| Some(Finding { func, call, field, why, given });
        // (a structured task runs on its starter's thread: what it may do with what it was handed is a matter of order only;
        // a detached task or a thread requires Static + Send + Sync)
        let region = self.region_of(spawn);
        if !matches!(region, Some(Region::Parallel | Region::Detached)) {
            return None;
        }
        let entries = self.threads.entries(call, spawn);
        let uses = self.threads.uses(entries.clone());
        let joined = region == Some(Region::Parallel) && self.threads.says(spawn, "joins_thread");
        let given = self.given(func, call);
        for (field, &(name, _)) in HANDLES.iter().enumerate() {
            if !uses[field] {
                continue;
            }
            let facts = given.as_ref().map_or_else(|| Facts::unknown(call), |g| g[field].clone());
            if let Some((why, at)) = facts.wrong(!joined) {
                return finding(name, why, at);
            }
        }
        // a thread that may outlive its starter is handed no user data
        if !joined {
            return None;
        }
        let searched = self.searches_of(entries);
        if searched.is_empty() {
            return None;
        }
        let facts = given.map_or_else(|| Facts::unknown(call), |g| g[USER].clone());
        if let Some(&(_, at)) = facts.holds.iter().find(|h| searched.contains(self.module.get_ident(h.0))) {
            return finding("user", Why::Bound, at);
        }
        facts.unknown.and_then(|at| finding("user", Why::Unknown, at))
    }

    /// Whether the value `require` (called at `call`) asks a chain for may be missing from it.
    fn require_finding(&self, func: OpId, call: OpId, require: OpId) -> Option<Finding> {
        let link = self.module.op(call).operands.first()?.value;
        let chain = self.read(Kind::Chain, func, link, call, &[], 0);
        let (ty, _) = self.searched(require)?;
        if chain.surely.as_ref().is_none_or(|s| s.contains(&ty)) {
            return None;
        }
        Some(Finding { func, call, field: "user", why: Why::Missing, given: chain.unknown.unwrap_or(call) })
    }

    /// What a function with no body here says it needs of its callers (`context_needs`, written by `context-summary`).
    fn needs_of(&self, f: OpId) -> Vec<Need> {
        if self.funcs.contains_key(&f) {
            return Vec::new();
        }
        let Some(AttrValue::Str(s, _)) = self.attr(f, NEEDS) else { return Vec::new() };
        self.module.get_string(*s).split(',').filter_map(Need::parse).collect()
    }

    /// What the call `call` of `func` passes as `need` asks about.
    fn needed(&self, func: OpId, call: OpId, need: &Need) -> Facts {
        match need.atom.checked_sub(PARAMS) {
            None => self.given(func, call).map_or_else(|| Facts::unknown(call), |g| g[need.atom].clone()),
            Some(param) => match self.module.op(call).operands.get(param) {
                Some(u) => self.value(Kind::Handle, func, u.value, call, &[], 0),
                None => Facts::unknown(call),
            },
        }
    }

    /// The first of what `target` needs that the call of it does not give.
    fn needs_finding(&self, func: OpId, call: OpId, target: OpId) -> Option<Finding> {
        self.needs_of(target).iter().find_map(|need| {
            let (why, given) = self.needed(func, call, need).wrong(need.outlives)?;
            Some(Finding { func, call, field: HANDLES[need.field].0, why, given })
        })
    }

    /// The functions `f` reaches, itself among them, not looking into the library's spawning functions.
    pub(in crate::parser::passes) fn reached(&self, f: OpId) -> AHashSet<OpId> {
        let mut seen = AHashSet::from_iter([f]);
        let mut todo = vec![f];
        while let Some(g) = todo.pop() {
            let Some(function) = self.funcs.get(&g) else { continue };
            for &op in &function.objects.ops {
                for target in self.targets(op).0 {
                    if !self.threads.spawns(target) && seen.insert(target) {
                        todo.push(target);
                    }
                }
            }
        }
        seen
    }

    /// What `f` needs of whoever calls it: facts about its context and its handle parameters that some thread it leads to rests on.
    fn summary(&mut self, f: OpId) -> Summary {
        let reached = self.reached(f);
        let mut out = Summary::default();
        for &g in &reached {
            if let Some((ty, false)) = self.funcs.get(&g).and_then(|_| self.searched(g)) {
                out.searches.insert(self.module.get_ident(ty).to_owned());
            }
            out.searches.extend(self.listed(g, SEARCHES));
        }
        let asks = |t: OpId| {
            self.threads.spawns(t)
                || self.threads.says(t, "user_require")
                || [NEEDS, REQUIRES, THREAD_SEARCHES].iter().any(|k| self.threads.attr(t, k).is_some())
        };
        let leads = reached.iter().any(|g| {
            self.funcs.get(g).is_some_and(|x| x.objects.ops.iter().any(|&op| self.targets(op).0.into_iter().any(asks)))
        });
        if !leads {
            return out;
        }
        self.incoming.clear();
        self.arguments.clear();
        let atom = |bit: usize| Facts { from: 1 << bit, ..Facts::default() };
        self.incoming.insert(f, [atom(0), atom(1), Facts { surely: Some(Vec::new()), ..atom(USER) }]);
        let params = self.funcs[&f].params.clone();
        for (i, p) in params.iter().enumerate().take(64 - PARAMS) {
            if self.threads.is_handle_ty(self.module.value(*p).ty) {
                self.arguments.insert((f, i), atom(PARAMS + i));
            }
        }
        self.scope = Some(reached.clone());
        self.flow();
        let mut needs: Vec<Need> = Vec::new();
        let mut add = |from: u64, field: usize, outlives: bool| {
            for atom in (0..64).filter(|bit| from & (1 << bit) != 0) {
                match needs.iter_mut().find(|n| n.atom == atom && n.field == field) {
                    Some(n) => n.outlives |= outlives,
                    None => needs.push(Need { atom, field, outlives }),
                }
            }
        };
        let caller_chain = 1u64 << USER;
        for &g in &reached {
            // (`require` itself is judged where it is called)
            if !self.funcs.contains_key(&g) || self.threads.spawns(g) || self.threads.says(g, "user_require") {
                continue;
            }
            for &call in &self.funcs[&g].objects.ops {
                for target in self.targets(call).0 {
                    if self.threads.spawns(target) {
                        let entries = self.threads.entries(call, target);
                        let uses = self.threads.uses(entries.clone());
                        let joined = self.threads.says(target, "joins_thread");
                        let given = self.given(g, call);
                        for (field, facts) in given.iter().flatten().take(HANDLES.len()).enumerate() {
                            if uses[field] {
                                add(facts.from & !caller_chain, field, !joined);
                            }
                        }
                        if joined && given.is_some_and(|g| g[USER].from & caller_chain != 0) {
                            out.thread_searches.extend(self.searches_of(entries));
                        }
                    }
                    if self.threads.says(target, "user_require") {
                        let Some((ty, _)) = self.searched(target) else { continue };
                        let Some(link) = self.module.op(call).operands.first() else { continue };
                        let chain = self.read(Kind::Chain, g, link.value, call, &[], 0);
                        if chain.from & caller_chain != 0 && chain.surely.as_ref().is_some_and(|s| !s.contains(&ty)) {
                            out.requires.insert(self.module.get_ident(ty).to_owned());
                        }
                    }
                    let passed = |t: &Self| t.given(g, call).is_some_and(|x| x[USER].from & caller_chain != 0);
                    if passed(self) {
                        out.requires.extend(self.listed(target, REQUIRES));
                        out.thread_searches.extend(self.listed(target, THREAD_SEARCHES));
                    }
                    for need in self.needs_of(target) {
                        add(self.needed(g, call, &need).from, need.field, need.outlives);
                    }
                }
            }
        }
        needs.sort_by_key(|n| (n.atom, n.field));
        out.needs = needs;
        out
    }

    /// The names the attribute `key` of `f` lists, for a function with no body here.
    fn listed(&self, f: OpId, key: &str) -> Vec<String> {
        match self.attr(f, key) {
            Some(AttrValue::Str(s, _)) if !self.funcs.contains_key(&f) => {
                self.module.get_string(*s).split(',').map(str::to_owned).collect()
            }
            _ => Vec::new(),
        }
    }

    /// What `target`, which has no body here, asks of the chain `call` passes it.
    fn chain_finding(&self, func: OpId, call: OpId, target: OpId) -> Option<Finding> {
        let (requires, searches) = (self.listed(target, REQUIRES), self.listed(target, THREAD_SEARCHES));
        if requires.is_empty() && searches.is_empty() {
            return None;
        }
        let chain = self.given(func, call).map_or_else(|| Facts::unknown(call), |g| g[USER].clone());
        let finding = |why, given| Some(Finding { func, call, field: "user", why, given });
        let name = |t: &IdentifierId| self.module.get_ident(*t);
        if let Some(surely) = &chain.surely
            && requires.iter().any(|r| !surely.iter().any(|t| name(t) == r))
        {
            return finding(Why::Missing, chain.unknown.unwrap_or(call));
        }
        if let Some(&(_, at)) = chain.holds.iter().find(|h| searches.iter().any(|s| name(&h.0) == s)) {
            return finding(Why::Bound, at);
        }
        chain.unknown.filter(|_| !searches.is_empty()).and_then(|at| finding(Why::Unknown, at))
    }

    fn findings(&self) -> Vec<Finding> {
        let mut found = Vec::new();
        for func in self.threads.functions() {
            // (what a spawning function calls is the library's own, checked where it is called)
            if !self.funcs.contains_key(&func) || self.threads.spawns(func) {
                continue;
            }
            for &call in &self.funcs[&func].objects.ops {
                if !matches!(self.name(call), "func.call" | "func.call_indirect" | "dyn.call") {
                    continue;
                }
                let (targets, _) = self.targets(call);
                for &target in &targets {
                    if self.threads.spawns(target) {
                        found.extend(self.spawn_finding(func, call, target));
                    } else if self.threads.says(target, "user_require") {
                        found.extend(self.require_finding(func, call, target));
                    } else {
                        found.extend(self.needs_finding(func, call, target));
                        found.extend(self.chain_finding(func, call, target));
                    }
                }
            }
        }
        found
    }
}

/// The attribute a function's summary is kept in.
const NEEDS: &str = "context_needs";
/// The types (by the symbol of their type information) a function asks its caller's chain to hold.
const REQUIRES: &str = "context_requires";
/// The types threads it starts look for in its caller's chain, that they may not be given.
const THREAD_SEARCHES: &str = "context_thread_searches";
/// The types it looks for itself, that another thread may not be given.
const SEARCHES: &str = "context_searches";

/// The first parameter's atom: the context's handles and chain come before.
const PARAMS: usize = USER + 1;

/// One thing a function needs of its callers: what they give as `atom` reaches the context field `field` of a thread.
struct Need {
    /// 0 and 1: the handles of the context it is called with; 2 its chain; then, its parameters.
    atom: usize,
    field: usize,
    /// The thread may outlive the call, so it must not be in a frame.
    outlives: bool,
}

impl Need {
    /// `<atom>><field>`, with a `!` when it must outlive.
    fn parse(text: &str) -> Option<Need> {
        let (text, outlives) = text.strip_suffix('!').map_or((text, false), |t| (t, true));
        let (atom, field) = text.split_once('>')?;
        let (atom, field) = (atom.parse().ok()?, field.parse().ok()?);
        (field < HANDLES.len()).then_some(Need { atom, field, outlives })
    }

    fn text(&self) -> String {
        format!("{}>{}{}", self.atom, self.field, if self.outlives { "!" } else { "" })
    }
}

/// What a function asks of whoever calls it, for a unit that has only its declaration.
#[derive(Default)]
struct Summary {
    needs: Vec<Need>,
    requires: BTreeSet<String>,
    thread_searches: BTreeSet<String>,
    searches: BTreeSet<String>,
}

impl Summary {
    /// Each part that says something, as an attribute's name and text.
    fn attributes(&self) -> Vec<(&'static str, String)> {
        let list = |set: &BTreeSet<String>| set.iter().map(String::as_str).collect::<Vec<_>>().join(",");
        [
            (NEEDS, self.needs.iter().map(Need::text).collect::<Vec<_>>().join(",")),
            (REQUIRES, list(&self.requires)),
            (THREAD_SEARCHES, list(&self.thread_searches)),
            (SEARCHES, list(&self.searches)),
        ]
        .into_iter()
        .filter(|(_, text)| !text.is_empty())
        .collect()
    }
}

/// `context-summary`: writes on each function that leads to a thread what it needs of its callers, so a unit that imports only
/// the declaration can still be judged. Run before a module is written out.
#[derive(Default, Clone, Copy)]
pub struct RegionSummaryPass;

impl Pass for RegionSummaryPass {
    fn name(&self) -> &'static str {
        "region-summary"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx: &Context = cx.ctx_shared();
        if target != cx.module().root {
            return Ok(());
        }
        let found: Vec<(OpId, &'static str, String)> = {
            let module = cx.module();
            let threads = Threads::new(module, ctx);
            let mut tree = Tree::new(module, ctx, &threads);
            let funcs: Vec<OpId> =
                threads.functions().filter(|&f| tree.funcs.contains_key(&f) && !threads.spawns(f)).collect();
            funcs.into_iter().flat_map(|f| tree.summary(f).attributes().into_iter().map(move |(key, text)| (f, key, text))).collect()
        };
        cx.stat("summarized", found.len() as u64);
        if found.is_empty() {
            return Ok(());
        }
        let ids: Vec<(OpId, &str, _)> = found.into_iter().map(|(f, key, text)| (f, key, cx.module().intern_string(&text))).collect();
        let mut ed = cx.edit()?;
        for (f, key, id) in ids {
            let attr = ctx.intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
            ed.set_attr(ctx, f, key, attr);
        }
        Ok(())
    }
}

/// What `finding` says to the user.
pub(crate) fn report(finding: &Finding) -> rep::Report {
    let primary = PassLoc::Op(finding.call);
    let why = match finding.why {
        Why::Missing => return rep::Report { kind: rep::Kind::UserDataMissing, primary, labels: Vec::new() },
        Why::ScratchResult => return rep::Report { kind: rep::Kind::TaskResultInScratch, primary, labels: Vec::new() },
        Why::ResetInTask | Why::ResetWhileShared => {
            let why = match finding.why {
                Why::ResetInTask => "that the task or thread started here did not make",
                _ => "that a task or thread started before may still be using",
            };
            let labels = vec![(rep::Role::ContextSet, PassLoc::Op(finding.given))];
            return rep::Report { kind: rep::Kind::TaskInvalidates { why }, primary, labels };
        }
        Why::Unshared => "is not `Send` and `Sync`",
        Why::Local => "is in a local, and the thread may outlive it",
        Why::Unknown if finding.field == "user" => "holds what cannot be told here",
        Why::Unknown => "is of a type that cannot be told here",
        Why::Bound => "holds a value the thread looks for, of a type that is not `Send` and `Sync`",
    };
    let mut labels = Vec::new();
    if finding.given != finding.call {
        labels.push((rep::Role::ContextSet, PassLoc::Op(finding.given)));
    }
    rep::Report { kind: rep::Kind::ContextNotThreadSafe { field: finding.field, why }, primary, labels }
}

/// The calls of `module` that start a thread with a handle it may not have.
pub(crate) fn check(
    module: &Module,
    ctx: &Context,
    in_scratch: &AHashSet<OpId>,
    inferred: &OnceCell<place_infer::Inferred>,
) -> Vec<Finding> {
    let threads = Threads::new(module, ctx);
    // the program is judged as it was written: a module `rls` has rewritten was checked before it was
    let asks = |f| {
        threads.spawns(f)
            || threads.says(f, "user_require")
            || [NEEDS, REQUIRES, THREAD_SEARCHES].iter().any(|k| threads.attr(f, k).is_some())
    };
    // nor can one whose coroutines were split (the context comes out of a frame): it too was checked before
    let split = threads.functions().any(|f| threads.attr(f, "coro.resume").is_some());
    if !threads.functions().any(asks) || split || threads.functions().any(|f| threads.result_slots(f) > 0) {
        return Vec::new();
    }
    let mut tree = Tree::new(module, ctx, &threads);
    tree.flow();
    let mut found = tree.findings();
    found.extend(place_tree::check_order(&tree, in_scratch, inferred));
    found
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    /// What `pipeline` reports over `src`, and the module as it leaves it.
    fn after(src: &str, pipeline: &str) -> (String, String) {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse(pipeline, &registry).expect("a known pipeline")).keep_going(true);
        let _ = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        (capture.take(), text)
    }

    const HANDLE: &str = "struct<data: !llvm.ptr, vtable: !llvm.ptr>";

    #[test]
    fn a_library_says_what_the_threads_it_starts_need() {
        let (_, text) = after(
            "func.func private @go(!llvm.ptr) attributes {context_param, semantics = \"spawns_thread\"}
func.func @lib(%ctx: !llvm.ptr) attributes {context_param} {
  func.call @go(%ctx) : (!llvm.ptr) -> ()
  func.return
}
func.func @outer(%ctx: !llvm.ptr) attributes {context_param} {
  func.call @lib(%ctx) : (!llvm.ptr) -> ()
  func.return
}",
            "region-summary",
        );
        assert_eq!(text.matches("context_needs = \"0>0!,1>1!\"").count(), 2, "{text}");
    }

    #[test]
    fn what_is_asked_of_a_callers_chain_is_said() {
        let (_, text) = after(
            "llvm.mlir.global private constant @Req(0 : i64) : i64
func.func private @note(!llvm.ptr) attributes {semantics = \"user_search\"}
func.func private @bound(!llvm.ptr) attributes {semantics = \"user_bound\"}
func.func private @req(%link: !llvm.ptr, %ctx: !llvm.ptr) attributes {context_param, semantics = \"user_require\"} {
  %t = llvm.mlir.addressof @Req : !llvm.ptr
  func.call @note(%t) : (!llvm.ptr) -> ()
  func.call @bound(%t) : (!llvm.ptr) -> ()
  func.return
}
func.func @lib(%ctx: !llvm.ptr) attributes {context_param} {
  %user = llvm.getelementptr %ctx[32] : (!llvm.ptr) -> !llvm.ptr, i8
  func.call @req(%user, %ctx) : (!llvm.ptr, !llvm.ptr) -> ()
  func.return
}",
            "region-summary",
        );
        assert!(text.contains("context_requires = \"Req\"") && text.contains("context_searches = \"Req\""), "{text}");
    }

    /// A call through a pointer reaches what has its signature, results and all: what a thread's cleanup calls to drop a value is
    /// not a function that returns a number, so what that one searches for is not searched for by the thread.
    #[test]
    fn a_call_through_a_pointer_reaches_no_function_that_returns_something_else() {
        let (_, text) = after(
            "llvm.mlir.global private constant @Req(0 : i64) : i64
func.func private @note(!llvm.ptr) attributes {semantics = \"user_search\"}
func.func private @bound(!llvm.ptr) attributes {semantics = \"user_bound\"}
func.func private @finds(%p: !llvm.ptr, %ctx: !llvm.ptr) -> i32 attributes {context_param} {
  %t = llvm.mlir.addressof @Req : !llvm.ptr
  func.call @note(%t) : (!llvm.ptr) -> ()
  func.call @bound(%t) : (!llvm.ptr) -> ()
  %z = arith.constant 0 : i32
  func.return %z : i32
}
func.func private @takes() {
  %f = func.constant @finds : (!llvm.ptr, !llvm.ptr) -> (i32)
  func.return
}
func.func @drops(%fn: !llvm.ptr, %p: !llvm.ptr, %ctx: !llvm.ptr) attributes {context_param} {
  %f = builtin.unrealized_conversion_cast %fn : !llvm.ptr to (!llvm.ptr, !llvm.ptr) -> ()
  func.call_indirect %f(%p, %ctx) : (!llvm.ptr, !llvm.ptr) -> ()
  func.return
}
func.func @counts(%fn: !llvm.ptr, %p: !llvm.ptr, %ctx: !llvm.ptr) attributes {context_param} {
  %f = builtin.unrealized_conversion_cast %fn : !llvm.ptr to (!llvm.ptr, !llvm.ptr) -> (i32)
  %n = func.call_indirect %f(%p, %ctx) : (!llvm.ptr, !llvm.ptr) -> (i32)
  func.return
}",
            "region-summary",
        );
        let header = |name: &str| text.lines().find(|l| l.starts_with("func.func") && l.contains(name)).expect("printed").to_owned();
        assert!(!header("@drops").contains("context_searches"), "{text}");
        assert!(header("@counts").contains("context_searches = \"Req\""), "{text}");
    }

    #[test]
    fn a_declaration_that_requires_a_value_is_not_given_an_empty_chain() {
        let context = format!("struct<allocator: {HANDLE}, temp: {HANDLE}, n: i64>");
        let (report, _) = after(
            &format!(
                "func.func private @none(!llvm.ptr) attributes {{semantics = \"user_empty\"}}
func.func private @lib(!llvm.ptr) attributes {{context_param, context_requires = \"Req\"}}
func.func @main() {{
  %one = arith.constant 1 : i64
  %own = llvm.alloca %one x {context} : (i64) -> !llvm.ptr
  func.call @lib(%own) : (!llvm.ptr) -> ()
  func.return
}}"
            ),
            "verify-ownership",
        );
        assert!(report.contains("E368"), "{report}");
    }

    #[test]
    fn a_function_of_a_nested_module_is_judged_too() {
        let context = format!("struct<allocator: {HANDLE}, temp: {HANDLE}, n: i64>");
        let (report, _) = after(
            &format!(
                "module @lib {{
  func.func private @go(!llvm.ptr) attributes {{context_param, semantics = \"spawns_thread\"}}
  func.func @start(%ctx: !llvm.ptr) attributes {{context_param}} {{
    func.call @go(%ctx) : (!llvm.ptr) -> ()
    func.return
  }}
}}
func.func @main() {{
  %one = arith.constant 1 : i64
  %own = llvm.alloca %one x {context} : (i64) -> !llvm.ptr
  func.call @lib::@start(%own) : (!llvm.ptr) -> ()
  func.return
}}"
            ),
            "verify-ownership",
        );
        assert!(report.contains("E366"), "{report}");
    }

    #[test]
    fn a_declaration_is_judged_by_what_it_says_it_needs() {
        // the importer has the declaration only; it gives an allocator of a type that is not `Send + Sync`, then one that is
        let program = |marks: &str| {
            let context = format!("struct<allocator: {HANDLE}, temp: {HANDLE}, n: i64>");
            format!(
                "llvm.mlir.global private constant @data(0 : i64) : i64
llvm.mlir.global private constant @table(0 : i64) {{thread = \"{marks}\"}} : i64
func.func private @lib(!llvm.ptr) attributes {{context_param, context_needs = \"0>0!\"}}
func.func @main() {{
  %one = arith.constant 1 : i64
  %own = llvm.alloca %one x {context} : (i64) -> !llvm.ptr
  %d = llvm.mlir.addressof @data : !llvm.ptr
  %t = llvm.mlir.addressof @table : !llvm.ptr
  %h = struct.make %d, %t : {HANDLE}
  llvm.store %h, %own : {HANDLE}, !llvm.ptr
  func.call @lib(%own) : (!llvm.ptr) -> ()
  func.return
}}"
            )
        };
        let (refused, _) = after(&program(""), "verify-ownership");
        assert!(refused.contains("E366"), "{refused}");
        let (accepted, _) = after(&program("send,sync"), "verify-ownership");
        assert!(!accepted.contains("E366"), "{accepted}");
    }

    #[test]
    fn a_reset_after_thread_join_is_accepted_and_before_is_refused() {
        let program = |order: &str| {
            let context = format!("struct<allocator: {HANDLE}, temp: {HANDLE}, n: i64>");
            format!(
                "llvm.mlir.global private constant @data(0 : i64) : i64
llvm.mlir.global private constant @table(0 : i64) {{thread = \"send,sync\"}} : i64
func.func private @spawn(!llvm.ptr, !llvm.ptr) -> !llvm.ptr attributes {{context_param, semantics = \"spawns_thread\"}}
func.func private @join(!llvm.ptr, !llvm.ptr) attributes {{context_param, semantics = \"joins\"}}
func.func private @reset(!llvm.ptr {{mut}}, !llvm.ptr) attributes {{context_param, loans = \"end\"}}
func.func private @work(%ctx: !llvm.ptr) attributes {{context_param}} {{
  func.return
}}
func.func @main() {{
  %one = arith.constant 1 : i64
  %own = llvm.alloca %one x {context} : (i64) -> !llvm.ptr
  %d = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  %t = llvm.mlir.addressof @table : !llvm.ptr
  %h = struct.make %d, %t : {HANDLE}
  llvm.store %h, %own : {HANDLE}, !llvm.ptr
  %tmp = llvm.getelementptr %own[16] {{inbounds}} : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.store %h, %tmp : {HANDLE}, !llvm.ptr
  %fn = func.constant @work : (!llvm.ptr) -> ()
  %p = builtin.unrealized_conversion_cast %fn : (!llvm.ptr) -> () to !llvm.ptr
  %th = func.call @spawn(%p, %own) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  {order}
  func.return
}}"
            )
        };
        let (after_join, _) = after(
            &program(
                "func.call @join(%th, %own) : (!llvm.ptr, !llvm.ptr) -> ()\n  func.call @reset(%d, %own) : (!llvm.ptr, !llvm.ptr) -> ()",
            ),
            "verify-ownership",
        );
        assert!(!after_join.contains("E369"), "{after_join}");
        let (before_join, _) = after(
            &program(
                "func.call @reset(%d, %own) : (!llvm.ptr, !llvm.ptr) -> ()\n  func.call @join(%th, %own) : (!llvm.ptr, !llvm.ptr) -> ()",
            ),
            "verify-ownership",
        );
        assert!(before_join.contains("E369"), "{before_join}");
    }

    #[test]
    fn lives_forever_clears_local_check_while_keeping_send_sync_and_detach_enforces_both() {
        let context = format!("struct<allocator: {HANDLE}, temp: {HANDLE}, n: i64>");
        let program = |marks: &str, wrap_static: bool| {
            let wrap = if wrap_static {
                format!("%h2 = func.call @assume_static(%h) : ({HANDLE}) -> {HANDLE}\n  llvm.store %h2, %own : {HANDLE}, !llvm.ptr")
            } else {
                format!("llvm.store %h, %own : {HANDLE}, !llvm.ptr")
            };
            format!(
                "llvm.mlir.global private constant @table(0 : i64) {{thread = \"{marks}\"}} : i64
func.func private @assume_static(%h: {HANDLE}) -> {HANDLE} attributes {{semantics = \"lives_forever\"}} {{
  func.return %h : {HANDLE}
}}
func.func private @detach(!llvm.ptr, !llvm.ptr) attributes {{context_param, semantics = \"spawns_detached\"}}
func.func private @work(%ctx: !llvm.ptr) attributes {{context_param}} {{
  %a = llvm.load %ctx : !llvm.ptr -> {HANDLE}
  func.return
}}
func.func @main() {{
  %one = arith.constant 1 : i64
  %own = llvm.alloca %one x {context} : (i64) -> !llvm.ptr
  %d = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  %t = llvm.mlir.addressof @table : !llvm.ptr
  %h = struct.make %d, %t : {HANDLE}
  {wrap}
  %fn = func.constant @work : (!llvm.ptr) -> ()
  %p = builtin.unrealized_conversion_cast %fn : (!llvm.ptr) -> () to !llvm.ptr
  func.call @detach(%p, %own) : (!llvm.ptr, !llvm.ptr) -> ()
  func.return
}}"
            )
        };
        // local + Send+Sync without lives_forever -> E366 (local)
        let (local_refused, _) = after(&program("send,sync", false), "verify-ownership");
        assert!(local_refused.contains("E366"), "{local_refused}");
        // local + Send+Sync WITH lives_forever -> accepted
        let (static_ok, _) = after(&program("send,sync", true), "verify-ownership");
        assert!(!static_ok.contains("E366"), "{static_ok}");
        // local + NOT Send+Sync WITH lives_forever -> still E366 (Send+Sync still enforced)
        let (unshared_refused, _) = after(&program("", true), "verify-ownership");
        assert!(unshared_refused.contains("E366"), "{unshared_refused}");
    }
}

/// Which functions each call can reach (by name, function value or `Dyn`), as the region tree resolves them.
pub(crate) struct Targets<'t, 'a>(Tree<'t, 'a>);

impl<'t, 'a> Targets<'t, 'a> {
    pub(crate) fn new(module: &'a Module, ctx: &'a Context, threads: &'t Threads<'a>) -> Self {
        Self(Tree::new(module, ctx, threads))
    }

    /// What the call `op` reaches, and where their parameters start among its operands.
    pub(crate) fn of(&self, op: OpId) -> (Vec<OpId>, usize) {
        self.0.targets(op)
    }

    /// Whether the comma separated words of `attr` include `word`.
    pub(crate) fn has_word(&self, attr: &AttrValue, word: &str) -> bool {
        matches!(attr, AttrValue::Str(s, _) if self.0.module.get_string(*s).split(',').any(|w| w == word))
    }

    /// Whether the first parameter of `f` is a pointer.
    pub(crate) fn first_is_pointer(&self, f: OpId) -> bool {
        self.0.funcs.get(&f).and_then(|f| f.params.first()).is_some_and(|&p| self.0.threads.is_pointer(p))
    }

    pub(crate) fn is_text(&self, attr: &AttrValue, word: &str) -> bool {
        matches!(attr, AttrValue::Str(s, _) if self.0.module.get_string(*s) == word)
    }
}
