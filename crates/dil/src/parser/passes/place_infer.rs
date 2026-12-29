//! What each function does to the allocators it can reach, **by name** (`place-tree.md`, section 12): what it takes memory
//! from, ends (resets) or divides (opens a child region on). `explain-places` prints it; the child-region rule and the
//! task rules read it.
//!
//! It starts from the fewest leaves, each said on a declaration: `takes_from_self` takes from the first argument, a
//! `@loans(end)` call ends it, `opens_region` divides it. Everything else is inferred.
//!
//! A name is a root (a parameter, an allocator of the context, a global, something made here, or nothing that can be told)
//! and a path into it. A path follows fields and at most [`DEREFS`] loads through a pointer (a raw pointer looks like a
//! reference here); past that, or past [`STEPS`], it is `unknown`. A `Dyn` handle and its data are one name. A value records
//! what it holds **at which byte offset**, so holding an allocator is not being it: resetting an arena does not reset what
//! backs it, while taking through the arena does take from that.

use std::{borrow::Cow, collections::{BTreeMap, BTreeSet}, sync::Arc};

use ahash::{AHashMap, AHashSet};
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, TypeId, ValueId},
        layout::{field_offsets, layout_of},
        module::Module,
        types::Type,
    },
    pass::{Effect, Pass, PassCx, PassResult},
    passes::{forward_context::Objects, region_tree::Targets, threads::Threads},
};

const DEREFS: usize = 2;
const STEPS: usize = 8;
/// Names one value may have before their paths are dropped: what is left are the roots.
const MANY: usize = 64;
/// The word a declaration says it takes memory from `self` with.
const TAKES: &str = "takes_from_self";

const TAKE: u8 = 1;
pub(crate) const END: u8 = 2;
pub(crate) const DIVIDE: u8 = 4;
/// With `TAKE`: it is taken while a child region opened on the way is running.
const CHILD: u8 = 8;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Root {
    Param(usize),
    /// An allocator of the context: 0 the default one, 1 the temporary one.
    Context(usize),
    Global(Arc<str>),
    /// A local slot, or what a call made: its op.
    Made(OpId),
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Step {
    /// A field, by its byte offset (pointer GEP).
    Field(usize),
    /// A field extracted by value from a non-pointer struct parameter.
    Extract(usize),
    Deref,
    /// The `Dyn` handle stored there, as against the address: the end of a path.
    Handle,
    /// A block the allocator handed out: the end of a path. It is no allocator to the rules; where one is handed back, it
    /// says whose memory that is.
    Block,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct Name {
    pub root: Root,
    pub path: SmallVec<[Step; 4]>,
}

impl Name {
    fn of(root: Root) -> Self {
        Self { root, path: SmallVec::new() }
    }

    fn unknown() -> Self {
        Self::of(Root::Unknown)
    }

    fn then(&self, step: Step) -> Self {
        let mut out = self.clone();
        out.push(step);
        out
    }

    /// Goes one step further into what is named.
    fn push(&mut self, step: Step) {
        // a handle of a context is the context's: its name is already the handle
        // a handle is the end of a path: what is inside what it names is taken to be it
        if matches!(self.path.last(), Some(Step::Handle | Step::Block)) {
            return;
        }
        if self.root == Root::Unknown || (step == Step::Handle && (matches!(self.root, Root::Context(_)) && self.path.is_empty())) {
            return;
        }
        match (self.path.last_mut(), step) {
            (_, Step::Field(0)) => {}
            (Some(Step::Field(at)), Step::Field(more)) => *at += more,
            _ => self.path.push(step),
        }
        let derefs = self.path.iter().filter(|&&s| s == Step::Deref).count();
        if derefs > DEREFS || self.path.len() > STEPS || matches!(self.path.last(), Some(Step::Field(at)) if *at > 1 << 12) {
            *self = Self::unknown();
        }
    }
}

/// A set kept as a sorted vector. There are very many of these and nearly all hold a name or two, where a tree costs an
/// allocation to make, a walk to drop and more of both to copy.
#[derive(Clone, PartialEq, Eq)]
struct Set<T>(Vec<T>);

impl<T> Default for Set<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T: Ord> Set<T> {
    fn new() -> Self {
        Self::default()
    }

    /// Says whether it was not there.
    fn insert(&mut self, value: T) -> bool {
        match self.0.binary_search(&value) {
            Ok(_) => false,
            Err(at) => {
                self.0.insert(at, value);
                true
            }
        }
    }

    fn extend(&mut self, from: impl IntoIterator<Item = T>) {
        for value in from {
            self.insert(value);
        }
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn iter(&self) -> std::slice::Iter<'_, T> {
        self.0.iter()
    }

    /// Changes every value in place, and puts them back in order.
    fn change_all(&mut self, change: impl FnMut(&mut T)) {
        self.0.iter_mut().for_each(change);
        if self.0.len() > 1 {
            self.0.sort_unstable();
            self.0.dedup();
        }
    }
}

impl<T: Ord> FromIterator<T> for Set<T> {
    fn from_iter<I: IntoIterator<Item = T>>(from: I) -> Self {
        let mut all: Vec<T> = from.into_iter().collect();
        all.sort_unstable();
        all.dedup();
        Self(all)
    }
}

impl<T: Ord, const N: usize> From<[T; N]> for Set<T> {
    fn from(values: [T; N]) -> Self {
        values.into_iter().collect()
    }
}

impl<T> IntoIterator for Set<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a Set<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

type Names = Set<Name>;

/// What a value points to, by the byte offset in it that does.
type Held = Set<(usize, Name)>;

fn add(into: &mut Names, from: &Names) -> bool {
    let before = into.len();
    into.extend(from.iter().cloned());
    into.len() != before
}

fn hold(into: &mut Held, from: impl IntoIterator<Item = (usize, Name)>) -> bool {
    let mut changed = false;
    for (at, name) in from {
        // once there are too many, only roots are added: what a parameter is taken from stays told, and since nothing is
        // ever taken out again the set settles
        let name = if into.len() >= MANY { Name::of(name.root) } else { name };
        changed |= into.insert((at, name));
    }
    changed
}

/// What is held at offset 0: what the value, a pointer or a handle, is.
fn is(held: &Held) -> Names {
    held_at(held, 0)
}

/// What is held at the offset `at`. Held is in order of offset then name, so these stand together and in order already.
fn held_at(held: &Held, at: usize) -> Names {
    let from = held.0.partition_point(|h| h.0 < at);
    Set(held.0[from..].iter().take_while(|h| h.0 == at).map(|h| h.1.clone()).collect())
}

/// What is held anywhere in it.
fn any(held: &Held) -> Names {
    held.iter().map(|h| h.1.clone()).collect()
}

fn at_start(names: Names) -> Held {
    names.into_iter().map(|n| (0, n)).collect()
}

/// How far past `base` the path `path` is, when it is a field of it.
fn past(base: &[Step], path: &[Step]) -> Option<usize> {
    if base == path {
        return Some(0);
    }
    let (from, rest) = match base.split_last() {
        Some((Step::Field(x), rest)) => (*x, rest),
        _ => (0, base),
    };
    match path.strip_prefix(rest)? {
        [Step::Field(y)] => y.checked_sub(from),
        _ => None,
    }
}

/// What is known of a function, in its own names.
#[derive(Clone, Default, PartialEq)]
struct Summary {
    /// What is done to each, and an op that does it.
    effects: BTreeMap<Name, (u8, OpId)>,
    /// What it hands back holds.
    returns: Held,
    /// What it puts into what its parameters are: where, and what is held there.
    writes: Writes,
}

/// Where, at what offset, what is put, and whether what is put can be a view (a slice, a `Dyn` handle, or what holds one):
/// only that is kept by a container as a borrow. Bytes and raw pointers copied about are not.
type Writes = Set<(Name, usize, Name, bool)>;

type Memory = BTreeMap<(OpId, SmallVec<[Step; 4]>), Names>;

/// What was put in the slot `slot`, by path: a range of the map, so that looking at one slot does not walk them all.
fn in_slot(memory: &Memory, slot: OpId) -> impl Iterator<Item = (&(OpId, SmallVec<[Step; 4]>), &Names)> {
    memory.range((slot, SmallVec::new())..).take_while(move |(k, _)| k.0 == slot)
}

struct Function<'t, 'a> {
    op: OpId,
    objects: Objects<'t, 'a>,
    params: Vec<ValueId>,
    values: AHashMap<ValueId, Held>,
    /// What was put in each local slot, by the slot and the path into it.
    memory: Memory,
    writes: Writes,
    /// What the calls in it take, end and divide, as of the last time it was looked at.
    taken: Vec<(OpId, Vec<usize>)>,
    ended: Vec<(OpId, Vec<(Name, OpId)>)>,
    /// Which value a context holds at an op: finding it goes through the whole function, and never changes.
    handles: std::cell::RefCell<AHashMap<(ValueId, usize, OpId), Option<ValueId>>>,
}

/// What a function says of itself, looked up once: an attribute is found by comparing names.
#[derive(Clone, Copy, Default)]
struct Words {
    takes: bool,
    opens: bool,
    ends: bool,
    rewinds: bool,
    /// It has no body to see what it writes.
    unseen: bool,
}

/// A call, looked up once.
struct Call {
    targets: std::rc::Rc<[OpId]>,
    skip: usize,
    context: Option<ValueId>,
    /// What a `Dyn` call itself says of the trait method.
    ends: bool,
    takes: bool,
}

/// A callee's names as one call knows them. The targets of an indirect call mostly name the same things, so each is worked out
/// once; emptied when something is put in a slot, which may change what a name reads.
type Seen<'s> = AHashMap<&'s Name, Names>;

struct Naming<'t, 'a> {
    calls: AHashMap<OpId, Call>,
    words: AHashMap<OpId, Words>,
    /// Where each `llvm.getelementptr` points.
    fields: AHashMap<ValueId, (ValueId, usize)>,
    module: &'a Module,
    ctx: &'a Context,
    threads: &'t Threads<'a>,
    targets: Targets<'t, 'a>,
    summaries: AHashMap<OpId, Summary>,
}

impl Naming<'_, '_> {
    fn name(&self, op: OpId) -> &str {
        self.module.get_string(self.module.op(op).name)
    }

    fn ty(&self, v: ValueId) -> TypeId {
        self.module.value(v).ty
    }

    fn size(&self, ty: TypeId) -> usize {
        layout_of(self.module, self.ctx, ty).map_or(usize::MAX, |l| usize::try_from(l.size).unwrap_or(usize::MAX))
    }

    fn is_pointer_like(&self, ty: TypeId) -> bool {
        matches!(self.ctx.get_type(ty.base()), Some(Type::Ptr | Type::Memref { .. } | Type::Unranked { .. }))
    }

    /// The fields of a struct type, each with its byte offset.
    fn fields(&self, ty: TypeId) -> Option<Vec<(usize, TypeId)>> {
        let Some(Type::Struct { fields, .. }) = self.ctx.get_type(ty.base()) else { return None };
        let offsets = field_offsets(self.module, self.ctx, ty)?;
        Some(offsets.iter().zip(fields).map(|(&at, f)| (at as usize, f.ty)).collect())
    }

    /// Where a value of `ty` can point from: each offset, and whether a handle stands there.
    fn leaves(&self, ty: TypeId, at: usize, depth: u32, out: &mut Vec<(usize, bool)>) {
        if self.threads.is_handle_ty(ty) {
            out.push((at, true));
        } else if self.is_pointer_like(ty) {
            out.push((at, false));
        } else if depth < 4
            && let Some(fields) = self.fields(ty)
        {
            for (offset, field) in fields {
                self.leaves(field, at + offset, depth + 1, out);
            }
        } else if can_point(self.ctx, ty, 0) {
            out.push((at, false));
        }
    }

    /// Whether a value of `ty` is a view or holds one.
    fn is_view(&self, ty: TypeId, depth: u32) -> bool {
        matches!(self.ctx.get_type(ty.base()), Some(Type::Memref { .. } | Type::Unranked { .. }))
            || self.threads.is_handle_ty(ty)
            || (depth < 8 && self.fields(ty).is_some_and(|fields| fields.iter().any(|&(_, t)| self.is_view(t, depth + 1))))
    }

    fn of<'h>(f: &'h Function<'_, '_>, v: ValueId) -> &'h Held {
        static NOTHING: Held = Set(Vec::new());
        f.values.get(&v).unwrap_or(&NOTHING)
    }

    /// The value of type `ty` read through a pointer with these names.
    fn load(&self, f: &Function<'_, '_>, pointer: &Names, ty: TypeId) -> Held {
        let mut leaves = Vec::new();
        self.leaves(ty, 0, 0, &mut leaves);
        let mut out = Held::new();
        if leaves.is_empty() {
            return out;
        }
        let size = self.size(ty).max(1);
        for name in pointer {
            if name.path.last() == Some(&Step::Block) {
                hold(&mut out, leaves.iter().map(|&(at, _)| (at, Name::unknown())));
                continue;
            }
            let Root::Made(slot) = name.root else {
                hold(&mut out, leaves.iter().map(|&(at, handle)| {
                    let there = name.then(Step::Field(at));
                    (at, there.then(if handle { Step::Handle } else { Step::Deref }))
                }));
                continue;
            };
            // one of ours: what was put there
            let mut found = false;
            for ((_, path), held) in in_slot(&f.memory, slot) {
                if let Some(at) = past(&name.path, path).filter(|&at| at < size) {
                    found = true;
                    hold(&mut out, held.iter().map(|n| (at, n.clone())));
                }
            }
            // nothing we saw put there: something else did
            if !found {
                hold(&mut out, leaves.iter().map(|&(at, _)| (at, Name::unknown())));
            }
        }
        out
    }

    /// The allocator `which` of the context object `object` as `user` sees it.
    fn context(f: &Function<'_, '_>, object: Option<ValueId>, user: OpId, which: usize) -> Names {
        let held = object.and_then(|o| {
            let key = (o, which, user);
            if let Some(&found) = f.handles.borrow().get(&key) {
                return found;
            }
            let found = f.objects.handle(o, which * 16, user, 0);
            f.handles.borrow_mut().insert(key, found);
            found
        });
        match held {
            Some(v) => is(Self::of(f, v)),
            None => Names::from([Name::of(Root::Context(which))]),
        }
    }

    fn passed_context(&self, f: &Function<'_, '_>, op: OpId, which: usize) -> Names {
        let passed = self.calls.get(&op).and_then(|c| c.context).and_then(|c| f.objects.places.get(&c));
        Self::context(f, passed.filter(|p| p.1 == 0).map(|p| p.0), op, which)
    }

    /// The operand of the call `op` that is parameter `i` of what it calls.
    fn operand(&self, op: OpId, skip: usize, i: usize) -> usize {
        // (a `dyn.call`'s vtable stands after the data, and an indirect call's callee before everything)
        if self.name(op) == "dyn.call" && i == 0 { 0 } else { i + skip }
    }

    /// A callee's name, as the caller of `op` knows it.
    fn substitute(&self, f: &Function<'_, '_>, op: OpId, skip: usize, name: &Name) -> Names {
        let mut path = name.path.as_slice();
        let mut names = match name.root {
            Root::Param(i) => {
                let Some(u) = self.module.op(op).operands.get(self.operand(op, skip, i)) else { return Names::new() };
                let held = Self::of(f, u.value);
                // a field of a value passed whole is picked out of it; of a pointer it is an address
                match path.first() {
                    Some(&Step::Extract(at) | &Step::Field(at)) if !self.is_pointer_like(self.ty(u.value)) => {
                        path = &path[1..];
                        held_at(held, at)
                    }
                    _ => is(held),
                }
            }
            Root::Context(which) => self.passed_context(f, op, which),
            Root::Global(_) | Root::Unknown => Names::from([Name::of(name.root.clone())]),
            // what the callee made is, outside it, what the call made
            Root::Made(_) => return Names::from([Name::of(Root::Made(op))]),
        };
        for &step in path {
            names = match step {
                // (`Block`: the callee read a pointer there)
                Step::Field(_) | Step::Extract(_) | Step::Block => {
                    names.change_all(|n| n.push(step));
                    continue;
                }
                // (what was put there is the handle; an allocator that is its own handle is itself)
                Step::Handle => {
                    let mut out = Names::new();
                    for n in &names {
                        match n.root {
                            Root::Made(slot) => match f.memory.get(&(slot, n.path.clone())) {
                                Some(held) => _ = add(&mut out, held),
                                None => _ = out.insert(Name::unknown()),
                            },
                            _ => _ = out.insert(n.then(Step::Handle)),
                        }
                    }
                    out
                }
                Step::Deref => {
                    let mut out = Names::new();
                    for n in &names {
                        match n.root {
                            Root::Made(slot) => {
                                match f.memory.get(&(slot, n.path.clone())) {
                                    Some(held) => _ = add(&mut out, held),
                                    None => _ = out.insert(Name::unknown()),
                                }
                            }
                            _ => _ = out.insert(n.then(Step::Deref)),
                        }
                    }
                    out
                }
            };
        }
        names
    }

    /// [`Self::substitute`], remembered in `seen` where the call has `many` targets.
    fn substituted<'c, 's>(&self, seen: &'c mut Seen<'s>, many: bool, f: &Function<'_, '_>, op: OpId, skip: usize, name: &'s Name) -> Cow<'c, Names> {
        match many {
            true => Cow::Borrowed(seen.entry(name).or_insert_with(|| self.substitute(f, op, skip, name))),
            false => Cow::Owned(self.substitute(f, op, skip, name)),
        }
    }

    /// Puts `held` into the local slots among `into`.
    fn put(f: &mut Function<'_, '_>, into: &Names, held: &Held, view: bool) -> bool {
        if into.is_empty() || held.is_empty() {
            return false;
        }
        let mut changed = false;
        for name in into {
            let Root::Made(slot) = name.root else {
                for (at, what) in held {
                    // what is put in a global is there when the function has returned: the caller is told of its part
                    if matches!(name.root, Root::Global(_)) && matches!(what.root, Root::Param(_) | Root::Made(_)) && f.writes.len() < MANY {
                        changed |= f.writes.insert((name.clone(), *at, what.clone(), view));
                    }
                    match name.root {
                        // the caller's memory: told it in the summary
                        Root::Param(_) if f.writes.len() < MANY => changed |= f.writes.insert((name.clone(), *at, what.clone(), view)),
                        // a slot whose address is kept where anyone may write through it
                        _ => {
                            if let Root::Made(kept) = what.root {
                                changed |= f.memory.entry((kept, SmallVec::new())).or_default().insert(Name::unknown());
                            }
                        }
                    }
                }
                continue;
            };
            for (at, what) in held {
                // past too many places in one slot, the rest is the slot's as a whole
                let many = in_slot(&f.memory, slot).take(MANY).count() == MANY;
                let path = if many { SmallVec::new() } else { name.then(Step::Field(*at)).path };
                let have = f.memory.entry((slot, path)).or_default();
                let what = if have.len() >= MANY { Name::of(what.root.clone()) } else { what.clone() };
                changed |= have.insert(what);
            }
        }
        changed
    }

    /// One round over the values of `f`. Says whether anything was added.
    fn derive(&self, f: &mut Function<'_, '_>) -> bool {
        let mut changed = false;
        for at in 0..f.objects.ops.len() {
            let op = f.objects.ops[at];
            let d = self.module.op(op);
            let first = d.operands.first().map(|u| u.value);
            // what flows into the arguments of the blocks it goes on to
            for next in &d.successors {
                for (arg, passed) in self.module.block(next.block).args.iter().zip(&next.args) {
                    if let Some(held) = f.values.get(&passed.value)
                        && !held.is_empty()
                    {
                        let held = held.clone();
                        changed |= hold(f.values.entry(*arg).or_default(), held);
                    }
                }
            }
            let result = d.results.first().map(|r| r.0);
            let held: Held = match self.name(op) {
                "llvm.alloca" => {
                    if let Some(v) = result
                        && f.values.contains_key(&v)
                    {
                        continue;
                    }
                    Held::from([(0, Name::of(Root::Made(op)))])
                }
                "llvm.mlir.addressof" => match self.threads.attr(op, "global_name") {
                    Some(AttrValue::SymbolRef(path, _)) => match self.threads.resolve(op, path) {
                        // constant data is no allocator: a handle's vtable would otherwise name what the handle is on
                        Some(global) if self.threads.attr(global, "constant").is_some() => continue,
                        Some(global) => {
                            if let Some(v) = result
                                && f.values.contains_key(&v)
                            {
                                continue;
                            }
                            let name = self.module.get_ident(self.module.op(global).sym_name).to_owned();
                            Held::from([(0, Name::of(Root::Global(name.into())))])
                        }
                        None => Held::from([(0, Name::unknown())]),
                    },
                    _ => Held::from([(0, Name::unknown())]),
                },
                "llvm.getelementptr" => {
                    let Some(v) = result else { continue };
                    let (base, offset) = self.fields.get(&v).copied().unwrap_or((v, 0));
                    match f.objects.places.get(&v) {
                        // the address of a handle of a context is that handle
                        Some(&(object, at)) if at < 32 && base != v => at_start(Self::context(f, Some(object), op, at / 16)),
                        _ if base != v => {
                            let Some(bh) = f.values.get(&base).filter(|h| !h.is_empty()) else {
                                continue;
                            };
                            at_start(is(bh).iter().map(|n| n.then(Step::Field(offset))).collect())
                        }
                        // an index that is not known: somewhere in what the base is
                        _ => match first.and_then(|b| f.values.get(&b)).filter(|h| !h.is_empty()) {
                            Some(h) => h.clone(),
                            None => continue,
                        },
                    }
                }
                "llvm.load" => {
                    let (Some(pointer), Some(v)) = (first, result) else { continue };
                    let ty = self.ty(v);
                    match f.objects.places.get(&pointer) {
                        // a handle of a context, or a half of it
                        Some(&(object, at)) if at < 32 && (self.is_pointer_like(ty) || self.threads.is_handle_ty(ty)) => {
                            at_start(Self::context(f, Some(object), op, at / 16))
                        }
                        _ => {
                            let Some(ph) = f.values.get(&pointer).filter(|h| !h.is_empty()) else {
                                continue;
                            };
                            self.load(f, &is(ph), ty)
                        }
                    }
                }
                "llvm.store" => {
                    let [value, slot] = d.operands.as_slice() else { continue };
                    let Some(vh) = f.values.get(&value.value).filter(|h| !h.is_empty()) else {
                        continue;
                    };
                    let Some(sh) = f.values.get(&slot.value).filter(|h| !h.is_empty()) else {
                        continue;
                    };
                    let (held, into) = (vh.clone(), is(sh));
                    changed |= Self::put(f, &into, &held, self.is_view(self.ty(value.value), 0));
                    continue;
                }
                "memref.alloca" | "memref.alloc" => {
                    if let Some(v) = result
                        && f.values.contains_key(&v)
                    {
                        continue;
                    }
                    Held::from([(0, Name::of(Root::Made(op)))])
                }
                "memref.load" => {
                    let (Some(memory), Some(v)) = (first, result) else { continue };
                    let Some(mh) = f.values.get(&memory).filter(|h| !h.is_empty()) else {
                        continue;
                    };
                    self.load(f, &is(mh), self.ty(v))
                }
                "memref.store" => {
                    let [value, memory, ..] = d.operands.as_slice() else { continue };
                    let Some(vh) = f.values.get(&value.value).filter(|h| !h.is_empty()) else {
                        continue;
                    };
                    let Some(mh) = f.values.get(&memory.value).filter(|h| !h.is_empty()) else {
                        continue;
                    };
                    let (held, into) = (vh.clone(), is(mh));
                    changed |= Self::put(f, &into, &held, self.is_view(self.ty(value.value), 0));
                    continue;
                }
                // what a region yields is what the op that holds it gives
                "scf.yield" => {
                    let parent = self.module.region(self.module.block(d.parent).parent).parent;
                    for (&(r, _), u) in self.module.op(parent).results.iter().zip(&d.operands) {
                        if let Some(held) = f.values.get(&u.value).filter(|h| !h.is_empty()) {
                            let held = held.clone();
                            changed |= hold(f.values.entry(r).or_default(), held);
                        }
                    }
                    continue;
                }
                // an address as a number, and arithmetic on it, is still of the same memory
                "memref.extract_aligned_pointer_as_index" | "llvm.inttoptr" | "llvm.ptrtoint" | "arith.index_cast" | "arith.index_castui" => {
                    match first.and_then(|v| f.values.get(&v)).filter(|h| !h.is_empty()) {
                        Some(h) => h.clone(),
                        None => continue,
                    }
                }
                "arith.addi" | "arith.subi" => {
                    if !d.operands.iter().any(|u| f.values.get(&u.value).is_some_and(|h| !h.is_empty())) {
                        continue;
                    }
                    let mut held = Held::new();
                    for u in &d.operands {
                        if let Some(h) = f.values.get(&u.value) {
                            hold(&mut held, h.iter().cloned());
                        }
                    }
                    held
                }
                // another view of the same memory
                "builtin.unrealized_conversion_cast" | "llvm.bitcast" | "llvm.addrspacecast" | "memref.cast" | "memref.subview"
                | "memref.view" | "memref.reinterpret_cast" | "memref.from_ptr" | "memref.as_ptr" | "memref.field"
                | "memref.assume_alignment" => match first.and_then(|v| f.values.get(&v)).filter(|h| !h.is_empty()) {
                    Some(h) => h.clone(),
                    None => continue,
                },
                "llvm.intr.memcpy" | "llvm.intr.memmove" => {
                    let [to, from, ..] = d.operands.as_slice() else { continue };
                    let (into, source) = (is(Self::of(f, to.value)), is(Self::of(f, from.value)));
                    let mut held = Held::new();
                    for name in &source {
                        match name.root {
                            Root::Made(slot) => {
                                for ((_, path), what) in in_slot(&f.memory, slot) {
                                    if let Some(at) = past(&name.path, path) {
                                        hold(&mut held, what.iter().map(|n| (at, n.clone())));
                                    }
                                }
                            }
                            _ => _ = held.insert((0, name.then(Step::Deref))),
                        }
                    }
                    changed |= Self::put(f, &into, &held, false);
                    continue;
                }
                // a struct holds what its fields do, each at its offset
                "struct.make" => {
                    if !d.operands.iter().any(|u| f.values.get(&u.value).is_some_and(|h| !h.is_empty())) {
                        continue;
                    }
                    let fields = result.and_then(|v| self.fields(self.ty(v))).unwrap_or_default();
                    let mut held = Held::new();
                    for (i, u) in d.operands.iter().enumerate() {
                        if let Some(h) = f.values.get(&u.value) {
                            let at = fields.get(i).map_or(0, |x| x.0);
                            hold(&mut held, h.iter().map(|(more, n)| (at + more, n.clone())));
                        }
                    }
                    held
                }
                "struct.extract" => {
                    let Some(whole) = first else { continue };
                    let Some(held) = f.values.get(&whole).filter(|h| !h.is_empty()) else {
                        continue;
                    };
                    match self.field_of(op, self.ty(whole)) {
                        // (the two halves of a handle are one name)
                        _ if self.threads.is_handle_ty(self.ty(whole)) => held.clone(),
                        Some((at, ty)) => {
                            let size = self.size(ty).max(1);
                            let mut out: Held = held
                                .iter()
                                .filter(|h| h.0 >= at && h.0 - at < size)
                                .map(|(o, n)| (o - at, n.clone()))
                                .collect();
                            if out.is_empty() && at > 0 {
                                for &(o, ref n) in held {
                                    if o == 0 && matches!(n.root, Root::Param(_) | Root::Global(_) | Root::Unknown) {
                                        out.insert((0, n.then(Step::Field(at))));
                                    }
                                }
                            }
                            out
                        }
                        None => at_start(any(held)),
                    }
                }
                // where in it is not followed
                "llvm.extractvalue" | "llvm.insertvalue" => {
                    if !d.operands.iter().any(|u| f.values.get(&u.value).is_some_and(|h| !h.is_empty())) {
                        continue;
                    }
                    let mut names = Names::new();
                    for u in &d.operands {
                        if let Some(h) = f.values.get(&u.value) {
                            add(&mut names, &any(h));
                        }
                    }
                    at_start(names)
                }
                "func.call" | "func.call_indirect" | "dyn.call" => {
                    let Some(call) = self.calls.get(&op) else { continue };
                    let (called, skip) = (call.targets.clone(), call.skip);
                    let mut held = Held::new();
                    let mut blocks = Names::new();
                    // a block handed out is not the allocator, only of it
                    let dynamic = call.takes;
                    let (mut seen, many) = (Seen::new(), called.len() > 1);
                    if let Some(receiver) = first.filter(|_| dynamic) {
                        add(&mut blocks, &is(Self::of(f, receiver)));
                    }
                    for &t in called.iter() {
                        let words = self.words.get(&t).copied().unwrap_or_default();
                        // and a region that was opened is a new one
                        if words.takes {
                            let receiver = first.filter(|_| self.targets.first_is_pointer(t));
                            if let Some(receiver) = receiver.filter(|_| !dynamic) {
                                add(&mut blocks, &is(Self::of(f, receiver)));
                            }
                            continue;
                        }
                        if words.opens {
                            held.insert((0, Name::of(Root::Made(op))));
                            continue;
                        }
                        for (offset, name) in self.summaries.get(&t).into_iter().flat_map(|s| &s.returns) {
                            hold(&mut held, self.substituted(&mut seen, many, f, op, skip, name).iter().map(|n| (*offset, n.clone())));
                        }
                    }
                    if !blocks.is_empty()
                        && let Some(v) = result
                    {
                        let mut leaves = Vec::new();
                        self.leaves(self.ty(v), 0, 0, &mut leaves);
                        for (at, _) in leaves {
                            hold(&mut held, blocks.iter().map(|n| (at, n.then(Step::Block))));
                        }
                    }
                    // what the callees put into what they were handed is there now; one that cannot be seen may put anything
                    let unseen = called.is_empty() || called.iter().any(|t| self.words.get(t).is_none_or(|w| w.unseen));
                    for &t in called.iter() {
                        let Some(summary) = self.summaries.get(&t) else { continue };
                        for &(ref to, at, ref what, view) in &summary.writes {
                            let into = self.substituted(&mut seen, many, f, op, skip, to).into_owned();
                            let what: Held = self.substituted(&mut seen, many, f, op, skip, what).iter().map(|n| (at, n.clone())).collect();
                            if Self::put(f, &into, &what, view) {
                                changed = true;
                                seen.clear();
                            }
                        }
                    }
                    if unseen {
                        for u in &d.operands {
                            let into = is(Self::of(f, u.value));
                            changed |= Self::put(f, &into, &Held::from([(0, Name::unknown())]), false);
                        }
                    }
                    // through a `Dyn` the block is written where the last argument before the context points
                    if dynamic && d.results.is_empty() {
                        let after = usize::from(self.calls.get(&op).is_some_and(|c| c.context.is_some()));
                        if let Some(at) = d.operands.len().checked_sub(after + 1).filter(|&at| at > 1) {
                            let into = is(Self::of(f, d.operands[at].value));
                            let block: Held = blocks.iter().map(|n| (0, n.then(Step::Block))).collect();
                            changed |= Self::put(f, &into, &block, false);
                        }
                    }
                    // what it writes where the result is wanted is its result too
                    for (i, u) in d.operands.iter().enumerate() {
                        if f.objects.is_result_slot(op, i) {
                            let into = is(Self::of(f, u.value));
                            changed |= Self::put(f, &into, &held, false);
                        }
                    }
                    held
                }
                _ => continue,
            };
            if let Some(v) = result.filter(|_| !held.is_empty()) {
                changed |= hold(f.values.entry(v).or_default(), held);
            }
        }
        changed
    }

    /// The stack slot that is the environment of the closure `op` makes, when it makes one: `{ code, environment }`.
    fn environment(&self, op: OpId) -> Option<OpId> {
        if self.name(op) != "struct.make" {
            return None;
        }
        let def = |v: ValueId| match self.module.value(v).def {
            crate::parser::ir::value::ValueDef::OpResult { op } => Some(op),
            _ => None,
        };
        let [code, environment] = self.module.op(op).operands.as_slice() else { return None };
        let cast = def(code.value).filter(|&o| self.name(o) == "builtin.unrealized_conversion_cast")?;
        def(self.module.op(cast).operands.first()?.value).filter(|&o| self.name(o) == "func.constant")?;
        def(environment.value).filter(|&o| self.name(o) == "llvm.alloca")
    }

    /// The offset and type of the field the `struct.extract` `op` takes out of a `whole`.
    fn field_of(&self, op: OpId, whole: TypeId) -> Option<(usize, TypeId)> {
        let ty = self.ctx.get_type(whole.base())?;
        let at = match self.threads.attr(op, "field")? {
            AttrValue::Str(s, _) => ty.field_index(self.module, self.module.get_string(*s))?,
            AttrValue::Int(id, _) => usize::try_from(self.module.get_int(*id)?).ok()?,
            _ => return None,
        };
        self.fields(whole)?.get(at).copied()
    }

    /// The effects of the call `op` on allocators, in the names of `f`.
    fn effects(&self, f: &Function<'_, '_>, op: OpId) -> (Vec<(Name, u8, OpId)>, Vec<usize>) {
        let mut operands = BTreeSet::new();
        let Some(call) = self.calls.get(&op) else { return (Vec::new(), Vec::new()) };
        let (called, skip, context) = (&call.targets, call.skip, call.context);
        let mut found = Vec::new();
        // the allocator a call is made on: its first operand, but for one of no size, which is given only the context
        let receiver = self.module.op(op).operands.first().map(|u| u.value);
        let mut on_receiver = |effect: u8| {
            let Some(v) = receiver.filter(|&v| context != Some(v)) else { return };
            operands.insert(0);
            found.extend(is(Self::of(f, v)).into_iter().map(|n| (n, effect, op)));
        };
        if call.ends {
            on_receiver(END);
        }
        if call.takes {
            on_receiver(TAKE);
        }
        for &t in called.iter() {
            let words = self.words.get(&t).copied().unwrap_or_default();
            if words.takes && self.targets.first_is_pointer(t) {
                on_receiver(TAKE);
            }
            if words.opens {
                on_receiver(DIVIDE);
            }
            if words.ends {
                on_receiver(END);
            }
        }
        let (mut seen, many) = (Seen::new(), called.len() > 1);
        for &t in called.iter() {
            for (name, &(effect, site)) in self.summaries.get(&t).into_iter().flat_map(|s| &s.effects) {
                // what the callee made for itself ends with it
                if matches!(name.root, Root::Made(_)) {
                    continue;
                }
                if let Root::Param(i) = name.root {
                    let at = self.operand(op, skip, i);
                    // (the context a call is passed is not one of its arguments)
                    if self.module.op(op).operands.get(at).is_some_and(|u| context != Some(u.value)) {
                        operands.insert(at);
                    }
                }
                // what a function that runs its body in a child region takes, it takes inside one
                let child = if effect & TAKE != 0 && self.words.get(&t).is_some_and(|w| w.rewinds) { CHILD } else { 0 };
                found.extend(self.substituted(&mut seen, many, f, op, skip, name).iter().map(|n| (n.clone(), effect | child, site)));
            }
        }
        found.retain(|x| x.0.path.last() != Some(&Step::Block));
        (found, operands.into_iter().collect())
    }
}

pub(crate) fn can_point(ctx: &Context, ty: TypeId, depth: u32) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Ptr | Type::Memref { .. } | Type::Unranked { .. }) => true,
        Some(Type::Struct { fields, .. }) => depth > 8 || fields.iter().any(|f| can_point(ctx, f.ty, depth + 1)),
        Some(Type::Array { elem, .. }) => depth > 8 || can_point(ctx, *elem, depth + 1),
        _ => false,
    }
}

/// What was worked out of a module.
#[derive(Default)]
pub(crate) struct Inferred {
    /// What each function does to allocators, and an op that does it.
    pub functions: AHashMap<OpId, BTreeMap<Name, (u8, OpId)>>,
    /// For each call, the operands it takes from, ends or divides.
    pub calls: AHashMap<OpId, Vec<usize>>,
    /// For each function that keeps what it is handed: `(into, from, view)`, parameters, and whether what is kept is a view
    /// (else it may be a closure, which borrows too).
    pub keeps: AHashMap<OpId, Vec<(usize, usize, bool)>>,
    /// For each call, the operands that what it calls hands back in its result.
    pub handed_back: AHashMap<OpId, Vec<usize>>,
    /// For each call, the operands that what it calls keeps in a global.
    pub kept_globally: AHashMap<OpId, Vec<usize>>,
    /// For each store into a global of a closure whose environment is on this stack: that environment.
    pub stored_globally: AHashMap<OpId, ValueId>,
    /// The functions whose result holds something of the context they are handed: an allocator of it, or a block of one.
    pub of_context: AHashSet<OpId>,
    /// For each function, the closure environments on its own stack that it hands back, or puts into what it was lent.
    pub escaping: AHashMap<OpId, Vec<OpId>>,
    /// The local slots whose blocks a function hands back.
    pub blocks: AHashMap<OpId, Vec<OpId>>,
    /// For each call, what it ends or divides, in the names of the function it is in.
    pub at: AHashMap<OpId, Vec<(Name, OpId)>>,
}

impl Inferred {
    /// Whether `f` does anything to what its parameter `i` is or holds.
    pub(crate) fn touches(&self, f: OpId, i: usize) -> bool {
        self.functions.get(&f).is_some_and(|e| e.keys().any(|n| n.root == Root::Param(i)))
    }

    /// Whether `f` takes from what its parameter `i` is or holds while a child region it opened is running.
    pub(crate) fn takes_in_child(&self, f: OpId, i: usize) -> bool {
        self.functions.get(&f).is_some_and(|e| e.iter().any(|(n, x)| n.root == Root::Param(i) && x.0 & CHILD != 0))
    }

    /// Whether `f` ends (resets, rewinds, drops) what its parameter `i` is or holds.
    pub(crate) fn ends(&self, f: OpId, i: usize) -> bool {
        self.functions.get(&f).is_some_and(|e| e.iter().any(|(n, x)| n.root == Root::Param(i) && x.0 & END != 0))
    }

    /// Whether `f` takes from an allocator held inside parameter `i` (i.e. may grow/reallocate the container).
    pub(crate) fn reallocates(&self, f: OpId, i: usize) -> bool {
        self.functions
            .get(&f)
            .is_some_and(|e| e.iter().any(|(n, x)| n.root == Root::Param(i) && !n.path.is_empty() && x.0 & TAKE != 0))
    }
}

pub(crate) fn infer(module: &Module, ctx: &Context) -> Inferred {
    let threads = Threads::new(module, ctx);
    summarize(module, ctx, &threads)
}

/// The positions in `functions`, each after those it calls, but for calls that go round in a cycle.
fn callees_first(functions: &[Function<'_, '_>], calls: &AHashMap<OpId, Call>) -> Vec<usize> {
    let position: AHashMap<OpId, usize> = functions.iter().enumerate().map(|(i, f)| (f.op, i)).collect();
    let callees: Vec<Vec<usize>> = functions
        .iter()
        .map(|f| {
            f.objects
                .ops
                .iter()
                .filter_map(|op| calls.get(op))
                .flat_map(|call| call.targets.iter().filter_map(|t| position.get(t).copied()))
                .collect()
        })
        .collect();
    let mut order = Vec::with_capacity(functions.len());
    let mut seen = vec![false; functions.len()];
    let mut stack = Vec::new();
    for root in 0..functions.len() {
        if std::mem::replace(&mut seen[root], true) {
            continue;
        }
        stack.push((root, 0));
        while let Some((at, next)) = stack.pop() {
            match callees[at].get(next) {
                Some(&callee) => {
                    stack.push((at, next + 1));
                    if !std::mem::replace(&mut seen[callee], true) {
                        stack.push((callee, 0));
                    }
                }
                None => order.push(at),
            }
        }
    }
    order
}

pub(crate) fn summarize(module: &Module, ctx: &Context, threads: &Threads<'_>) -> Inferred {
    let targets = Targets::new(module, ctx, threads);
    let mut naming =
        Naming { module, ctx, threads, targets, summaries: AHashMap::new(), calls: AHashMap::new(), words: AHashMap::new(), fields: AHashMap::new() };
    for f in threads.functions() {
        let says_end = threads.attr(f, "loans").is_some_and(|a| naming.targets.is_text(a, "end"));
        let words = Words {
            takes: threads.says(f, TAKES),
            opens: threads.says(f, "opens_region"),
            ends: says_end,
            rewinds: threads.says(f, "rewinds_scratch"),
            unseen: module.op(f).regions.first().is_none_or(|&r| module.region(r).blocks.is_empty()),
        };
        naming.words.insert(f, words);
    }
    let mut functions: Vec<Function> = threads
        .functions()
        .filter_map(|op| {
            let entry = module.op(op).regions.first().and_then(|&r| module.region(r).blocks.first().copied())?;
            let params = module.block(entry).args.to_vec();
            // Fast skip for pure scalar leaf functions (no pointer-like params, no calls, no memory ops).
            let any_ptr_param = params.iter().any(|&p| can_point(ctx, module.value(p).ty, 0));
            if !any_ptr_param {
                let mut has_mem_or_call = false;
                for inner in crate::parser::ir::walk::ops_under(module, op) {
                    if inner == op {
                        continue;
                    }
                    let n = module.get_string(module.op(inner).name);
                    if matches!(
                        n,
                        "func.call"
                            | "func.call_indirect"
                            | "dyn.call"
                            | "llvm.alloca"
                            | "llvm.load"
                            | "llvm.store"
                            | "memref.alloc"
                            | "memref.alloca"
                    ) {
                        has_mem_or_call = true;
                        break;
                    }
                }
                if !has_mem_or_call {
                    return None;
                }
            }
            let objects = Objects::of(threads, module, op);
            let mut f = Function { op, objects, params, values: AHashMap::new(), memory: BTreeMap::new(), writes: Writes::new(), taken: Vec::new(), ended: Vec::new(), handles: Default::default() };
            for (i, &p) in f.params.iter().enumerate() {
                if f.objects.incoming == Some(p) {
                    continue;
                }
                let pty = naming.ty(p);
                let mut leaves = Vec::new();
                naming.leaves(pty, 0, 0, &mut leaves);
                let whole = naming.is_pointer_like(pty) || threads.is_handle_ty(pty);
                let held: Held = leaves
                    .into_iter()
                    .map(|(at, _)| (at, if whole { Name::of(Root::Param(i)) } else { Name::of(Root::Param(i)).then(Step::Extract(at)) }))
                    .collect();
                if !held.is_empty() {
                    f.values.insert(p, held);
                }
            }
            Some(f)
        })
        .collect();
    // until nothing is added. Names are bounded in length and in number, so it ends; the count is a guard
    for f in &functions {
        for &op in &f.objects.ops {
            let name = naming.name(op);
            if name == "llvm.getelementptr"
                && let Some(&(v, _)) = module.op(op).results.first()
            {
                naming.fields.insert(v, threads.field(v));
            } else if matches!(name, "func.call" | "func.call_indirect" | "dyn.call") {
                let (targets, skip) = naming.targets.of(op);
                let dynamic = name == "dyn.call";
                let call = Call {
                    targets: targets.into(),
                    skip,
                    context: threads.context_argument(op),
                    ends: dynamic && threads.attr(op, "loans").is_some_and(|a| naming.targets.is_text(a, "end")),
                    takes: dynamic && threads.attr(op, "semantics").is_some_and(|a| naming.targets.has_word(a, TAKES)),
                };
                naming.calls.insert(op, call);
            }
        }
    }
    // only the callers of what changed are looked at again
    let mut callers: AHashMap<OpId, Vec<usize>> = AHashMap::new();
    for (i, f) in functions.iter().enumerate() {
        for call in f.objects.ops.iter().filter_map(|op| naming.calls.get(op)) {
            for &t in call.targets.iter() {
                let list = callers.entry(t).or_default();
                if list.last() != Some(&i) {
                    list.push(i);
                }
            }
        }
    }
    let order = callees_first(&functions, &naming.calls);
    let mut stale = vec![true; functions.len()];
    for _ in 0..64 {
        let mut changed = false;
        for &i in &order {
            if !std::mem::replace(&mut stale[i], false) {
                continue;
            }
            let f = &mut functions[i];
            // (every set is bounded, so it settles; the count is a guard against one that is not)
            for _ in 0..64 {
                if !naming.derive(f) {
                    break;
                }
                changed = true;
            }
            let mut summary = naming.summaries.get(&f.op).cloned().unwrap_or_default();
            summary.writes = f.writes.clone();
            let slots = &f.params[f.params.len().saturating_sub(threads.result_slots(f.op))..];
            let (mut taken, mut ended) = (Vec::new(), Vec::new());
            for &op in &f.objects.ops {
                let d = module.op(op);
                match (module.get_string(d.name), d.operands.as_slice()) {
                    ("func.return", values) => {
                        for u in values {
                            hold(&mut summary.returns, Naming::of(f, u.value).iter().cloned());
                        }
                    }
                    ("llvm.store", [value, slot]) if slots.contains(&slot.value) => {
                        _ = hold(&mut summary.returns, Naming::of(f, value.value).iter().cloned())
                    }
                    _ => {}
                }
                let (effects, operands) = naming.effects(f, op);
                if !operands.is_empty() {
                    taken.push((op, operands));
                }
                let mut over = Vec::new();
                for (name, effect, site) in effects {
                    if effect & (END | DIVIDE) != 0 {
                        over.push((name.clone(), site));
                    }
                    let name = if summary.effects.len() >= MANY { Name::of(name.root) } else { name };
                    summary.effects.entry(name).or_insert((0, site)).0 |= effect;
                }
                if !over.is_empty() {
                    ended.push((op, over));
                }
            }
            (f.taken, f.ended) = (taken, ended);
            if naming.summaries.get(&f.op) != Some(&summary) {
                naming.summaries.insert(f.op, summary);
                changed = true;
                for &caller in callers.get(&f.op).into_iter().flatten() {
                    stale[caller] = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut calls = AHashMap::new();
    let mut at = AHashMap::new();
    for f in &mut functions {
        calls.extend(f.taken.drain(..));
        at.extend(f.ended.drain(..));
    }
    let of_context = naming
        .summaries
        .iter()
        .filter(|(_, s)| s.returns.iter().any(|(_, name)| matches!(name.root, Root::Context(_))))
        .map(|(&f, _)| f)
        .collect();
    // (what the standard library keeps in its own globals it takes out again, as the scheduler does a task it waits for)
    let runtime: AHashSet<&str> = module
        .block_ops(module.module_block())
        .filter(|&op| threads.attr(op, "runtime").is_some() && module.get_string(module.op(op).name) == "llvm.mlir.global")
        .map(|op| module.get_ident(module.op(op).sym_name))
        .collect();
    let outlives = |root: &Root| matches!(root, Root::Global(name) if !runtime.contains(&**name));
    // the arguments of a call that what it calls keeps in a global
    let mut kept_globally: AHashMap<OpId, Vec<usize>> = AHashMap::new();
    // and those it hands back in its result
    let mut handed_back: AHashMap<OpId, Vec<usize>> = AHashMap::new();
    for (&op, call) in &naming.calls {
        let mut back: Vec<usize> = call
            .targets
            .iter()
            .filter_map(|t| naming.summaries.get(t))
            .flat_map(|s| &s.returns)
            // (the argument itself, not a copy of what is read through it)
            .filter(|(_, what)| !what.path.contains(&Step::Deref))
            .filter_map(|(_, what)| match what.root {
                Root::Param(from) => Some(naming.operand(op, call.skip, from)),
                _ => None,
            })
            .collect();
        back.sort_unstable();
        back.dedup();
        if !back.is_empty() {
            handed_back.insert(op, back);
        }
        let mut kept: Vec<usize> = call
            .targets
            .iter()
            .filter_map(|t| naming.summaries.get(t))
            .flat_map(|s| &s.writes)
            .filter_map(|(to, _, what, _)| match (&to.root, &what.root) {
                (to, &Root::Param(from)) if outlives(to) => Some(naming.operand(op, call.skip, from)),
                _ => None,
            })
            .collect();
        kept.sort_unstable();
        kept.dedup();
        if !kept.is_empty() {
            kept_globally.insert(op, kept);
        }
    }
    // a closure that a call handed back with its environment on this stack, stored in a global
    let mut stored_globally: AHashMap<OpId, ValueId> = AHashMap::new();
    for f in &functions {
        let envs: AHashSet<OpId> = f.objects.ops.iter().filter_map(|&op| naming.environment(op)).collect();
        if envs.is_empty() {
            continue;
        }
        for &op in &f.objects.ops {
            let d = module.op(op);
            let [value, slot] = d.operands.as_slice() else { continue };
            if module.get_string(d.name) != "llvm.store"
                || !Naming::of(f, slot.value).iter().any(|(_, n)| outlives(&n.root))
            {
                continue;
            }
            let env = Naming::of(f, value.value).iter().find_map(|(_, n)| match n.root {
                Root::Made(env) if envs.contains(&env) => module.op(env).results.first().map(|r| r.0),
                _ => None,
            });
            if let Some(env) = env {
                stored_globally.insert(op, env);
            }
        }
    }
    let mut escaping = AHashMap::new();
    for f in &functions {
        let Some(summary) = naming.summaries.get(&f.op) else { continue };
        let envs: AHashSet<OpId> = f.objects.ops.iter().filter_map(|&op| naming.environment(op)).collect();
        if envs.is_empty() {
            continue;
        }
        let returned = summary.returns.iter().map(|(_, name)| name);
        let written = summary.writes.iter().map(|w| &w.2);
        let mut out: Vec<OpId> = returned
            .chain(written)
            .filter_map(|name| match name.root {
                Root::Made(slot) if name.path.is_empty() && envs.contains(&slot) => Some(slot),
                _ => None,
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        if !out.is_empty() {
            escaping.insert(f.op, out);
        }
    }
    let mut blocks = AHashMap::new();
    for f in &functions {
        let Some(summary) = naming.summaries.get(&f.op) else { continue };
        let own: Vec<OpId> = summary
            .returns
            .iter()
            .filter_map(|(_, name)| match name.root {
                Root::Made(slot) if name.path.last() == Some(&Step::Block) && f.objects.ops.contains(&slot) => Some(slot),
                _ => None,
            })
            .collect();
        if !own.is_empty() {
            blocks.insert(f.op, own);
        }
    }
    let mut keeps = AHashMap::new();
    for (&f, summary) in &naming.summaries {
        let mut pairs: Vec<(usize, usize, bool)> = summary
            .writes
            .iter()
            // (where no view is put, what counts is the value handed over being put there, as a closure is: a copy of what is
            // read through it, such as the bytes of a string written to a buffer, keeps nothing of it)
            .filter(|(_, _, what, view)| *view || !what.path.contains(&Step::Deref))
            .filter_map(|(to, _, what, view)| match (&to.root, &what.root) {
                (&Root::Param(into), &Root::Param(from)) if into != from => Some((into, from, *view)),
                _ => None,
            })
            .collect();
        // one entry for a pair: a view, when anything put there is one
        pairs.sort_unstable_by_key(|&(into, from, view)| (into, from, !view));
        pairs.dedup_by_key(|&mut (into, from, _)| (into, from));
        if !pairs.is_empty() {
            keeps.insert(f, pairs);
        }
    }
    Inferred { functions: naming.summaries.into_iter().map(|(f, s)| (f, s.effects)).collect(), keeps, handed_back, kept_globally, stored_globally, blocks, calls, at, of_context, escaping }
}

/// `end(context.temp) take(param(0).8.*)`, sorted by name.
pub(crate) fn show(effects: &BTreeMap<Name, (u8, OpId)>) -> String {
    let mut out: BTreeMap<String, u8> = BTreeMap::new();
    for (name, &(effect, _)) in effects {
        let mut text = match &name.root {
            Root::Param(i) => format!("param({i})"),
            Root::Context(0) => "context.allocator".to_owned(),
            Root::Context(_) => "context.temp".to_owned(),
            Root::Global(global) => format!("global({global})"),
            Root::Made(_) => "made".to_owned(),
            Root::Unknown => "unknown".to_owned(),
        };
        for step in &name.path {
            match step {
                Step::Field(at) | Step::Extract(at) => text.push_str(&format!(".{at}")),
                Step::Deref => text.push_str(".*"),
                Step::Handle => text.push_str(".dyn"),
                Step::Block => text.push_str(".block"),
            }
        }
        *out.entry(text).or_default() |= effect;
    }
    let words = |e: u8| {
        [(TAKE, "take"), (CHILD, "in_child"), (END, "end"), (DIVIDE, "divide")].iter().filter(|x| e & x.0 != 0).map(|x| x.1).collect::<Vec<_>>().join("+")
    };
    out.iter().map(|(name, &e)| format!("{}({name})", words(e))).collect::<Vec<_>>().join(" ")
}

/// `explain-places` (see the module documentation).
#[derive(Default, Clone, Copy)]
pub struct ExplainPlacesPass;

impl Pass for ExplainPlacesPass {
    fn name(&self) -> &'static str {
        "explain-places"
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let module = cx.module();
        if target != module.root {
            return Ok(());
        }
        let ctx = cx.ctx();
        let inferred_all = infer(module, ctx);
        let found = &inferred_all.functions;
        let threads = Threads::new(module, ctx);
        for f in threads.functions() {
            let inferred = found.get(&f).map(show).unwrap_or_default();
            let marked: Vec<&str> =
                ["invalidates_views", "opens_region"].into_iter().filter(|w| threads.says(f, w)).collect();
            if !inferred.is_empty() || !marked.is_empty() {
                println!("places {} inferred=[{inferred}] marked=[{}]", module.get_ident(module.op(f).sym_name), marked.join(" "));
            }
            if let Some(pairs) = inferred_all.keeps.get(&f) {
                let pairs: Vec<String> = pairs.iter().map(|(into, from, _)| format!("{from} in {into}")).collect();
                println!("keeps {} [{}]", module.get_ident(module.op(f).sym_name), pairs.join(", "));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testing::convert::run;

    /// One function resets what it is handed; the callers hand it a global, one they made, one held two fields down, and one
    /// behind more pointers than a path follows.
    #[test]
    fn a_reset_is_named_by_what_the_caller_passed() {
        let c = run("llvm.mlir.global internal @shared() : !llvm.ptr
func.func private @wipe(%a: !llvm.ptr) {
  dyn.call %a, %a, \"Allocator\"[3]() {recv = \"mut\", loans = \"end\", contextless} : () -> ()
  func.return
}
func.func private @global() {
  %g = llvm.mlir.addressof @shared : !llvm.ptr
  func.call @wipe(%g) : (!llvm.ptr) -> ()
  func.return
}
func.func private @own() {
  %one = arith.constant 1 : i64
  %mine = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  func.call @wipe(%mine) : (!llvm.ptr) -> ()
  func.return
}
func.func private @field(%h: !llvm.ptr) {
  %inner = llvm.getelementptr %h[8] : (!llvm.ptr) -> !llvm.ptr, i8
  %arena = llvm.getelementptr %inner[16] : (!llvm.ptr) -> !llvm.ptr, i8
  func.call @wipe(%arena) : (!llvm.ptr) -> ()
  func.return
}
func.func private @far(%h: !llvm.ptr) {
  %a = llvm.load %h : !llvm.ptr -> !llvm.ptr
  %b = llvm.load %a : !llvm.ptr -> !llvm.ptr
  %c = llvm.load %b : !llvm.ptr -> !llvm.ptr
  func.call @wipe(%c) : (!llvm.ptr) -> ()
  func.return
}");
        assert!(!c.has_error, "{}", c.diagnostics);
        let found = super::infer(&c.module, &c.ctx).functions;
        let of = |name: &str| {
            let f = found.iter().find(|(f, _)| c.module.get_ident(c.module.op(**f).sym_name) == name);
            f.map(|(_, e)| super::show(e)).unwrap_or_default()
        };
        assert_eq!(of("wipe"), "end(param(0))");
        assert_eq!(of("global"), "end(global(shared))");
        assert_eq!(of("own"), "end(made)");
        assert_eq!(of("field"), "end(param(0).24)");
        assert_eq!(of("far"), "end(unknown)");
    }

    fn takes(c: &crate::parser::ir::module::Module, found: &super::Inferred) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = found
            .functions
            .iter()
            .map(|(&f, e)| (c.get_ident(c.op(f).sym_name).to_owned(), super::show(e)))
            .filter(|x| !x.1.is_empty())
            .collect();
        out.sort();
        out
    }

    /// `@grab` says it takes from `self`; `@push` reaches it through a field of what it is given, and `@twice` through `@push`.
    #[test]
    fn what_takes_from_a_parameter_is_inferred_through_calls() {
        let c = run(
            "func.func private @grab(%self: !llvm.ptr) attributes {semantics = \"takes_from_self\"} {
  func.return
}
func.func private @push(%vec: !llvm.ptr, %x: i64) {
  %field = llvm.getelementptr %vec[8] : (!llvm.ptr) -> !llvm.ptr, i8
  %a = llvm.load %field : !llvm.ptr -> !llvm.ptr
  func.call @grab(%a) : (!llvm.ptr) -> ()
  func.return
}
func.func private @twice(%x: i64, %vec: !llvm.ptr) {
  func.call @push(%vec, %x) : (!llvm.ptr, i64) -> ()
  func.return
}
func.func private @reads(%vec: !llvm.ptr) {
  %a = llvm.load %vec : !llvm.ptr -> i64
  func.return
}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let found = takes(&c.module, &super::infer(&c.module, &c.ctx));
        let of = |f: &str, e: &str| (f.to_owned(), e.to_owned());
        assert_eq!(found, [of("push", "take(param(0).8.*)"), of("twice", "take(param(1).8.*)")]);
    }

    /// `@uses` takes from the temporary allocator of its context, so `@calls` does too; `@local` puts an allocator of its own
    /// there first, so what `@uses` takes under it is that one's.
    #[test]
    fn the_allocators_of_the_context_are_places_of_their_own() {
        let context = "struct<allocator: struct<data: !llvm.ptr, vtable: !llvm.ptr>, temp: struct<data: !llvm.ptr, vtable: !llvm.ptr>, n: i64>";
        let text = "func.func private @grab(%self: !llvm.ptr) attributes {semantics = \"takes_from_self\"} {
  func.return
}
func.func private @uses(%ctx: !llvm.ptr) attributes {context_param} {
  %field = llvm.getelementptr %ctx[16] : (!llvm.ptr) -> !llvm.ptr, i8
  %handle = llvm.load %field : !llvm.ptr -> CTX_HANDLE
  %data = struct.extract %handle, data : CTX_HANDLE
  func.call @grab(%data) : (!llvm.ptr) -> ()
  func.return
}
func.func private @calls(%ctx: !llvm.ptr) attributes {context_param} {
  func.call @uses(%ctx) : (!llvm.ptr) -> ()
  func.return
}
func.func private @local(%mine: CTX_HANDLE, %ctx: !llvm.ptr) attributes {context_param} {
  %one = arith.constant 1 : i64
  %new = llvm.alloca %one x CTX : (i64) -> !llvm.ptr
  %old = llvm.load %ctx : !llvm.ptr -> CTX
  llvm.store %old, %new : CTX, !llvm.ptr
  %field = llvm.getelementptr %new[16] : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.store %mine, %field : CTX_HANDLE, !llvm.ptr
  func.call @uses(%new) : (!llvm.ptr) -> ()
  func.return
}"
        .replace("CTX_HANDLE", "struct<data: !llvm.ptr, vtable: !llvm.ptr>")
        .replace("CTX", context);
        let c = run(&text);
        assert!(!c.has_error, "{}", c.diagnostics);
        let found = takes(&c.module, &super::infer(&c.module, &c.ctx));
        let of = |f: &str, e: &str| (f.to_owned(), e.to_owned());
        assert_eq!(
            found,
            [of("calls", "take(context.temp)"), of("local", "take(param(0))"), of("uses", "take(context.temp)")]
        );
    }

    /// `@grows` and `@resets` hand `@wipe` or `@fill` an arena of their own that holds their parameter: taking through it
    /// takes from the parameter, resetting it resets only the arena.
    #[test]
    fn what_holds_an_allocator_is_not_it() {
        let c = run(
            "func.func private @grab(%self: !llvm.ptr) attributes {semantics = \"takes_from_self\"} {
  func.return
}
func.func private @fill(%arena: !llvm.ptr) {
  %backing = llvm.load %arena : !llvm.ptr -> !llvm.ptr
  func.call @grab(%backing) : (!llvm.ptr) -> ()
  func.return
}
func.func private @grows(%heap: !llvm.ptr) {
  %one = arith.constant 1 : i64
  %mine = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  llvm.store %heap, %mine : !llvm.ptr, !llvm.ptr
  func.call @fill(%mine) : (!llvm.ptr) -> ()
  func.return
}
func.func private @resets(%heap: !llvm.ptr) {
  %one = arith.constant 1 : i64
  %mine = llvm.alloca %one x i64 : (i64) -> !llvm.ptr
  llvm.store %heap, %mine : !llvm.ptr, !llvm.ptr
  dyn.call %mine, %heap, \"Allocator\"[3]() {recv = \"mut\", loans = \"end\", contextless} : () -> ()
  func.return
}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let found = takes(&c.module, &super::infer(&c.module, &c.ctx));
        let of = |f: &str, e: &str| (f.to_owned(), e.to_owned());
        assert_eq!(found, [of("fill", "take(param(0).*)"), of("grows", "take(param(0))"), of("resets", "end(made)")]);
    }

    /// `@point` puts its second argument into what its first is: `@redirect`'s reset through it is of either.
    #[test]
    fn what_a_callee_writes_into_an_argument_is_there_after() {
        let c = run(
            "func.func private @point(%h: !llvm.ptr, %p: !llvm.ptr) {
  llvm.store %p, %h : !llvm.ptr, !llvm.ptr
  func.return
}
func.func private @redirect(%other: !llvm.ptr, %held: !llvm.ptr) {
  %one = arith.constant 1 : i64
  %h = llvm.alloca %one x !llvm.ptr : (i64) -> !llvm.ptr
  llvm.store %other, %h : !llvm.ptr, !llvm.ptr
  func.call @point(%h, %held) : (!llvm.ptr, !llvm.ptr) -> ()
  %a = llvm.load %h : !llvm.ptr -> !llvm.ptr
  dyn.call %a, %a, \"Allocator\"[3]() {recv = \"mut\", loans = \"end\", contextless} : () -> ()
  func.return
}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let found = takes(&c.module, &super::infer(&c.module, &c.ctx));
        assert_eq!(found, [("redirect".to_owned(), "end(param(0)) end(param(1))".to_owned())]);
    }
}
