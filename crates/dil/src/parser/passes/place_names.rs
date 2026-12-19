//! Which allocators a function ends, divides or takes from, **by name** (`place-tree.md`, section 12, step 1). No rule reads
//! this: `explain-places` prints it, to be held against what the region tree resolves.
//!
//! A value points to a set of names. A name is a root (a parameter, an allocator of the context, a global, something made
//! here, or nothing that can be told) and a path into it. A path follows fields and at most [`DEREFS`] loads through a
//! pointer; past that, or past [`STEPS`], it is `unknown`. A `Dyn` handle and its data are one name.

use std::collections::{BTreeMap, BTreeSet};

use ahash::AHashMap;
use dark_lang_adt::arena::ArenaKey as _;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, ValueId},
        module::Module,
        walk::ops_under,
    },
    passes::{forward_context::Objects, region_tree::Targets, threads::Threads},
};

const DEREFS: usize = 2;
const STEPS: usize = 8;
/// Names one value or function may have before they are all taken to be `unknown`.
const MANY: usize = 32;

const TAKE: u8 = 1;
pub(crate) const END: u8 = 2;
pub(crate) const DIVIDE: u8 = 4;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Root {
    Param(usize),
    /// An allocator of the context: 0 the default one, 1 the temporary one.
    Context(usize),
    Global(String),
    /// A local slot, or what a call made: its op's index.
    Made(u32),
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Step {
    /// A field, by its byte offset.
    Field(usize),
    Deref,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct Name {
    pub root: Root,
    pub path: Vec<Step>,
}

impl Name {
    fn of(root: Root) -> Self {
        Self { root, path: Vec::new() }
    }

    fn unknown() -> Self {
        Self::of(Root::Unknown)
    }

    fn then(&self, step: Step) -> Self {
        if self.root == Root::Unknown {
            return self.clone();
        }
        let mut out = self.clone();
        match (out.path.last_mut(), step) {
            (_, Step::Field(0)) => {}
            (Some(Step::Field(at)), Step::Field(more)) => *at += more,
            _ => out.path.push(step),
        }
        let derefs = out.path.iter().filter(|&&s| s == Step::Deref).count();
        if derefs > DEREFS || out.path.len() > STEPS || matches!(out.path.last(), Some(Step::Field(at)) if *at > 1 << 16) {
            return Self::unknown();
        }
        out
    }
}

type Names = BTreeSet<Name>;

fn add(into: &mut Names, from: &Names) -> bool {
    let before = into.len();
    into.extend(from.iter().cloned());
    if into.len() > MANY {
        *into = Names::from([Name::unknown()]);
    }
    into.len() != before
}

/// What is known of a function, in its own names.
#[derive(Clone, Default, PartialEq)]
struct Summary {
    /// What is done to each, and an op that does it.
    effects: BTreeMap<Name, (u8, OpId)>,
    /// What it hands back points to.
    returns: Names,
}

struct Function<'t, 'a> {
    op: OpId,
    objects: Objects<'t, 'a>,
    params: Vec<ValueId>,
    values: AHashMap<ValueId, Names>,
    /// What was put in each local slot, by the slot and the path into it.
    memory: AHashMap<(u32, Vec<Step>), Names>,
}

struct Naming<'t, 'a> {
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

    fn points(&self, v: ValueId) -> bool {
        super::place_infer::can_point(self.ctx, self.module.value(v).ty, 0)
    }

    fn of(f: &Function<'_, '_>, v: ValueId) -> Names {
        f.values.get(&v).cloned().unwrap_or_default()
    }

    /// What is read through a pointer with these names.
    fn load(f: &Function<'_, '_>, pointer: &Names) -> Names {
        let mut out = Names::new();
        for name in pointer {
            let Root::Made(slot) = name.root else {
                add(&mut out, &Names::from([name.then(Step::Deref)]));
                continue;
            };
            // one of ours: what was put at that path, or else anywhere in it
            match f.memory.get(&(slot, name.path.clone())) {
                Some(held) => _ = add(&mut out, held),
                None => {
                    for (_, held) in f.memory.iter().filter(|(k, _)| k.0 == slot) {
                        add(&mut out, held);
                    }
                }
            }
        }
        out
    }

    /// The allocator `which` of the context object `object` as `user` sees it.
    fn context(f: &Function<'_, '_>, object: Option<ValueId>, user: OpId, which: usize) -> Names {
        match object.and_then(|o| f.objects.handle(o, which * 16, user, 0)) {
            Some(v) => Self::of(f, v),
            None => Names::from([Name::of(Root::Context(which))]),
        }
    }

    fn passed_context(&self, f: &Function<'_, '_>, op: OpId, which: usize) -> Names {
        let passed = self.threads.context_argument(op).and_then(|c| f.objects.places.get(&c));
        Self::context(f, passed.filter(|p| p.1 == 0).map(|p| p.0), op, which)
    }

    /// A callee's name, as the caller of `op` knows it.
    fn substitute(&self, f: &Function<'_, '_>, op: OpId, skip: usize, name: &Name) -> Names {
        let mut names = match name.root {
            Root::Param(i) => {
                let dynamic = self.name(op) == "dyn.call";
                let at = if dynamic && i == 0 { 0 } else { i + skip };
                self.module.op(op).operands.get(at).map_or_else(Names::new, |u| Self::of(f, u.value))
            }
            Root::Context(which) => self.passed_context(f, op, which),
            Root::Global(_) | Root::Unknown => Names::from([Name::of(name.root.clone())]),
            Root::Made(_) => Names::from([Name::of(Root::Made(op.index()))]),
        };
        if matches!(name.root, Root::Made(_)) {
            return names;
        }
        for &step in &name.path {
            names = match step {
                Step::Field(_) => names.iter().map(|n| n.then(step)).collect(),
                Step::Deref => Self::load(f, &names),
            };
        }
        names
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
                    let names = Self::of(f, passed.value);
                    changed |= add(f.values.entry(*arg).or_default(), &names);
                }
            }
            let result = d.results.first().map(|r| r.0);
            let names = match self.name(op) {
                "llvm.alloca" => Names::from([Name::of(Root::Made(op.index()))]),
                "llvm.mlir.addressof" => match self.threads.attr(op, "global_name") {
                    Some(AttrValue::SymbolRef(path, _)) => match self.threads.resolve(op, path) {
                        // constant data is no allocator: a handle's vtable would otherwise name what the handle is on
                        Some(global) if self.threads.attr(global, "constant").is_some() => continue,
                        Some(global) => {
                            Names::from([Name::of(Root::Global(self.module.get_ident(self.module.op(global).sym_name).to_owned()))])
                        }
                        None => Names::from([Name::unknown()]),
                    },
                    _ => Names::from([Name::unknown()]),
                },
                "llvm.getelementptr" => {
                    let Some(v) = result else { continue };
                    let (base, offset) = self.threads.field(v);
                    match f.objects.places.get(&v) {
                        // the address of a handle of a context is that handle
                        Some(&(object, at)) if at < 32 && base != v => Self::context(f, Some(object), op, at / 16),
                        _ if base != v => Self::of(f, base).iter().map(|n| n.then(Step::Field(offset))).collect(),
                        // an index that is not known: somewhere in what the base is
                        _ => first.map_or_else(Names::new, |b| Self::of(f, b)),
                    }
                }
                "llvm.load" => {
                    let Some(pointer) = first else { continue };
                    match f.objects.places.get(&pointer) {
                        Some(&(object, at)) if at < 32 && result.is_some_and(|r| self.points(r)) => {
                            Self::context(f, Some(object), op, at / 16)
                        }
                        _ => Self::load(f, &Self::of(f, pointer)),
                    }
                }
                "llvm.store" => {
                    let [value, slot] = d.operands.as_slice() else { continue };
                    let names = Self::of(f, value.value);
                    if !names.is_empty() {
                        for name in Self::of(f, slot.value) {
                            if let Root::Made(made) = name.root {
                                changed |= add(f.memory.entry((made, name.path)).or_default(), &names);
                            }
                        }
                    }
                    continue;
                }
                // a value put together points to what its parts do, and a part to what the whole does
                "struct.make" | "struct.extract" | "llvm.extractvalue" | "llvm.insertvalue" => {
                    let mut names = Names::new();
                    for u in &d.operands {
                        add(&mut names, &Self::of(f, u.value));
                    }
                    names
                }
                "func.call" | "func.call_indirect" | "dyn.call" => {
                    let (called, skip) = self.targets.of(op);
                    let mut names = Names::new();
                    for t in called {
                        // a block handed out is not the allocator, and a region that was opened is a new one
                        if self.threads.says(t, "takes_from_self") {
                            continue;
                        }
                        if self.threads.says(t, "opens_region") {
                            add(&mut names, &Names::from([Name::of(Root::Made(op.index()))]));
                            continue;
                        }
                        for name in self.summaries.get(&t).into_iter().flat_map(|s| &s.returns) {
                            add(&mut names, &self.substitute(f, op, skip, name));
                        }
                    }
                    // what it writes where the result is wanted is its result too
                    for (i, u) in d.operands.iter().enumerate() {
                        if f.objects.is_result_slot(op, i) && !names.is_empty() {
                            for slot in Self::of(f, u.value) {
                                if let Root::Made(made) = slot.root {
                                    changed |= add(f.memory.entry((made, slot.path)).or_default(), &names);
                                }
                            }
                        }
                    }
                    names
                }
                _ => continue,
            };
            if let Some(v) = result.filter(|&v| self.points(v) && !names.is_empty()) {
                changed |= add(f.values.entry(v).or_default(), &names);
            }
        }
        changed
    }

    /// The effects of the call `op` on allocators, in the names of `f`.
    fn effects(&self, f: &Function<'_, '_>, op: OpId) -> Vec<(Name, u8, OpId)> {
        if !matches!(self.name(op), "func.call" | "func.call_indirect" | "dyn.call") {
            return Vec::new();
        }
        let (called, skip) = self.targets.of(op);
        let mut found = Vec::new();
        // the allocator a call is made on: its first operand, but for one of no size, which is given only the context
        let receiver = self.module.op(op).operands.first().map(|u| u.value);
        let mut on_receiver = |effect: u8| {
            let Some(v) = receiver.filter(|&v| self.threads.context_argument(op) != Some(v)) else { return };
            found.extend(Self::of(f, v).into_iter().map(|n| (n, effect, op)));
        };
        if self.name(op) == "dyn.call" {
            if self.threads.attr(op, "loans").is_some_and(|a| self.targets.is_text(a, "end")) {
                on_receiver(END);
            }
            if self.threads.attr(op, "semantics").is_some_and(|a| self.targets.has_word(a, "takes_from_self")) {
                on_receiver(TAKE);
            }
        }
        for &t in &called {
            if self.threads.says(t, "takes_from_self") && self.targets.first_is_pointer(t) {
                on_receiver(TAKE);
            }
            if self.threads.says(t, "opens_region") {
                on_receiver(DIVIDE);
            }
            if self.threads.attr(t, "loans").is_some_and(|a| self.targets.is_text(a, "end")) {
                on_receiver(END);
            }
        }
        for t in called {
            for (name, &(effect, site)) in self.summaries.get(&t).into_iter().flat_map(|s| &s.effects) {
                // what the callee made for itself ends with it
                if matches!(name.root, Root::Made(_)) {
                    continue;
                }
                found.extend(self.substitute(f, op, skip, name).into_iter().map(|n| (n, effect, site)));
            }
        }
        found
    }
}

/// Each function's effects, by name, for `explain-places`.
pub(crate) fn infer(module: &Module, ctx: &Context) -> AHashMap<OpId, BTreeMap<Name, u8>> {
    let threads = Threads::new(module, ctx);
    summarize(module, ctx, &threads)
        .into_iter()
        .map(|(f, s)| (f, s.into_iter().map(|(name, (effect, _))| (name, effect)).collect::<BTreeMap<_, _>>()))
        .filter(|(_, e)| !e.is_empty())
        .collect()
}

/// What each function does to allocators, and an op that does it.
pub(crate) fn summarize(module: &Module, ctx: &Context, threads: &Threads<'_>) -> AHashMap<OpId, BTreeMap<Name, (u8, OpId)>> {
    let targets = Targets::new(module, ctx, threads);
    let mut naming = Naming { module, ctx, threads, targets, summaries: AHashMap::new() };
    let mut functions: Vec<Function> = threads
        .functions()
        .filter_map(|op| {
            let entry = module.op(op).regions.first().and_then(|&r| module.region(r).blocks.first().copied())?;
            let params = module.block(entry).args.to_vec();
            let objects = Objects::of(threads, module, op);
            let mut f = Function { op, objects, params, values: AHashMap::new(), memory: AHashMap::new() };
            for (i, &p) in f.params.iter().enumerate() {
                if f.objects.incoming != Some(p) && naming.points(p) {
                    f.values.insert(p, Names::from([Name::of(Root::Param(i))]));
                }
            }
            debug_assert!(ops_under(module, op).len() == f.objects.ops.len());
            Some(f)
        })
        .collect();
    // until nothing is added. Names are bounded in length and in number, so it ends; the count is a guard
    for _ in 0..64 {
        let mut changed = false;
        for f in &mut functions {
            while naming.derive(f) {
                changed = true;
            }
            let mut summary = naming.summaries.get(&f.op).cloned().unwrap_or_default();
            let slots = &f.params[f.params.len().saturating_sub(threads.result_slots(f.op))..];
            for &op in &f.objects.ops {
                let d = module.op(op);
                match (module.get_string(d.name), d.operands.as_slice()) {
                    ("func.return", values) => {
                        for u in values {
                            add(&mut summary.returns, &Naming::of(f, u.value));
                        }
                    }
                    ("llvm.store", [value, slot]) if slots.contains(&slot.value) => {
                        _ = add(&mut summary.returns, &Naming::of(f, value.value))
                    }
                    _ => {}
                }
                for (name, effect, site) in naming.effects(f, op) {
                    summary.effects.entry(name).or_insert((0, site)).0 |= effect;
                }
            }
            if naming.summaries.get(&f.op) != Some(&summary) {
                naming.summaries.insert(f.op, summary);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    naming.summaries.into_iter().map(|(f, s)| (f, s.effects)).collect()
}

/// `end(context.temp) take(param(0).8.*)`, sorted by name.
pub(crate) fn show(effects: &BTreeMap<Name, u8>) -> String {
    let mut out: BTreeMap<String, u8> = BTreeMap::new();
    for (name, &effect) in effects {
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
                Step::Field(at) => text.push_str(&format!(".{at}")),
                Step::Deref => text.push_str(".*"),
            }
        }
        *out.entry(text).or_default() |= effect;
    }
    let words = |e: u8| {
        [(TAKE, "take"), (END, "end"), (DIVIDE, "divide")].iter().filter(|x| e & x.0 != 0).map(|x| x.1).collect::<Vec<_>>().join("+")
    };
    out.iter().map(|(name, &e)| format!("{}({name})", words(e))).collect::<Vec<_>>().join(" ")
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
        let found = super::infer(&c.module, &c.ctx);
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
}
