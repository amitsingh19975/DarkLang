//! `verify-ownership`: who owns a `memref` or `ptr`, checked where the program says so.
//!
//! Ownership is written as attributes, and nothing else changes: a parameter or result has a mode
//! (`{own}`, `{borrow}`, `{mut}`, `{out}`). The result of `memref.alloc` is always owned, and
//! `memref.dealloc` frees only an owned value. The result of `memref.alloca` is the frame's: it can be
//! lent but not freed, returned, stored or given away (`E173`). Any other value with no mode is not
//! checked beyond use after a move.
//!
//! ```text
//! func.func private @take(memref<?xi32> {own})
//! func.func @peek(%a: memref<?xi32> {borrow}) -> i32 { … }     reads, never writes or frees
//! func.func @fill(%a: memref<?xi32> {mut}) { … }               reads and writes, never frees
//! func.func @init(%s: memref<i32> {out}) { … }                 uninitialized; written on every path
//! func.func @make(%n: index) -> memref<?xi32> attributes {res_attrs = [{own}]} { … }
//! ```
//!
//! A value is consumed by `memref.dealloc`, by an `{own}` parameter, by returning it as an `{own}`
//! result, by a branch that passes it on, by a store of it, and by `memref.cast` (the result is the
//! same object, so it is owned in turn). It cannot be used after that. A borrow lasts the call:
//! it needs no lifetime. The checks are a forward dataflow over each function's blocks: the values
//! that may have been consumed, may still be owned, and may not have been written yet.
//!
//! Functions are found by name, whole-module: a call to a function that is not here is unchecked.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};
use dark_lang_diagnostics::{
    errors::Diag,
    errors::diganostic_error::{
        AliasInCall, BadOwnershipMode, ConsumeBorrowed, MixedOwnership, OutNotInitialized,
        FreeUnowned, OwnershipLeak, ReadUninitialized, StackEscapes, UseAfterMove, WriteThroughBorrow,
    },
};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, ValueId},
        module::Module,
        types::Type,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassLoc, PassResult},
    rewrite::Matchers,
};

/// Checks the ownership modes under the target. `leaks` also reports an owned value that a path
/// ends without consuming.
#[derive(Clone, Copy, Default)]
pub struct OwnershipVerifyPass {
    pub leaks: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Own,
    Borrow,
    Mut,
    Out,
}

impl Mode {
    const KEYS: [(&'static str, Mode); 4] = [
        ("own", Mode::Own),
        ("borrow", Mode::Borrow),
        ("mut", Mode::Mut),
        ("out", Mode::Out),
    ];

    fn name(self) -> &'static str {
        Mode::KEYS.iter().find(|(_, m)| *m == self).map_or("", |(k, _)| k)
    }
}

/// What a value is, for the checks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Owned,
    Borrowed,
    Exclusive,
    Out,
    /// A `memref.alloca`: owned by the frame, which frees it when the function returns.
    Stack,
}

impl Kind {
    fn of(mode: Mode) -> Kind {
        match mode {
            Mode::Own => Kind::Owned,
            Mode::Borrow => Kind::Borrowed,
            Mode::Mut => Kind::Exclusive,
            Mode::Out => Kind::Out,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Kind::Owned => "own",
            Kind::Borrowed => "borrow",
            Kind::Exclusive => "mut",
            Kind::Out => "out",
            Kind::Stack => "stack",
        }
    }
}

/// The modes of a function's parameters and results.
#[derive(Default, Clone)]
struct Sig {
    params: Vec<Option<Mode>>,
    results: Vec<Option<Mode>>,
}

/// The one mode a dictionary names, or why it names several.
fn mode_of(module: &Module, dict: &AttrValue) -> Result<Option<Mode>, String> {
    let AttrValue::Dict(items, _) = dict else {
        return Ok(None);
    };
    let mut found: Option<Mode> = None;
    for (key, _) in items {
        let text = module.get_string(*key);
        if let Some(&(_, mode)) = Mode::KEYS.iter().find(|(k, _)| *k == text) {
            if let Some(first) = found {
                return Err(format!("both {{{}}} and {{{}}}", first.name(), mode.name()));
            }
            found = Some(mode);
        }
    }
    Ok(found)
}

fn modes(module: &Module, list: Option<&AttrValue>, len: usize, bad: &mut Vec<String>) -> Vec<Option<Mode>> {
    let mut out = vec![None; len];
    if let Some(AttrValue::List(items, _)) = list {
        for (i, item) in items.iter().enumerate().take(len) {
            match mode_of(module, item) {
                Ok(m) => out[i] = m,
                Err(why) => bad.push(why),
            }
        }
    }
    out
}

/// A type that has an owner: a `memref` or a `ptr`.
fn ownable(ctx: &Context, ty: crate::parser::ir::ids::TypeId) -> bool {
    matches!(
        ctx.get_type(ty),
        Some(Type::Memref { .. } | Type::Unranked { memref: true, .. } | Type::Ptr)
    )
}

struct Checks<'a> {
    module: &'a Module,
    ctx: &'a Context,
    sigs: AHashMap<IdentifierId, Sig>,
    leaks: bool,
}

impl Pass for OwnershipVerifyPass {
    fn name(&self) -> &'static str {
        if self.leaks { "verify-ownership-leaks" } else { "verify-ownership" }
    }

    fn effect(&self) -> Effect {
        Effect::ReadOnly
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        // most programs name no mode: look in the arena before walking the tree
        let (func, alloc, alloca) = (
            module.intern_string("func.func"),
            module.intern_string("memref.alloc"),
            module.intern_string("memref.alloca"),
        );
        let m = Matchers::new(module, ctx);
        let used = module.ops.iter().any(|(id, op)| {
            op.name == alloc
                || op.name == alloca
                || (op.name == func && (m.attr(id, "arg_attrs").is_some() || m.attr(id, "res_attrs").is_some()))
        });
        if !used {
            return Ok(());
        }
        let ops = ops_under(module, target);
        let functions: Vec<OpId> = ops.iter().copied().filter(|&o| module.op(o).name == func).collect();

        let mut found: Vec<Finding> = Vec::new();
        let mut sigs = AHashMap::new();
        for &f in &functions {
            let data = module.op(f);
            if !data.sym_name.is_valid() {
                continue;
            }
            let Some(AttrValue::Type(ty, _)) = m.attr(f, "function_type") else { continue };
            let Some(Type::Func(sig)) = ctx.get_type(ty.base()) else { continue };
            let mut bad = Vec::new();
            let params = modes(module, m.attr(f, "arg_attrs"), sig.inputs.len(), &mut bad);
            let results = modes(module, m.attr(f, "res_attrs"), sig.outputs.len(), &mut bad);
            for (mode, ty) in params.iter().zip(&sig.inputs).chain(results.iter().zip(&sig.outputs)) {
                if mode.is_some() && !ownable(ctx, ty.base()) {
                    bad.push("a mode on a type that is not a memref or a ptr".to_owned());
                }
            }
            for why in bad {
                found.push(Finding::new(f, BadOwnershipMode::diag(&why)));
            }
            if params.iter().chain(&results).any(Option::is_some) {
                sigs.insert(data.sym_name, Sig { params, results });
            }
        }

        let checks = Checks { module, ctx, sigs, leaks: self.leaks };
        for &f in &functions {
            checks.function(f, &mut found);
        }
        let failed = !found.is_empty();
        for f in found {
            cx.diagnostics().error_with(f.loc, f.diag, |mut b| {
                for (tone, loc, text) in f.labels {
                    b = match tone {
                        Tone::Note => b.note_at_loc(loc, text),
                        Tone::Moved => b.error_at_loc(loc, text),
                    };
                }
                b
            });
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
}

/// What a use does to a value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    /// Only has to be there.
    Touch,
    Read,
    Write,
    /// Read, then written.
    Update,
    Consume,
    /// Consumed by `memref.dealloc`, which wants an owner.
    Free,
    /// Handed on by a branch: an owned value moves, the others go along.
    Pass,
    /// Leaves the function (returned without being owned by the caller).
    Escape,
}

/// Where and why a value was consumed: shown at the later use, like Rust's "value moved here".
#[derive(Clone, PartialEq, Eq)]
struct Moved {
    op: OpId,
    index: Option<usize>,
    /// What took it: "`@take` takes ownership: its parameter 1 is `{own}`".
    how: String,
    fix: String,
}

#[derive(Clone, Default, PartialEq, Eq)]
struct State {
    /// May have been consumed.
    moved: AHashMap<ValueId, Moved>,
    /// May still be owned.
    live: AHashSet<ValueId>,
    /// May not have been written (`{out}`).
    uninit: AHashSet<ValueId>,
}

impl State {
    fn join(&mut self, other: &State) {
        for (v, m) in &other.moved {
            // the first path that moved it names the move
            self.moved.entry(*v).or_insert_with(|| m.clone());
        }
        self.live.extend(other.live.iter().copied());
        self.uninit.extend(other.uninit.iter().copied());
    }
}

/// How a label reads: where it came from (a note), or where the value was moved (an error).
#[derive(Clone, Copy)]
enum Tone {
    Note,
    Moved,
}

/// One thing wrong, with the places that explain it.
struct Finding {
    loc: PassLoc,
    diag: Diag,
    labels: Vec<(Tone, PassLoc, String)>,
}

impl Finding {
    fn new(loc: impl Into<PassLoc>, diag: Diag) -> Self {
        Finding { loc: loc.into(), diag, labels: Vec::new() }
    }

    fn note(mut self, loc: impl Into<PassLoc>, text: impl Into<String>) -> Self {
        self.labels.push((Tone::Note, loc.into(), text.into()));
        self
    }

    fn moved(mut self, loc: impl Into<PassLoc>, text: impl Into<String>) -> Self {
        self.labels.push((Tone::Moved, loc.into(), text.into()));
        self
    }
}

/// What consumes a value at an operand: for the message, the lifetime that ends, and the way out.
struct Consumption {
    /// "be freed by `memref.dealloc`"
    action: String,
    /// "`memref.dealloc` frees it"
    how: String,
    fix: String,
}

impl Checks<'_> {
    fn name(&self, v: ValueId) -> String {
        let value = self.module.value(v);
        if value.name.is_valid() {
            format!("%{}", self.module.get_ident(value.name))
        } else {
            "this value".to_owned()
        }
    }

    fn callee(&self, op: OpId) -> Option<IdentifierId> {
        match Matchers::new(self.module, self.ctx).attr(op, "callee")? {
            AttrValue::SymbolRef(path, _) => path.last().copied(),
            _ => None,
        }
    }

    fn callee_text(&self, op: OpId) -> String {
        self.callee(op).map_or("the callee".to_owned(), |f| format!("@{}", self.module.get_ident(f)))
    }

    /// What `op` does with the value at operand `index` when it takes it away; `None` for a branch
    /// argument (the target block is named).
    fn consumption(&self, op: OpId, index: Option<usize>) -> Consumption {
        let module = self.module;
        let data = module.op(op);
        let Some(i) = index else {
            let target = data
                .successors
                .first()
                .map(|s| module.block(s.block).label)
                .filter(|l| l.is_valid())
                .map_or("the next block".to_owned(), |l| format!("^{}", module.get_ident(l)));
            return Consumption {
                action: format!("be passed on to {target}"),
                how: format!("the branch to {target} passed it on"),
                fix: "use the block argument of that block instead".to_owned(),
            };
        };
        match module.get_string(data.name) {
            "memref.dealloc" => Consumption {
                action: "be freed by memref.dealloc".to_owned(),
                how: "memref.dealloc freed it".to_owned(),
                fix: "use it before the memref.dealloc".to_owned(),
            },
            "func.call" => {
                let f = self.callee_text(op);
                let n = i + 1;
                Consumption {
                    action: format!("be given to parameter {n} of {f}, which is {{own}}"),
                    how: format!("{f} took ownership: its parameter {n} is {{own}}"),
                    fix: format!("use it before this call, or make parameter {n} of {f} {{borrow}} if it only reads"),
                }
            }
            "func.return" => Consumption {
                action: "be returned as an {own} result".to_owned(),
                how: "it was returned as an {own} result".to_owned(),
                fix: "a returned value belongs to the caller: use it before the return".to_owned(),
            },
            "memref.cast" => Consumption {
                action: "be moved by memref.cast".to_owned(),
                how: "memref.cast gave its ownership to the cast's result".to_owned(),
                fix: "use the result of the cast instead".to_owned(),
            },
            other => Consumption {
                action: format!("be stored by {other}"),
                how: format!("{other} stored it: the memory owns it now"),
                fix: "use it before it is stored".to_owned(),
            },
        }
    }

    fn function(&self, f: OpId, out: &mut Vec<Finding>) {
        let module = self.module;
        let data = module.op(f);
        let [region] = data.regions.as_slice() else { return };
        let blocks: Vec<BlockId> = module.region(*region).blocks.to_vec();
        let Some(&entry) = blocks.first() else { return };
        let sig = self.sigs.get(&data.sym_name).cloned().unwrap_or_default();
        let fname = format!("@{}", module.get_ident(data.sym_name));

        // what each value is, and where that started
        let mut kinds: AHashMap<ValueId, Kind> = AHashMap::new();
        let mut origin: AHashMap<ValueId, (PassLoc, String)> = AHashMap::new();
        for (arg, mode) in module.block(entry).args.iter().zip(&sig.params) {
            if let Some(mode) = mode {
                let n = self.name(*arg);
                kinds.insert(*arg, Kind::of(*mode));
                origin.insert(*arg, (PassLoc::Value(*arg), match mode {
                    Mode::Own => format!("{n} is owned from here: a parameter marked {{own}} of {fname}, so this function must free it, pass it on or return it"),
                    Mode::Borrow => format!("{n} is borrowed from here: a {{borrow}} parameter of {fname}, lent read only for the call"),
                    Mode::Mut => format!("{n} is borrowed from here: a {{mut}} parameter of {fname}, lent exclusively for the call"),
                    Mode::Out => format!("{n} is uninitialized from here: an {{out}} parameter of {fname}"),
                }));
            }
        }
        let m = Matchers::new(module, self.ctx);
        let mut changed = true;
        while changed {
            changed = false;
            let mut set = |kinds: &mut AHashMap<ValueId, Kind>, v: ValueId, k: Kind, at: PassLoc, why: &dyn Fn() -> String| {
                if let std::collections::hash_map::Entry::Vacant(e) = kinds.entry(v) {
                    e.insert(k);
                    origin.insert(v, (at, why()));
                    changed = true;
                }
            };
            for &b in &blocks {
                for op in module.block_ops(b) {
                    let d = module.op(op);
                    match module.get_string(d.name) {
                        "memref.alloc" | "memref.alloca" => {
                            if let Some(&(r, _)) = d.results.first() {
                                let heap = module.get_string(d.name) == "memref.alloc";
                                let kind = if heap { Kind::Owned } else { Kind::Stack };
                                set(&mut kinds, r, kind, PassLoc::Op(op), &|| {
                                    let n = self.name(r);
                                    if heap {
                                        format!("{n} is owned from here: memref.alloc gives its caller the buffer")
                                    } else {
                                        format!("{n} lives in this frame from here: memref.alloca, freed when {fname} returns")
                                    }
                                });
                            }
                        }
                        "func.call" => {
                            let sig = self.callee(op).and_then(|c| self.sigs.get(&c));
                            for (i, &(r, _)) in d.results.iter().enumerate() {
                                if let Some(Some(mode)) = sig.map(|s| s.results.get(i).copied().flatten()) {
                                    set(&mut kinds, r, Kind::of(mode), PassLoc::Op(op), &|| {
                                        format!("{} is {{{}}} from here: the result of a call to {}", self.name(r), mode.name(), self.callee_text(op))
                                    });
                                }
                            }
                        }
                        "memref.cast" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                if let Some(&k) = kinds.get(&u.value) {
                                    set(&mut kinds, r, k, PassLoc::Op(op), &|| {
                                        format!("{} is the same object as {}: memref.cast passes {} on", self.name(r), self.name(u.value), k.label())
                                    });
                                }
                            }
                        }
                        _ => {}
                    }
                    for succ in &d.successors {
                        for (arg, used) in module.block(succ.block).args.iter().zip(&succ.args) {
                            if let Some(&k) = kinds.get(&used.value) {
                                set(&mut kinds, *arg, k, PassLoc::Block(succ.block), &|| {
                                    format!("{} is {} from here: a block argument that every branch into this block gives {}", self.name(*arg), k.label(), self.name(used.value))
                                });
                            }
                        }
                    }
                }
            }
        }
        let _ = &m;

        // where the blocks lead
        let mut preds: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
        for &b in &blocks {
            let tail = module.block_tail(b);
            if tail.is_valid() {
                for succ in &module.op(tail).successors {
                    preds.entry(succ.block).or_default().push(b);
                }
            }
        }

        let mut start = State::default();
        for (arg, mode) in module.block(entry).args.iter().zip(&sig.params) {
            match mode {
                Some(Mode::Own) => {
                    start.live.insert(*arg);
                }
                Some(Mode::Out) => {
                    start.uninit.insert(*arg);
                }
                _ => {}
            }
        }

        let env = Env { checks: self, kinds: &kinds, origin: &origin, sig: &sig };
        let mut outs: AHashMap<BlockId, State> = AHashMap::new();
        let mut ins: AHashMap<BlockId, State> = AHashMap::new();
        let mut changed = true;
        let mut rounds = 0;
        while changed && rounds < 64 {
            changed = false;
            rounds += 1;
            for &b in &blocks {
                let mut state = State::default();
                let mut reached = b == entry;
                if b == entry {
                    state = start.clone();
                }
                for p in preds.get(&b).into_iter().flatten() {
                    if let Some(o) = outs.get(p) {
                        state.join(o);
                        reached = true;
                    }
                }
                if !reached {
                    continue;
                }
                for arg in &module.block(b).args {
                    if kinds.get(arg) == Some(&Kind::Owned) {
                        state.live.insert(*arg);
                    }
                }
                ins.insert(b, state.clone());
                let mut scratch = Vec::new();
                for op in module.block_ops(b) {
                    env.step(op, &mut state, &mut scratch);
                }
                if outs.get(&b) != Some(&state) {
                    outs.insert(b, state);
                    changed = true;
                }
            }
        }

        // report once, with the states that settled
        for &b in &blocks {
            let Some(mut state) = ins.remove(&b) else { continue };
            for op in module.block_ops(b) {
                env.step(op, &mut state, out);
            }
        }
        // a block that takes an owned value must be given one on every path into it
        for &b in &blocks {
            let tail = module.block_tail(b);
            if !tail.is_valid() || !ins.contains_key(&b) && b != entry {
                continue;
            }
            for succ in &module.op(tail).successors {
                for (arg, used) in module.block(succ.block).args.iter().zip(&succ.args) {
                    if kinds.get(arg) == Some(&Kind::Owned) && kinds.get(&used.value) != Some(&Kind::Owned) {
                        out.push(
                            Finding::new(tail, MixedOwnership::diag(&self.name(*arg)))
                                .note(PassLoc::Value(used.value), format!("{} is not owned", self.name(used.value))),
                        );
                    }
                }
            }
        }
    }
}

struct Env<'a, 'b> {
    checks: &'b Checks<'a>,
    kinds: &'b AHashMap<ValueId, Kind>,
    origin: &'b AHashMap<ValueId, (PassLoc, String)>,
    sig: &'b Sig,
}

impl Env<'_, '_> {
    /// `f` with the note that says where `v` started.
    fn with_origin(&self, v: ValueId, f: Finding) -> Finding {
        match self.origin.get(&v) {
            Some((at, text)) => f.note(*at, text.clone()),
            None => f,
        }
    }

    /// What `op` does to the state; what it does wrong goes to `out`.
    fn step(&self, op: OpId, st: &mut State, out: &mut Vec<Finding>) {
        let c = self.checks;
        let module = c.module;
        let data = module.op(op);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let name = module.get_string(data.name);

        let mut roles: Vec<Role> = vec![Role::Touch; operands.len()];
        let set = |roles: &mut Vec<Role>, i: usize, r: Role| {
            if let Some(slot) = roles.get_mut(i) {
                *slot = r;
            }
        };
        match name {
            "func.call" => {
                let sig = c.callee(op).and_then(|f| c.sigs.get(&f));
                let mut exclusive: Vec<(usize, ValueId)> = Vec::new();
                for (i, &v) in operands.iter().enumerate() {
                    let role = match sig.and_then(|s| s.params.get(i).copied().flatten()) {
                        Some(Mode::Own) => Role::Consume,
                        Some(Mode::Mut) => {
                            exclusive.push((i, v));
                            Role::Update
                        }
                        Some(Mode::Out) => {
                            exclusive.push((i, v));
                            Role::Write
                        }
                        Some(Mode::Borrow) | None => Role::Read,
                    };
                    roles[i] = role;
                }
                for (i, v) in exclusive {
                    if let Some(first) = operands.iter().position(|&o| o == v).filter(|&f| f != i) {
                        let callee = c.callee_text(op);
                        out.push(
                            Finding::new(PassLoc::Operand { op, index: i }, AliasInCall::diag(&c.name(v), &callee))
                                .note(PassLoc::Operand { op, index: first }, format!("{} is passed here first", c.name(v))),
                        );
                    } else if let Some(other) = operands.iter().enumerate().position(|(j, &o)| o == v && j != i) {
                        out.push(
                            Finding::new(PassLoc::Operand { op, index: other }, AliasInCall::diag(&c.name(v), &c.callee_text(op)))
                                .note(PassLoc::Operand { op, index: i }, format!("{} is passed here as an exclusive argument", c.name(v))),
                        );
                    }
                }
            }
            "memref.dealloc" => set(&mut roles, 0, Role::Free),
            "memref.cast" => set(
                &mut roles,
                0,
                if self.kinds.get(operands.first().unwrap_or(&ValueId::INVALID)) == Some(&Kind::Owned) { Role::Consume } else { Role::Touch },
            ),
            "memref.load" => set(&mut roles, 0, Role::Read),
            "memref.store" => {
                set(&mut roles, 0, Role::Consume);
                set(&mut roles, 1, Role::Write);
            }
            "memref.copy" => {
                set(&mut roles, 0, Role::Read);
                set(&mut roles, 1, Role::Write);
            }
            "ptr.store" => set(&mut roles, 0, Role::Consume),
            "func.return" => {
                for (i, _) in operands.iter().enumerate() {
                    let own = self.sig.results.get(i).copied().flatten() == Some(Mode::Own);
                    roles[i] = if own { Role::Consume } else { Role::Escape };
                }
            }
            _ => {}
        }
        // a branch passes a value on: it is consumed
        let branch_args: Vec<ValueId> = data
            .successors
            .iter()
            .flat_map(|s| s.args.iter().map(|a| a.value))
            .collect();

        for (i, (&v, &role)) in operands.iter().zip(&roles).enumerate() {
            self.apply(op, Some(i), v, role, st, out);
        }
        for v in branch_args {
            self.apply(op, None, v, Role::Pass, st, out);
        }
        for &(r, _) in &data.results {
            if self.kinds.get(&r) == Some(&Kind::Owned) {
                st.live.insert(r);
            }
        }
        if name == "func.return" {
            let mut uninit: Vec<ValueId> = st.uninit.iter().copied().collect();
            uninit.sort_by_key(|v| c.module.value(*v).name_span);
            for v in uninit {
                out.push(self.with_origin(v, Finding::new(op, OutNotInitialized::diag(&c.name(v)))));
            }
            if c.leaks {
                let mut live: Vec<ValueId> = st.live.iter().copied().collect();
                live.sort_by_key(|v| c.module.value(*v).name_span);
                for v in live {
                    out.push(self.with_origin(v, Finding::new(op, OwnershipLeak::diag(&c.name(v)))));
                }
            }
        }
    }

    fn apply(&self, op: OpId, index: Option<usize>, v: ValueId, role: Role, st: &mut State, out: &mut Vec<Finding>) {
        let c = self.checks;
        let loc = match index {
            Some(index) => PassLoc::Operand { op, index },
            None => PassLoc::Op(op),
        };
        let consuming = matches!(role, Role::Consume | Role::Free | Role::Pass);
        if let Some(m) = st.moved.get(&v) {
            out.push(self.with_origin(
                v,
                Finding::new(loc, UseAfterMove::diag(&c.name(v), &m.how, &m.fix))
                    .moved(
                        match m.index {
                            // what took it is the function named, so that is what is shown
                            Some(_) if c.module.get_string(c.module.op(m.op).name) == "func.call" => PassLoc::Callee(m.op),
                            Some(index) => PassLoc::Operand { op: m.op, index },
                            None => PassLoc::Op(m.op),
                        },
                        format!("{} moved here: {}", c.name(v), m.how),
                    ),
            ));
            return;
        }
        let kind = self.kinds.get(&v).copied();
        match role {
            Role::Touch => {}
            Role::Read => {
                if st.uninit.contains(&v) {
                    out.push(self.with_origin(v, Finding::new(loc, ReadUninitialized::diag(&c.name(v)))));
                }
            }
            Role::Write | Role::Update => {
                if kind == Some(Kind::Borrowed) {
                    out.push(self.with_origin(v, Finding::new(loc, WriteThroughBorrow::diag(&c.name(v)))));
                }
                if role == Role::Update && st.uninit.contains(&v) {
                    out.push(self.with_origin(v, Finding::new(loc, ReadUninitialized::diag(&c.name(v)))));
                }
                st.uninit.remove(&v);
            }
            Role::Escape => {
                if kind == Some(Kind::Stack) {
                    out.push(self.with_origin(v, Finding::new(loc, StackEscapes::diag(&c.name(v), "be returned"))));
                }
            }
            Role::Pass | Role::Consume | Role::Free => {
                let why = c.consumption(op, index);
                match kind {
                    Some(Kind::Owned) => {
                        st.live.remove(&v);
                        st.moved.insert(v, Moved { op, index, how: why.how, fix: why.fix });
                    }
                    // a stack slot goes along a branch inside the frame; every other way out of it is an escape
                    Some(Kind::Stack) if role == Role::Pass => {}
                    Some(Kind::Stack) if role == Role::Consume => {
                        out.push(self.with_origin(v, Finding::new(loc, StackEscapes::diag(&c.name(v), &why.action))));
                    }
                    Some(k) if consuming && role != Role::Pass => {
                        let lent = match k {
                            Kind::Stack => "a stack slot lives and dies with its frame: it is freed when the function returns".to_owned(),
                            Kind::Borrowed => "a {borrow} is lent for the call: the caller keeps ownership and decides when its lifetime ends".to_owned(),
                            Kind::Exclusive => "a {mut} is lent exclusively for the call: the caller keeps ownership and decides when its lifetime ends".to_owned(),
                            _ => "an {out} slot belongs to the caller, who decides when its lifetime ends".to_owned(),
                        };
                        let fix = if k == Kind::Stack {
                            "use memref.alloc for a buffer that must be freed explicitly".to_owned()
                        } else {
                            "make the parameter {own} if this function should take it, or copy it first".to_owned()
                        };
                        out.push(self.with_origin(
                            v,
                            Finding::new(loc, ConsumeBorrowed::diag(&c.name(v), &format!("{{{}}}", k.label()), &why.action, &lent, &fix)),
                        ));
                    }
                    None if role == Role::Free => {
                        out.push(
                            Finding::new(loc, FreeUnowned::diag(&c.name(v))).note(
                                PassLoc::Value(v),
                                format!("{} has no ownership mode here, so this function does not own it", c.name(v)),
                            ),
                        );
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Removes the modes: they say what the program may do, and nothing after this pass looks at them.
/// Run it before the checks of a backend; `--lower` runs it.
#[derive(Clone, Copy, Default)]
pub struct StripOwnershipPass;

impl Pass for StripOwnershipPass {
    fn name(&self) -> &'static str {
        "strip-ownership"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        // most programs name no mode: nothing to look for
        let (module, ctx) = (cx.module(), cx.ctx());
        let func = module.intern_string("func.func");
        let m = Matchers::new(module, ctx);
        let used = module.ops.iter().any(|(id, op)| {
            op.name == func && (m.attr(id, "arg_attrs").is_some() || m.attr(id, "res_attrs").is_some())
        });
        if !used {
            return Ok(());
        }
        let mut patterns = crate::parser::rewrite::PatternSet::new();
        patterns.on("func.func").named("strip-function-modes").run(strip_function);
        crate::parser::rewrite::apply_patterns_once(cx, target, patterns)?;
        Ok(())
    }
}

/// The dictionaries of `list` without the mode keys, and whether anything is left in them.
fn without_modes(module: &Module, ctx: &Context, list: &AttrValue) -> Option<(AttrValue, bool)> {
    let AttrValue::List(items, span) = list else { return None };
    let mut changed = false;
    let mut left = false;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            AttrValue::Dict(entries, s) => {
                let kept: Vec<_> = entries
                    .iter()
                    .filter(|(k, _)| !Mode::KEYS.iter().any(|(name, _)| *name == module.get_string(*k)))
                    .cloned()
                    .collect();
                changed |= kept.len() != entries.len();
                left |= !kept.is_empty();
                out.push(AttrValue::Dict(kept, *s));
            }
            other => {
                left = true;
                out.push(other.clone());
            }
        }
    }
    let _ = ctx;
    changed.then(|| (AttrValue::List(out, *span), left))
}

fn strip_function(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, op: OpId) -> crate::parser::rewrite::Outcome {
    let mut edits: Vec<(&'static str, Option<AttrValue>)> = Vec::new();
    for key in ["arg_attrs", "res_attrs"] {
        let Some(list) = rw.m().attr(op, key) else { continue };
        if let Some((new, left)) = without_modes(rw.module(), rw.ctx(), list) {
            edits.push((key, left.then_some(new)));
        }
    }
    if edits.is_empty() {
        return None;
    }
    let edits: Vec<(&'static str, Option<crate::parser::ir::ids::AttrId>)> = edits
        .into_iter()
        .map(|(k, v)| (k, v.map(|v| rw.ctx().intern_attr(v))))
        .collect();
    rw.modify(op, |m| {
        for (key, value) in edits {
            match value {
                Some(v) => m.set_attr(key, v),
                None => m.remove_attr(key),
            }
        }
    })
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

    /// The report of `verify-ownership` (or the strict one) over `src`, and whether it passed.
    fn check(src: &str, pass: &str) -> (String, bool) {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(pass, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        (capture.take(), ok)
    }

    const DECLS: &str = "func.func private @take(memref<?xi32> {own})\n\
        func.func private @peek(memref<?xi32> {borrow}) -> i32\n\
        func.func private @fill(memref<?xi32> {mut})\n\
        func.func private @init(memref<i32> {out})\n\
        func.func private @both(memref<?xi32> {mut}, memref<?xi32> {borrow})\n";

    fn ok(body: &str) {
        let (report, ok) = check(&format!("{DECLS}{body}"), "verify-ownership-leaks");
        assert!(ok, "{report}");
    }

    fn fails(body: &str, code: &str) {
        let (report, ok) = check(&format!("{DECLS}{body}"), "verify-ownership-leaks");
        assert!(!ok && report.contains(code), "{code}: {report}");
    }

    #[test]
    fn an_owned_value_is_used_then_consumed_once() {
        ok("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n \
            %v = func.call @peek(%b) : (memref<?xi32>) -> i32\n func.call @fill(%b) : (memref<?xi32>) -> ()\n \
            func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}");
        ok("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}");
    }

    #[test]
    fn use_after_a_move_and_a_second_consume_are_reported() {
        fails("func.func @f(%b: memref<?xi32> {own}) {\n func.call @take(%b) : (memref<?xi32>) -> ()\n \
            %v = func.call @peek(%b) : (memref<?xi32>) -> i32\n func.return\n}", "E163");
        fails("func.func @f(%b: memref<?xi32> {own}) {\n memref.dealloc %b : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E163");
    }

    #[test]
    fn a_borrow_is_read_only_and_cannot_be_consumed() {
        fails("func.func @f(%b: memref<?xi32> {borrow}, %i: index, %x: i32) {\n memref.store %x, %b[%i] : memref<?xi32>\n func.return\n}", "E165");
        fails("func.func @f(%b: memref<?xi32> {borrow}) {\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E164");
        fails("func.func @f(%b: memref<?xi32> {borrow}) {\n func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}", "E164");
        fails("func.func @f(%b: memref<?xi32> {borrow}) {\n func.call @fill(%b) : (memref<?xi32>) -> ()\n func.return\n}", "E165");
        // a mut is written and read, but not consumed
        ok("func.func @f(%b: memref<?xi32> {mut}, %i: index, %x: i32) {\n memref.store %x, %b[%i] : memref<?xi32>\n func.return\n}");
        fails("func.func @f(%b: memref<?xi32> {mut}) {\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E164");
    }

    #[test]
    fn an_exclusive_argument_cannot_be_passed_twice() {
        fails("func.func @f(%b: memref<?xi32> {own}) {\n func.call @both(%b, %b) : (memref<?xi32>, memref<?xi32>) -> ()\n \
            memref.dealloc %b : memref<?xi32>\n func.return\n}", "E166");
    }

    #[test]
    fn an_out_parameter_is_written_before_it_is_read_and_before_every_return() {
        ok("func.func @f(%s: memref<i32> {out}, %v: i32) {\n memref.store %v, %s[] : memref<i32>\n func.return\n}");
        fails("func.func @f(%s: memref<i32> {out}) {\n func.return\n}", "E167");
        fails("func.func @f(%s: memref<i32> {out}) {\n %v = memref.load %s[] : memref<i32>\n func.return\n}", "E168");
        // a call that takes it as out writes it
        ok("func.func @f(%s: memref<i32> {out}) {\n func.call @init(%s) : (memref<i32>) -> ()\n func.return\n}");
        // written on one path only
        fails("func.func @f(%s: memref<i32> {out}, %c: i1, %v: i32) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.store %v, %s[] : memref<i32>\n cf.br ^b\n^b:\n func.return\n}", "E167");
    }

    #[test]
    fn a_leak_is_reported_only_when_asked() {
        let src = format!("{DECLS}func.func @f(%n: index) {{\n %b = memref.alloc(%n)  : memref<?xi32>\n func.return\n}}");
        let (report, ok) = check(&src, "verify-ownership");
        assert!(ok, "{report}");
        let (report, ok) = check(&src, "verify-ownership-leaks");
        assert!(!ok && report.contains("E169"), "{report}");
        // consumed on one path only
        fails("func.func @f(%b: memref<?xi32> {own}, %c: i1) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.dealloc %b : memref<?xi32>\n cf.br ^b\n^b:\n func.return\n}", "E169");
    }

    #[test]
    fn an_owned_result_is_owned_by_the_caller_and_a_return_moves_it() {
        let decl = "func.func private @make(index) -> memref<?xi32> attributes {res_attrs = [{own}]}\n";
        let (report, ok1) = check(&format!("{DECLS}{decl}func.func @f(%n: index) {{\n %b = func.call @make(%n) : (index) -> memref<?xi32>\n \
            func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}}"), "verify-ownership-leaks");
        assert!(ok1, "{report}");
        let (report, ok2) = check(&format!("{DECLS}{decl}func.func @f(%n: index) {{\n %b = func.call @make(%n) : (index) -> memref<?xi32>\n func.return\n}}"), "verify-ownership-leaks");
        assert!(!ok2 && report.contains("E169"), "{report}");
        // returned as {own}: moved out, so not a leak and not usable afterwards
        ok("func.func @g(%n: index) -> memref<?xi32> attributes {res_attrs = [{own}]} {\n %b = memref.alloc(%n) : memref<?xi32>\n func.return %b : memref<?xi32>\n}");
    }

    #[test]
    fn a_cast_moves_ownership_and_a_branch_passes_it_on() {
        ok("func.func @f(%b: memref<4xi32> {own}) {\n %c = memref.cast %b : memref<4xi32> to memref<?xi32>\n func.call @take(%c) : (memref<?xi32>) -> ()\n func.return\n}");
        fails("func.func @f(%b: memref<4xi32> {own}) {\n %c = memref.cast %b : memref<4xi32> to memref<?xi32>\n memref.dealloc %b : memref<4xi32>\n func.return\n}", "E163");
        ok("func.func @f(%b: memref<?xi32> {own}) {\n cf.br ^next(%b : memref<?xi32>)\n^next(%c: memref<?xi32>):\n memref.dealloc %c : memref<?xi32>\n func.return\n}");
    }

    #[test]
    fn a_mode_on_a_scalar_or_two_modes_are_reported() {
        let (report, ok) = check("func.func private @f(i32 {own})", "verify-ownership");
        assert!(!ok && report.contains("E171"), "{report}");
        let (report, ok) = check("func.func private @f(memref<4xi32> {own, borrow})", "verify-ownership");
        assert!(!ok && report.contains("E171"), "{report}");
    }

    #[test]
    fn strip_removes_the_modes_and_leaves_other_attributes() {
        let src = format!("{DECLS}func.func @f(%b: memref<?xi32> {{own, alignment = 16}}, %n: index) {{\n \
            memref.dealloc %b : memref<?xi32>\n %c = memref.alloc(%n)  : memref<?xi32>\n memref.dealloc %c : memref<?xi32>\n func.return\n}}");
        let mut c = run(&src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse("strip-ownership, verify-structure", &registry).unwrap();
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline);
        manager.run(&c.ctx, &mut c.module, &consumer, &codes).unwrap();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(!text.contains("{own") && !text.contains("{borrow") && !text.contains("{mut") && !text.contains("{out"), "{text}");
        assert!(text.contains("alignment = 16"), "{text}");
    }

    #[test]
    fn dealloc_wants_an_owner_and_alloc_gives_one() {
        // an alloc is owned with no mark; a value with no mode is not
        ok("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}");
        fails("func.func @f(%n: index) {\n %s = memref.alloca() : memref<4xi32>\n %b = memref.alloc(%n) : memref<?xi32>\n \
            memref.dealloc %s : memref<4xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E164");
        fails("func.func @f(%n: index, %p: memref<?xi32>) {\n %b = memref.alloc(%n) : memref<?xi32>\n \
            memref.dealloc %p : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E172");
    }

    #[test]
    fn a_function_with_nothing_tracked_still_cannot_free_what_it_does_not_own() {
        fails("func.func @f(%p: memref<?xi32>) {\n memref.dealloc %p : memref<?xi32>\n func.return\n}\nfunc.func @g(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E172");
    }

    #[test]
    fn a_stack_slot_is_lent_but_never_leaves_the_frame() {
        // lent as out then read; no leak: the frame frees it
        ok("func.func @f(%x: i32) -> i32 {\n %s = memref.alloca() : memref<i32>\n func.call @init(%s) : (memref<i32>) -> ()\n \
            %v = memref.load %s[] : memref<i32>\n func.return %v : i32\n}");
        fails("func.func @f() -> memref<4xi32> {\n %s = memref.alloca() : memref<4xi32>\n func.return %s : memref<4xi32>\n}", "E173");
        fails("func.func @f() -> memref<4xi32> attributes {res_attrs = [{own}]} {\n %s = memref.alloca() : memref<4xi32>\n func.return %s : memref<4xi32>\n}", "E173");
        // through a cast and a branch
        fails("func.func @f() -> memref<?xi32> {\n %s = memref.alloca() : memref<4xi32>\n %c = memref.cast %s : memref<4xi32> to memref<?xi32>\n \
            cf.br ^next(%c : memref<?xi32>)\n^next(%r: memref<?xi32>):\n func.return %r : memref<?xi32>\n}", "E173");
        // given away or stored
        fails("func.func @f() {\n %s = memref.alloca() : memref<4xi32>\n %c = memref.cast %s : memref<4xi32> to memref<?xi32>\n func.call @take(%c) : (memref<?xi32>) -> ()\n func.return\n}", "E173");
        fails("func.func @f(%slot: memref<memref<4xi32>> {mut}) {\n %s = memref.alloca() : memref<4xi32>\n memref.store %s, %slot[] : memref<memref<4xi32>>\n func.return\n}", "E173");
    }

    #[test]
    fn code_with_no_mode_is_not_looked_at() {
        let (report, ok) = check("func.func @f(%b: memref<4xi32>) {\n memref.dealloc %b : memref<4xi32>\n memref.dealloc %b : memref<4xi32>\n func.return\n}", "verify-ownership");
        assert!(ok, "{report}");
    }
}
