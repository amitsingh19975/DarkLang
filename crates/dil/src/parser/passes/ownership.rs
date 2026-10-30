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
use crate::parser::report as rep;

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
#[derive(Clone, Copy)]
pub struct OwnershipVerifyPass {
    /// Also report an owned value that a path ends without consuming. On unless a test turns it off:
    /// the IR checks that everything was dropped, moved or leaked on purpose (`memref.leak`).
    pub leaks: bool,
}

impl Default for OwnershipVerifyPass {
    fn default() -> Self {
        OwnershipVerifyPass { leaks: true }
    }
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
    /// The result of `memref.leak`: a view of a buffer that is never freed. It may be read,
    /// written, copied, stored and returned, and not freed or given away.
    Leaked,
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
            Kind::Leaked => "leaked",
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
fn mode_of(module: &Module, dict: &AttrValue) -> Result<Option<Mode>, rep::BadMode> {
    let AttrValue::Dict(items, _) = dict else {
        return Ok(None);
    };
    let mut found: Option<Mode> = None;
    for (key, _) in items {
        let text = module.get_string(*key);
        if let Some(&(_, mode)) = Mode::KEYS.iter().find(|(k, _)| *k == text) {
            if let Some(first) = found {
                return Err(rep::BadMode::Both(first.name(), mode.name()));
            }
            found = Some(mode);
        }
    }
    Ok(found)
}

fn modes(module: &Module, list: Option<&AttrValue>, len: usize, bad: &mut Vec<rep::BadMode>) -> Vec<Option<Mode>> {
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

/// The modes (`"own"`, `"borrow"`, `"mut"`, `"out"`) of the parameters of the function `func`,
/// one per parameter; `None` for a parameter that has none. For the passes that need to know
/// what a callee may do with a buffer it is given.
pub(super) fn parameter_modes(module: &Module, ctx: &Context, func: OpId) -> Option<Vec<Option<&'static str>>> {
    let m = Matchers::new(module, ctx);
    let Some(AttrValue::Type(ty, _)) = m.attr(func, "function_type") else { return None };
    let Some(Type::Func(sig)) = ctx.get_type(ty.base()) else { return None };
    let mut ignored = Vec::new();
    let modes = modes(module, m.attr(func, "arg_attrs"), sig.inputs.len(), &mut ignored);
    Some(modes.into_iter().map(|m| m.map(Mode::name)).collect())
}

/// The name of the field a `memref.field` views.
fn field_name(module: &Module, ctx: &Context, op: OpId) -> Option<String> {
    match Matchers::new(module, ctx).attr(op, "field")? {
        AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
        _ => None,
    }
}

/// Where a memref points: the memref it is a view of (through `cast` and `field`), and the fields it
/// goes through, each with whether the aggregate it is a field of is a union.
fn place_of(module: &Module, ctx: &Context, mut v: ValueId) -> (ValueId, Vec<(String, bool)>) {
    use crate::parser::ir::{types::AggKind, value::ValueDef};
    let mut path = Vec::new();
    loop {
        let ValueDef::OpResult { op } = module.value(v).def else { break };
        let data = module.op(op);
        let Some(src) = data.operands.first().map(|u| u.value) else { break };
        match module.get_string(data.name) {
            "memref.cast" => v = src,
            "memref.field" => {
                let union = match ctx.get_type(module.value(src).ty) {
                    Some(Type::Memref { elem, .. }) => matches!(ctx.get_type(*elem), Some(Type::Aggregate { kind: AggKind::Union, .. })),
                    _ => false,
                };
                path.push((field_name(module, ctx, op).unwrap_or_default(), union));
                v = src;
            }
            _ => break,
        }
    }
    path.reverse();
    (v, path)
}

/// Whether two memrefs may be (parts of) the same memory: views of one memref overlap unless they
/// go through different fields of a struct. A union's fields share storage.
fn places_overlap(module: &Module, ctx: &Context, a: ValueId, b: ValueId) -> bool {
    let ((ra, pa), (rb, pb)) = (place_of(module, ctx, a), place_of(module, ctx, b));
    if ra != rb {
        return false;
    }
    for (x, y) in pa.iter().zip(&pb) {
        if x.0 != y.0 {
            // they leave each other at a struct: apart; at a union: the same bytes
            return x.1;
        }
    }
    // one is the whole of the other, or the same
    true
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
    /// The functions by name, for the callee a message names.
    funcs: AHashMap<IdentifierId, OpId>,
    leaks: bool,
}

impl Pass for OwnershipVerifyPass {
    fn name(&self) -> &'static str {
        "verify-ownership"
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

        let mut found: Vec<rep::Report> = Vec::new();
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
                    bad.push(rep::BadMode::NotOwnable);
                }
            }
            for why in bad {
                found.push(rep::Report { kind: rep::Kind::BadMode(why), primary: PassLoc::Op(f), labels: Vec::new() });
            }
            if params.iter().chain(&results).any(Option::is_some) {
                sigs.insert(data.sym_name, Sig { params, results });
            }
        }

        let funcs: AHashMap<IdentifierId, OpId> =
            functions.iter().filter(|&&f| module.op(f).sym_name.is_valid()).map(|&f| (module.op(f).sym_name, f)).collect();
        let checks = Checks { module, ctx, sigs, funcs, leaks: self.leaks };
        for &f in &functions {
            checks.function(f, &mut found);
        }
        let failed = !found.is_empty();
        for report in &found {
            cx.diagnostics().report(report);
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

/// Where and how a value was consumed: shown at the later use, like Rust's "value moved here".
#[derive(Clone, PartialEq, Eq)]
struct Moved {
    op: OpId,
    index: Option<usize>,
    action: rep::Action,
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

/// A report with no places yet.
fn report(kind: rep::Kind, primary: PassLoc) -> rep::Report {
    rep::Report { kind, primary, labels: Vec::new() }
}

impl Checks<'_> {
    fn callee(&self, op: OpId) -> Option<IdentifierId> {
        match Matchers::new(self.module, self.ctx).attr(op, "callee")? {
            AttrValue::SymbolRef(path, _) => path.last().copied(),
            _ => None,
        }
    }

    /// The function a call names, when it is defined here.
    fn callee_op(&self, op: OpId) -> Option<OpId> {
        self.callee(op).and_then(|name| self.funcs.get(&name).copied())
    }

    /// What `op` does with the value at operand `index` when it takes it away; `None` for a branch
    /// argument (the target block is named).
    fn action(&self, op: OpId, index: Option<usize>) -> rep::Action {
        let module = self.module;
        let data = module.op(op);
        let Some(i) = index else {
            let target = data
                .successors
                .first()
                .map(|s| module.block(s.block).label)
                .filter(|l| l.is_valid())
                .map(|l| format!("^{}", module.get_ident(l)));
            return rep::Action::PassOn { target };
        };
        match module.get_string(data.name) {
            "memref.dealloc" => rep::Action::Free,
            "func.call" => rep::Action::GiveToParam { callee: self.callee_op(op), param: i },
            "func.return" => rep::Action::Return,
            "memref.cast" => rep::Action::Cast,
            "memref.leak" => rep::Action::Leak,
            other => rep::Action::Store(other.to_owned()),
        }
    }

    fn function(&self, f: OpId, out: &mut Vec<rep::Report>) {
        let module = self.module;
        let data = module.op(f);
        let [region] = data.regions.as_slice() else { return };
        let blocks: Vec<BlockId> = module.region(*region).blocks.to_vec();
        let Some(&entry) = blocks.first() else { return };
        let sig = self.sigs.get(&data.sym_name).cloned().unwrap_or_default();

        // what each value is, and where that started
        let mut kinds: AHashMap<ValueId, Kind> = AHashMap::new();
        let mut origin: AHashMap<ValueId, (PassLoc, rep::Origin)> = AHashMap::new();
        for (arg, mode) in module.block(entry).args.iter().zip(&sig.params) {
            if let Some(mode) = mode {
                kinds.insert(*arg, Kind::of(*mode));
                origin.insert(*arg, (PassLoc::Value(*arg), rep::Origin::Param { mode: mode.name(), func: f }));
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            let mut set = |kinds: &mut AHashMap<ValueId, Kind>, v: ValueId, k: Kind, at: PassLoc, why: rep::Origin| {
                if let std::collections::hash_map::Entry::Vacant(e) = kinds.entry(v) {
                    e.insert(k);
                    origin.insert(v, (at, why));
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
                                let why = if heap { rep::Origin::Alloc } else { rep::Origin::Alloca { func: f } };
                                set(&mut kinds, r, kind, PassLoc::Op(op), why);
                            }
                        }
                        "func.call" => {
                            let sig = self.callee(op).and_then(|c| self.sigs.get(&c));
                            for (i, &(r, _)) in d.results.iter().enumerate() {
                                if let Some(Some(mode)) = sig.map(|s| s.results.get(i).copied().flatten()) {
                                    let why = rep::Origin::CallResult { callee: self.callee_op(op), mode: mode.name() };
                                    set(&mut kinds, r, Kind::of(mode), PassLoc::Op(op), why);
                                }
                            }
                        }
                        // the lifetime is given up: what is left is a view that is never freed
                        "memref.leak" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                set(&mut kinds, r, Kind::Leaked, PassLoc::Op(op), rep::Origin::Leaked { from: u.value });
                            }
                        }
                        // a view of one field: it can be written (unless the whole is read only) but not freed
                        "memref.field" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                if let Some(&k) = kinds.get(&u.value) {
                                    let view = if matches!(k, Kind::Owned | Kind::Out) { Kind::Exclusive } else { k };
                                    let field = field_name(module, self.ctx, op).unwrap_or_default();
                                    set(&mut kinds, r, view, PassLoc::Op(op), rep::Origin::Field { from: u.value, field, mode: view.label() });
                                }
                            }
                        }
                        "memref.cast" => {
                            if let (Some(u), Some(&(r, _))) = (d.operands.first(), d.results.first()) {
                                if let Some(&k) = kinds.get(&u.value) {
                                    set(&mut kinds, r, k, PassLoc::Op(op), rep::Origin::Cast { from: u.value, mode: k.label() });
                                }
                            }
                        }
                        _ => {}
                    }
                    for succ in &d.successors {
                        for (arg, used) in module.block(succ.block).args.iter().zip(&succ.args) {
                            if let Some(&k) = kinds.get(&used.value) {
                                set(&mut kinds, *arg, k, PassLoc::Block(succ.block), rep::Origin::BlockArg { from: used.value, mode: k.label() });
                            }
                        }
                    }
                }
            }
        }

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
                        let mut r = report(rep::Kind::MixedOwnership { value: *arg, given: used.value }, PassLoc::Op(tail));
                        r.labels.push((rep::Role::Given { value: used.value }, PassLoc::Value(used.value)));
                        out.push(r);
                    }
                }
            }
        }
    }
}

struct Env<'a, 'b> {
    checks: &'b Checks<'a>,
    kinds: &'b AHashMap<ValueId, Kind>,
    origin: &'b AHashMap<ValueId, (PassLoc, rep::Origin)>,
    sig: &'b Sig,
}

impl Env<'_, '_> {
    /// `r` with the place where `v` started.
    fn with_origin(&self, v: ValueId, mut r: rep::Report) -> rep::Report {
        if let Some((at, origin)) = self.origin.get(&v) {
            r.labels.push((rep::Role::Origin { value: v, origin: origin.clone() }, *at));
        }
        r
    }

    /// What `op` does to the state; what it does wrong goes to `out`.
    fn step(&self, op: OpId, st: &mut State, out: &mut Vec<rep::Report>) {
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
                let callee = c.callee_op(op);
                // two arguments that are the same memory, one of them exclusive: the other cannot be
                // reached through the exclusive one. Views of different fields of a struct are not.
                for i in 1..operands.len() {
                    for first in 0..i {
                        let exclusive_pair = exclusive.iter().any(|(k, _)| *k == i || *k == first);
                        if exclusive_pair && places_overlap(module, c.ctx, operands[first], operands[i]) {
                            let mut r = report(rep::Kind::AliasInCall { value: operands[i], callee }, PassLoc::Operand { op, index: i });
                            r.labels.push((rep::Role::FirstUse { value: operands[first] }, PassLoc::Operand { op, index: first }));
                            out.push(r);
                            break;
                        }
                    }
                }
            }
            "memref.dealloc" => set(&mut roles, 0, Role::Free),
            // its lifetime is given up: a consume, like a free
            "memref.leak" => set(&mut roles, 0, Role::Consume),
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
                out.push(self.with_origin(v, report(rep::Kind::OutNotInitialized { value: v }, PassLoc::Op(op))));
            }
            if c.leaks {
                let mut live: Vec<ValueId> = st.live.iter().copied().collect();
                live.sort_by_key(|v| c.module.value(*v).name_span);
                for v in live {
                    out.push(self.with_origin(v, report(rep::Kind::OwnershipLeak { value: v }, PassLoc::Op(op))));
                }
            }
        }
    }

    fn apply(&self, op: OpId, index: Option<usize>, v: ValueId, role: Role, st: &mut State, out: &mut Vec<rep::Report>) {
        let c = self.checks;
        let loc = match index {
            Some(index) => PassLoc::Operand { op, index },
            None => PassLoc::Op(op),
        };
        if let Some(m) = st.moved.get(&v) {
            let mut r = report(rep::Kind::UseAfterMove { value: v, moved_by: m.action.clone() }, loc);
            let at = match (&m.action, m.index) {
                // what took it is the function named, so that is what is shown
                (rep::Action::GiveToParam { .. }, Some(_)) => PassLoc::Callee(m.op),
                (_, Some(index)) => PassLoc::Operand { op: m.op, index },
                (_, None) => PassLoc::Op(m.op),
            };
            r.labels.push((rep::Role::Moved { value: v, action: m.action.clone() }, at));
            out.push(self.with_origin(v, r));
            return;
        }
        let kind = self.kinds.get(&v).copied();
        match role {
            Role::Touch => {}
            Role::Read => {
                if st.uninit.contains(&v) {
                    out.push(self.with_origin(v, report(rep::Kind::ReadUninitialized { value: v }, loc)));
                }
            }
            Role::Write | Role::Update => {
                if kind == Some(Kind::Borrowed) {
                    out.push(self.with_origin(v, report(rep::Kind::WriteThroughBorrow { value: v }, loc)));
                }
                if role == Role::Update && st.uninit.contains(&v) {
                    out.push(self.with_origin(v, report(rep::Kind::ReadUninitialized { value: v }, loc)));
                }
                st.uninit.remove(&v);
            }
            Role::Escape => {
                if kind == Some(Kind::Stack) {
                    out.push(self.with_origin(v, report(rep::Kind::StackEscapes { value: v, action: rep::Action::Return }, loc)));
                }
            }
            Role::Pass | Role::Consume | Role::Free => {
                let action = c.action(op, index);
                match kind {
                    Some(Kind::Owned) => {
                        st.live.remove(&v);
                        st.moved.insert(v, Moved { op, index, action });
                    }
                    // a stack slot goes along a branch inside the frame; every other way out of it is an escape
                    Some(Kind::Stack) if role == Role::Pass => {}
                    Some(Kind::Stack) if role == Role::Consume => {
                        out.push(self.with_origin(v, report(rep::Kind::StackEscapes { value: v, action }, loc)));
                    }
                    // a never-freed view is stored, returned and passed on freely; only freeing or giving it away is wrong
                    Some(Kind::Leaked) if !matches!(action, rep::Action::GiveToParam { .. } | rep::Action::Free) => {}
                    Some(k) if role != Role::Pass => {
                        out.push(self.with_origin(v, report(rep::Kind::ConsumeBorrowed { value: v, mode: k.label(), action }, loc)));
                    }
                    None if role == Role::Free => {
                        let mut r = report(rep::Kind::FreeUnowned { value: v }, loc);
                        r.labels.push((rep::Role::Given { value: v }, PassLoc::Value(v)));
                        out.push(r);
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Replaces the modes by the hints a backend can use (`noalias`, `readonly`, `writeonly`, `nocapture`;
/// see [`hints_for`]): the modes say what the program may do and are checked before this runs, the
/// hints say what the code can rely on. `--lower` runs it.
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

/// The hints for a backend that a mode stands for, as attribute keys on the parameter (the memory
/// its buffer refers to, for a memref):
///
/// | mode | hints |
/// |---|---|
/// | `own` | `noalias`: nothing else reaches it |
/// | `borrow` | `readonly`, `nocapture`: it is only read, and not kept after the call |
/// | `mut` | `noalias`, `nocapture`: exclusive for the call, and not kept |
/// | `out` | `noalias`, `writeonly`, `nocapture`: written before it is read, and not kept |
fn hints_for(mode: &str) -> &'static [&'static str] {
    match mode {
        "own" => &["noalias"],
        "borrow" => &["readonly", "nocapture"],
        "mut" => &["noalias", "nocapture"],
        "out" => &["noalias", "writeonly", "nocapture"],
        _ => &[],
    }
}

/// The dictionaries of `list` with each mode key replaced by the hints it stands for, and whether
/// anything is left in them (hints are, so it is always true once a mode was there).
fn modes_to_hints(module: &Module, ctx: &Context, list: &AttrValue) -> Option<(AttrValue, bool)> {
    let AttrValue::List(items, span) = list else { return None };
    let mut changed = false;
    let mut left = false;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            AttrValue::Dict(entries, s) => {
                let mut kept: Vec<_> = Vec::with_capacity(entries.len());
                let mut hints: Vec<&'static str> = Vec::new();
                for entry in entries {
                    let key = module.get_string(entry.0);
                    if Mode::KEYS.iter().any(|(name, _)| *name == key) {
                        for h in hints_for(key) {
                            if !hints.contains(h) {
                                hints.push(h);
                            }
                        }
                        changed = true;
                    } else {
                        kept.push(entry.clone());
                    }
                }
                let unit = ctx.intern_attr(AttrValue::Unit(crate::parser::ir::loc::TokenSpanIndex::INVALID));
                for h in hints {
                    let key = module.attr_key(h);
                    if !kept.iter().any(|(k, _)| *k == key) {
                        kept.push((key, unit));
                    }
                }
                left |= !kept.is_empty();
                out.push(AttrValue::Dict(kept, *s));
            }
            other => {
                left = true;
                out.push(other.clone());
            }
        }
    }
    changed.then(|| (AttrValue::List(out, *span), left))
}

fn strip_function(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, op: OpId) -> crate::parser::rewrite::Outcome {
    let mut edits: Vec<(&'static str, Option<AttrValue>)> = Vec::new();
    for key in ["arg_attrs", "res_attrs"] {
        let Some(list) = rw.m().attr(op, key) else { continue };
        if let Some((new, left)) = modes_to_hints(rw.module(), rw.ctx(), list) {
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
        let (report, ok) = check(&format!("{DECLS}{body}"), "verify-ownership");
        assert!(ok, "{report}");
    }

    fn fails(body: &str, code: &str) {
        let (report, ok) = check(&format!("{DECLS}{body}"), "verify-ownership");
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
    fn a_buffer_nobody_drops_is_a_leak_unless_it_is_leaked_on_purpose() {
        fails("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n func.return\n}", "E169");
        ok("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n memref.leak %b : memref<?xi32>\n func.return\n}");
        // consumed on one path only: the other path leaks
        fails("func.func @f(%b: memref<?xi32> {own}, %c: i1) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.dealloc %b : memref<?xi32>\n cf.br ^b\n^b:\n func.return\n}", "E169");
        // leaked on that path instead
        ok("func.func @f(%b: memref<?xi32> {own}, %c: i1) {\n cf.cond_br %c, ^a, ^b\n^a:\n memref.dealloc %b : memref<?xi32>\n func.return\n^b:\n memref.leak %b : memref<?xi32>\n func.return\n}");
    }

    #[test]
    fn leaking_gives_up_the_value_and_only_an_owner_can_leak() {
        // gone after: a use, a free, a second leak
        fails("func.func @f(%b: memref<?xi32> {own}, %i: index) -> i32 {\n memref.leak %b : memref<?xi32>\n %v = memref.load %b[%i] : memref<?xi32>\n func.return %v : i32\n}", "E163");
        fails("func.func @f(%b: memref<?xi32> {own}) {\n memref.leak %b : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n func.return\n}", "E163");
        fails("func.func @f(%b: memref<?xi32> {own}) {\n memref.leak %b : memref<?xi32>\n memref.leak %b : memref<?xi32>\n func.return\n}", "E163");
        // what is not owned is not leaked
        fails("func.func @f(%b: memref<?xi32> {borrow}) {\n memref.leak %b : memref<?xi32>\n func.return\n}", "E164");
        fails("func.func @f() {\n %s = memref.alloca() : memref<4xi32>\n memref.leak %s : memref<4xi32>\n func.return\n}", "E173");
    }

    #[test]
    fn views_taken_before_a_leak_stay_valid_and_the_view_it_returns_is_never_freed() {
        // the parent never dies, so a view of it can be used after
        ok("func.func @f(%i: index, %x: i32) {\n %s = memref.alloc() : memref<struct<a: i32, b: i32>>\n %a = memref.field %s, a : memref<struct<a: i32, b: i32>> to memref<i32>\n \
            memref.leak %s : memref<struct<a: i32, b: i32>>\n memref.store %x, %a[] : memref<i32>\n func.return\n}");
        // the result is read, written, stored and returned, and not freed or given away
        ok("func.func @f(%n: index) -> memref<?xi32> {\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.leak %b : memref<?xi32>\n func.return %s : memref<?xi32>\n}");
        fails("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.leak %b : memref<?xi32>\n memref.dealloc %s : memref<?xi32>\n func.return\n}", "E164");
        fails("func.func @f(%n: index) {\n %b = memref.alloc(%n) : memref<?xi32>\n %s = memref.leak %b : memref<?xi32>\n func.call @take(%s) : (memref<?xi32>) -> ()\n func.return\n}", "E164");
    }

    #[test]
    fn an_owned_result_is_owned_by_the_caller_and_a_return_moves_it() {
        let decl = "func.func private @make(index) -> memref<?xi32> attributes {res_attrs = [{own}]}\n";
        let (report, ok1) = check(&format!("{DECLS}{decl}func.func @f(%n: index) {{\n %b = func.call @make(%n) : (index) -> memref<?xi32>\n \
            func.call @take(%b) : (memref<?xi32>) -> ()\n func.return\n}}"), "verify-ownership");
        assert!(ok1, "{report}");
        let (report, ok2) = check(&format!("{DECLS}{decl}func.func @f(%n: index) {{\n %b = func.call @make(%n) : (index) -> memref<?xi32>\n func.return\n}}"), "verify-ownership");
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

    const VIEWS: &str = "func.func private @two(memref<i32> {mut}, memref<i32> {mut})\nfunc.func private @mix(memref<i32> {mut}, memref<i32> {borrow})\n\
        func.func private @whole(memref<struct<a: i32, b: i32>> {mut}, memref<i32> {mut})\n";
    const S: &str = "memref<struct<a: i32, b: i32>>";
    const U: &str = "memref<union<a: i32, b: i32>>";

    #[test]
    fn two_fields_of_one_struct_are_lent_at_once_without_a_conflict() {
        ok(&format!("{VIEWS}func.func @f() {{\n %s = memref.alloc() : {S}\n %a = memref.field %s, a : {S} to memref<i32>\n %b = memref.field %s, b : {S} to memref<i32>\n \
            func.call @two(%a, %b) : (memref<i32>, memref<i32>) -> ()\n memref.dealloc %s : {S}\n func.return\n}}"));
        // the same of a struct that was given
        ok(&format!("{VIEWS}func.func @f(%s: {S} {{mut}}) {{\n %a = memref.field %s, a : {S} to memref<i32>\n %b = memref.field %s, b : {S} to memref<i32>\n \
            func.call @two(%a, %b) : (memref<i32>, memref<i32>) -> ()\n func.return\n}}"));
    }

    #[test]
    fn the_same_field_twice_or_a_field_and_its_whole_conflict() {
        fails(&format!("{VIEWS}func.func @f(%s: {S} {{mut}}) {{\n %x = memref.field %s, a : {S} to memref<i32>\n %y = memref.field %s, a : {S} to memref<i32>\n \
            func.call @mix(%x, %y) : (memref<i32>, memref<i32>) -> ()\n func.return\n}}"), "E166");
        fails(&format!("{VIEWS}func.func @f(%s: {S} {{mut}}) {{\n %x = memref.field %s, a : {S} to memref<i32>\n \
            func.call @whole(%s, %x) : ({S}, memref<i32>) -> ()\n func.return\n}}"), "E166");
    }

    #[test]
    fn the_fields_of_a_union_share_storage_so_they_conflict() {
        fails(&format!("{VIEWS}func.func @f(%u: {U} {{mut}}) {{\n %x = memref.field %u, a : {U} to memref<i32>\n %y = memref.field %u, b : {U} to memref<i32>\n \
            func.call @two(%x, %y) : (memref<i32>, memref<i32>) -> ()\n func.return\n}}"), "E166");
    }

    #[test]
    fn a_view_of_a_field_has_the_rights_of_its_whole_but_cannot_be_freed() {
        // read only whole: no write through the field
        fails(&format!("func.func @f(%s: {S} {{borrow}}, %x: i32) {{\n %a = memref.field %s, a : {S} to memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"), "E165");
        // an owned whole: the field can be written, not freed
        ok(&format!("func.func @f(%s: {S} {{mut}}, %x: i32) {{\n %a = memref.field %s, a : {S} to memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.return\n}}"));
        fails(&format!("func.func @f() {{\n %s = memref.alloc() : {S}\n %a = memref.field %s, a : {S} to memref<i32>\n memref.dealloc %a : memref<i32>\n memref.dealloc %s : {S}\n func.return\n}}"), "E164");
        // a view of a stack slot does not leave the frame
        fails(&format!("func.func @f() -> memref<i32> {{\n %s = memref.alloca() : {S}\n %a = memref.field %s, a : {S} to memref<i32>\n func.return %a : memref<i32>\n}}"), "E173");
    }

    #[test]
    fn strip_turns_the_modes_into_hints_and_leaves_other_attributes() {
        let src = "func.func private @f(memref<?xi32> {own, alignment = 16}, memref<?xi32> {borrow}, memref<?xi32> {mut}, memref<i32> {out}) -> memref<?xi32> attributes {res_attrs = [{own}]}";
        let mut c = run(src);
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
        assert!(!text.contains("{own") && !text.contains("borrow") && !text.contains("{mut") && !text.contains("{out"), "{text}");
        assert!(text.contains("alignment = 16"), "{text}");
        // own: noalias; borrow: readonly, nocapture; mut: noalias, nocapture; out: noalias, writeonly, nocapture
        assert!(text.contains("noalias") && text.contains("readonly, nocapture"), "{text}");
        assert!(text.contains("noalias, writeonly, nocapture"), "{text}");
        // the result of a function that gives its caller a buffer is fresh
        assert!(text.contains("res_attrs = [{noalias}]"), "{text}");
        // a second run finds no mode and leaves the hints alone
        let before = text.clone();
        manager.run(&c.ctx, &mut c.module, &consumer, &codes).unwrap();
        let mut again = String::new();
        crate::parser::ir::dumper::Writer::new(&mut again).write_module(&c.ctx, &c.module).expect("prints");
        assert_eq!(before, again);
    }

    #[test]
    fn code_with_no_mode_is_not_looked_at() {
        let (report, ok) = check("func.func @f(%b: memref<4xi32>) {\n memref.dealloc %b : memref<4xi32>\n memref.dealloc %b : memref<4xi32>\n func.return\n}", "verify-ownership");
        assert!(ok, "{report}");
    }
}
