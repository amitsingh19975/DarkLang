//! `check-elim`: deletes the `cf.assert`s that cannot fail, from the ranges of values and the branches already taken, and
//! asks the solver about what those leave (`doc/prover.md`, layers 0, 1 and 3). One it cannot decide stays.
//!
//! Each function is walked once, its blocks after all that lead to them. A loop's header starts from what held on the way in,
//! with everything the loop writes now arbitrary, so nothing is iterated. What a branch or a check that stays says is a fact
//! after it. Nothing a front end merely claims (`assume`, `nsw`, the `post` of a declaration) is used.
//!
//! The checks sit in the library's inlined functions, so those are inlined first. That is not the code as written any more,
//! so a pipeline runs this after `ownership`.
//!
//! Where the module asks ([`Module::unproven`]), an `assert` of the program's own ([`USER_ASSERT`]) that is left unshown is
//! reported. It is judged where it ends up: the copy inlined into a caller knows what the caller knows, a helper on its own
//! does not.
//!
//! With `trap`, nothing is deleted: a check that would have been says so if it ever fails, which would be a bug in this pass.

#[cfg(test)]
pub(crate) mod fuzz;
mod terms;

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index as _, value_store::StringLiteralId};
use dark_lang_diagnostics::errors::diganostic_error::UnprovenAssert;
use rayon::prelude::*;

use self::terms::Terms;
use crate::parser::{
    analysis::{
        ranges::{max_of, Arith, Expr, Facts, Rel, Values, Vn},
        SymbolTableInfo,
    },
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::Type,
        walk::ops_under,
    },
    pass::{Pass, PassCx, PassFailure, PassResult},
    passes::{
        inline::inline_call,
        simplify_cfg::simplify_region,
        strip_checks::erase_with_inputs,
        verify_contracts::{attr, followed, CALL_DEPTH},
    },
};

/// What a check that was to be deleted starts its message with, under `trap`.
pub const TRAPPED: &str = "the prover was wrong here: ";

/// The attribute of a `cf.assert` or `cf.panic` that stands for an `assert` the program wrote itself.
pub const USER_ASSERT: &str = "user_assert";

#[derive(Clone, Default)]
pub struct CheckElimPass {
    /// Keep every check, and mark the ones shown unable to fail.
    pub trap: bool,
    /// Only if the module asks for it ([`Module::check_elim`]), and in the mode it asks for: how the pipelines hold this pass.
    pub asked: bool,
}

impl Pass for CheckElimPass {
    fn name(&self) -> &'static str {
        "check-elim"
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let trap = match (self.asked, cx.module().check_elim) {
            (false, _) => self.trap,
            (true, Some(trap)) => trap,
            (true, None) => return Ok(()),
        };
        let symbols = cx.analysis::<SymbolTableInfo>(target)?;
        let ctx = cx.ctx_shared();
        let functions = |module: &Module| -> Vec<OpId> {
            ops_under(module, target)
                .into_iter()
                .filter(|&op| module.get_string(module.op(op).name) == "func.func" && !module.op(op).regions.is_empty())
                .collect()
        };
        // a check is where the helper that holds it is used. Only the functions that reach one are walked
        let (with_checks, to_inline, helpers) = {
            let module = cx.module();
            let mut reach = Reach { module, ctx: &ctx, symbols: &symbols, seen: AHashMap::new(), order: Vec::new(), calls: AHashMap::new(), helpers: AHashSet::new() };
            for function in functions(module) {
                reach.check(function, 0);
            }
            reach.plan()
        };
        {
            let mut editor = cx.edit()?;
            // each after what it calls, so a helper is put together once and each call of it inlined once
            for &function in &to_inline {
                let module = editor.module();
                let calls: Vec<(OpId, OpId)> = ops_under(module, function)
                    .into_iter()
                    .filter_map(|op| followed(module, &ctx, &symbols, op).map(|callee| (op, callee)))
                    .filter(|&(_, callee)| callee != function)
                    .collect();
                // (the last first: splitting a block at a call moves what follows it)
                for (call, callee) in calls.into_iter().rev() {
                    inline_call(&mut editor, &ctx, call, callee);
                }
            }
        }
        let module = cx.module();
        let (mut checks, mut solved, mut shown) = (0u64, 0u64, Vec::new());
        // a walk only reads, so each function has its own on whatever core is free; in their order again after
        let walked: Vec<(OpId, u64, u64, Vec<OpId>, Vec<OpId>)> = with_checks
            .par_iter()
            .map(|&function| {
                let mut walk = Walk::new(module, &ctx, function);
                if let Some(&region) = module.op(function).regions.first() {
                    walk.region(region, Vec::new(), State::default());
                }
                (function, walk.checks, walk.solved, walk.shown, walk.unshown)
            })
            .collect();
        let mut unshown = Vec::new();
        for (function, of, by_solver, ops, left) in walked {
            if !helpers.contains(&function) {
                unshown.extend(left);
            }
            checks += of;
            solved += by_solver;
            shown.extend(ops.into_iter().map(|op| (function, op)));
        }
        cx.stat("checks", checks);
        cx.stat("shown", shown.len() as u64);
        cx.stat("solved", solved);
        let failed = module.unproven.is_some_and(|error| report(cx, &unshown, error));
        if shown.is_empty() {
            return Ok(());
        }
        let mut editor = cx.edit()?;
        if trap {
            for (_, check) in shown {
                let message = text(editor.module(), &ctx, check, "msg").unwrap_or_default();
                if message.starts_with(TRAPPED) {
                    continue;
                }
                let message = editor.module().intern_string(&format!("{TRAPPED}{message}"));
                let message = ctx.intern_attr(AttrValue::Str(message, TokenSpanIndex::INVALID));
                editor.set_attr(&ctx, check, "msg", message);
            }
            return if failed { Err(PassFailure) } else { Ok(()) };
        }
        let mut bodies = AHashSet::new();
        for (function, check) in shown {
            erase_with_inputs(&mut editor, check);
            bodies.extend(editor.module().op(function).regions.first().copied());
        }
        for region in bodies {
            simplify_region(&mut editor, &ctx, region);
        }
        if failed { Err(PassFailure) } else { Ok(()) }
    }
}

/// Says which `assert`s of the program were not shown, once per place; whether that fails the build.
fn report(cx: &PassCx<'_>, unshown: &[OpId], error: bool) -> bool {
    let module = cx.module();
    let mut places = AHashSet::new();
    for &op in unshown {
        if !places.insert(module.op(op).loc) {
            continue;
        }
        if error {
            cx.diagnostics().error_at(op, UnprovenAssert::diag());
        } else {
            cx.diagnostics().warning_at(op, UnprovenAssert::diag());
        }
    }
    error && !places.is_empty()
}

/// Which functions have a check, in them or in what would be inlined into them.
struct Reach<'a> {
    module: &'a Module,
    ctx: &'a Context,
    symbols: &'a SymbolTableInfo,
    seen: AHashMap<OpId, bool>,
    /// Those that have a check or a call to inline, each after those it calls.
    order: Vec<OpId>,
    /// The helpers each one calls.
    calls: AHashMap<OpId, Vec<OpId>>,
    /// Those inlined somewhere, which are judged there and not on their own.
    helpers: AHashSet<OpId>,
}

impl Reach<'_> {
    fn check(&mut self, function: OpId, depth: u32) -> bool {
        if let Some(&has) = self.seen.get(&function) {
            return has;
        }
        // (a way round back to here finds nothing more than this visit will)
        self.seen.insert(function, false);
        let (mut has, mut calls) = (false, Vec::new());
        for op in ops_under(self.module, function) {
            if self.module.get_string(self.module.op(op).name) == "cf.assert" || (self.module.unproven.is_some() && attr(self.module, self.ctx, op, USER_ASSERT).is_some()) {
                has = true;
            } else if depth < CALL_DEPTH
                && let Some(callee) = followed(self.module, self.ctx, self.symbols, op)
            {
                self.helpers.insert(callee);
                calls.push(callee);
                has |= self.check(callee, depth + 1);
            }
        }
        self.seen.insert(function, has);
        if has || !calls.is_empty() {
            self.order.push(function);
        }
        self.calls.insert(function, calls);
        has
    }

    /// The functions with a check; those to inline into, which are them and every helper they reach, in the order to do it;
    /// and the helpers.
    fn plan(self) -> (Vec<OpId>, Vec<OpId>, AHashSet<OpId>) {
        let with_checks: Vec<OpId> = self.order.iter().copied().filter(|f| self.seen[f]).collect();
        // (a helper with no check of its own still has to be put together, or what it calls stays a call where it is used)
        let mut reached: AHashSet<OpId> = with_checks.iter().copied().collect();
        let mut rest = with_checks.clone();
        while let Some(function) = rest.pop() {
            rest.extend(self.calls.get(&function).into_iter().flatten().copied().filter(|&f| reached.insert(f)));
        }
        let to_inline = self.order.iter().copied().filter(|f| reached.contains(f)).collect();
        (with_checks, to_inline, self.helpers)
    }
}

fn text(module: &Module, ctx: &Context, op: OpId, key: &str) -> Option<String> {
    match attr(module, ctx, op, key)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
        AttrValue::Id(s, _) => Some(module.get_ident(*s).to_string()),
        AttrValue::List(items, _) => match items.first()? {
            AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
            AttrValue::Id(s, _) => Some(module.get_ident(*s).to_string()),
            _ => None,
        },
        _ => None,
    }
}

fn integer(module: &Module, ctx: &Context, value: &AttrValue) -> Option<i128> {
    match value {
        AttrValue::Bool(b, _) => Some(i128::from(*b)),
        AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i128::try_from(n).ok()),
        AttrValue::Typed { value, .. } => integer(module, ctx, ctx.get_attr(*value)?),
        _ => None,
    }
}

/// What holds at a program point.
#[derive(Clone, Default)]
struct State {
    facts: Facts,
    /// What each local that only loads and stores reach holds.
    slots: AHashMap<ValueId, Vn>,
    /// Moves on whenever other memory may have been written, so a load after is not the load before.
    memory: u32,
    /// The condition under which this point is reached, for the solver.
    reach: terms::Reach,
}

/// What an op computes from, for one value number per computation.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Expr(u32, Expr),
    /// With the range it was shown to have, which is its own at each place.
    Arith(&'static str, u32, Vn, Vn, u128, u128),
    /// A conversion, with the range it was shown to have where the number stays the same (else the whole of its width).
    Cast(bool, u32, Vn, u128, u128),
    Length(Vn),
    /// A load: the memory it reads, its address and indices, and the type read.
    Load(u32, Vec<Vn>, u32),
    Part(Vn, u32),
    /// An address or a part of a value: an op that only computes it, its attributes, operands and type. (The same, however often
    /// it is written again: a field read twice is one value where nothing was written between.)
    Read(StringLiteralId, AttrId, Vec<Vn>, u32),
}

/// A way into a block or out of a region: the state, and the values handed over.
struct Edge {
    state: State,
    values: Vec<Vn>,
}

struct Walk<'a> {
    module: &'a Module,
    ctx: &'a Context,
    values: Values,
    terms: Terms,
    env: AHashMap<ValueId, Vn>,
    numbered: AHashMap<Key, Vn>,
    /// The locals whose address is only loaded from and stored to.
    local: AHashSet<ValueId>,
    memories: u32,
    checks: u64,
    shown: Vec<OpId>,
    /// The [`USER_ASSERT`]s left unshown, where the module asks for them.
    unshown: Vec<OpId>,
    /// How many of those the ranges left to the solver.
    solved: u64,
}

impl<'a> Walk<'a> {
    fn new(module: &'a Module, ctx: &'a Context, function: OpId) -> Self {
        let ops = ops_under(module, function);
        let name = |op: OpId| module.get_string(module.op(op).name);
        let mut local: AHashSet<ValueId> = ops
            .iter()
            .filter(|&&op| name(op) == "memref.alloca" && module.op(op).operands.is_empty())
            .filter_map(|&op| module.op(op).results.first().map(|&(r, _)| r))
            .collect();
        for &op in &ops {
            let data = module.op(op);
            for (at, operand) in data.operands.iter().enumerate() {
                let address = match name(op) {
                    "memref.load" => at == 0 && data.operands.len() == 1,
                    "memref.store" => at == 1 && data.operands.len() == 2,
                    _ => false,
                };
                if !address {
                    local.remove(&operand.value);
                }
            }
            for successor in &data.successors {
                for operand in &successor.args {
                    local.remove(&operand.value);
                }
            }
        }
        Walk {
            module,
            ctx,
            values: Values::default(),
            terms: Terms::new(),
            env: AHashMap::new(),
            numbered: AHashMap::new(),
            local,
            memories: 0,
            checks: 0,
            shown: Vec::new(),
            unshown: Vec::new(),
            solved: 0,
        }
    }

    fn reported(&self, op: OpId) -> bool {
        self.module.unproven.is_some() && attr(self.module, self.ctx, op, USER_ASSERT).is_some()
    }

    fn name(&self, op: OpId) -> &'a str {
        self.module.get_string(self.module.op(op).name)
    }

    /// The width of an integer type; 0 for anything else.
    fn width(&self, value: ValueId) -> u32 {
        match self.ctx.get_type(self.module.value(value).ty.base()) {
            Some(Type::Integer(w)) if *w <= 128 => *w,
            Some(Type::Index { .. }) => self.module.target.pointer_width(),
            _ => 0,
        }
    }

    fn of(&mut self, value: ValueId) -> Vn {
        match self.env.get(&value) {
            Some(&v) => v,
            None => {
                let width = self.width(value);
                let v = self.values.any(width);
                self.env.insert(value, v);
                v
            }
        }
    }

    fn number(&mut self, key: Key, make: impl FnOnce(&mut Values) -> Vn) -> Vn {
        match self.numbered.get(&key) {
            Some(&v) => v,
            None => {
                let v = make(&mut self.values);
                self.numbered.insert(key, v);
                v
            }
        }
    }

    /// The value of `op`, which computes `result` from `operands` alone.
    fn read(&mut self, op: OpId, operands: &[ValueId], result: ValueId) -> Vn {
        let from = self.env_of(operands);
        let data = self.module.op(op);
        let (width, ty) = (self.width(result), self.module.value(result).ty.base().value() as u32);
        self.number(Key::Read(data.name, data.attrs, from, ty), |values| values.any(width))
    }

    fn expr(&mut self, width: u32, expr: Expr) -> Vn {
        self.number(Key::Expr(width, expr), |values| values.computed(width, expr))
    }

    /// The blocks of `region`, each after every block that leads to it, but for the ways round a loop, which are returned too.
    fn order(&self, region: RegionId) -> (Vec<BlockId>, AHashSet<(BlockId, BlockId)>) {
        let (mut order, mut back) = (Vec::new(), AHashSet::new());
        let Some(&entry) = self.module.region(region).blocks.first() else { return (order, back) };
        let (mut open, mut done) = (AHashSet::new(), AHashSet::new());
        let mut stack = vec![(entry, false)];
        while let Some((block, leaving)) = stack.pop() {
            if leaving {
                open.remove(&block);
                if done.insert(block) {
                    order.push(block);
                }
                continue;
            }
            if done.contains(&block) || !open.insert(block) {
                continue;
            }
            stack.push((block, true));
            for op in self.module.block_ops(block) {
                for successor in &self.module.op(op).successors {
                    if open.contains(&successor.block) {
                        back.insert((block, successor.block));
                    } else {
                        stack.push((successor.block, false));
                    }
                }
            }
        }
        order.reverse();
        (order, back)
    }

    /// Everything the loop at `header` may write is arbitrary in `state`; false for a loop this cannot bound.
    fn enter_loop(&mut self, order: &[BlockId], back: &AHashSet<(BlockId, BlockId)>, header: BlockId, state: &mut State) {
        let mut into: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
        for &block in order {
            for op in self.module.block_ops(block) {
                for successor in &self.module.op(op).successors {
                    into.entry(successor.block).or_default().push(block);
                }
            }
        }
        let mut members: AHashSet<BlockId> = [header].into_iter().collect();
        let mut rest: Vec<BlockId> = back.iter().filter(|(_, to)| *to == header).map(|&(from, _)| from).collect();
        while let Some(block) = rest.pop() {
            if members.insert(block) {
                rest.extend(into.get(&block).into_iter().flatten().copied());
            }
        }
        let ops: Vec<OpId> = members.iter().flat_map(|&b| self.module.block_ops(b)).collect();
        for op in ops {
            self.forget_written(op, state);
        }
    }

    /// What `op`, or anything it holds, writes is arbitrary in `state`.
    fn forget_written(&mut self, op: OpId, state: &mut State) {
        let inner: Vec<OpId> = std::iter::once(op).chain(ops_under(self.module, op)).collect();
        for op in inner {
            let data = self.module.op(op);
            if self.name(op) == "memref.store"
                && let Some(slot) = data.operands.get(1).map(|u| u.value)
                && self.local.contains(&slot)
            {
                state.slots.remove(&slot);
            } else if self.may_write(op) {
                self.wrote(state);
            }
        }
    }

    fn may_write(&self, op: OpId) -> bool {
        let name = self.name(op);
        let reads_only = ["arith.", "index.", "struct.", "array.", "cf.", "llvm.intr.sadd", "llvm.intr.uadd", "llvm.intr.ssub", "llvm.intr.usub", "llvm.intr.smul", "llvm.intr.umul"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
            || matches!(
                name,
                "gen.cast" | "memref.load" | "llvm.load" | "memref.dim" | "memref.as_ptr" | "memref.from_ptr" | "memref.alloca" | "llvm.getelementptr" | "llvm.extractvalue"
                    | "scf.execute_region" | "scf.yield" | "scf.condition" | "scf.while" | "scf.for" | "affine.for" | "affine.yield" | "affine.load"
                    | "affine.apply" | "func.return"
            );
        !reads_only
    }

    fn wrote(&mut self, state: &mut State) {
        self.memories += 1;
        state.memory = self.memories;
    }

    /// Walks `region` from `state` with `args`, and returns the ways out of it.
    fn region(&mut self, region: RegionId, args: Vec<Vn>, state: State) -> Vec<Edge> {
        let (order, back) = self.order(region);
        let mut incoming: AHashMap<BlockId, Vec<Edge>> = AHashMap::new();
        if let Some(&entry) = order.first() {
            incoming.insert(entry, vec![Edge { state, values: args }]);
        }
        let mut exits = Vec::new();
        for &block in &order {
            let Some(edges) = incoming.remove(&block) else { continue };
            let Edge { mut state, mut values } = self.join(edges);
            let params = self.module.block(block).args.to_vec();
            if back.iter().any(|&(_, to)| to == block) {
                self.enter_loop(&order, &back, block, &mut state);
                values.clear();
            }
            let mut values = values.into_iter();
            for &param in &params {
                let value = values.next().filter(|&v| self.values.width(v) == self.width(param));
                match value {
                    Some(v) => self.env.insert(param, v),
                    None => self.env.remove(&param),
                };
            }
            let ops: Vec<OpId> = self.module.block_ops(block).collect();
            for op in ops {
                let data = self.module.op(op);
                match self.name(op) {
                    "cf.br" | "cf.cond_br" | "cf.switch" => {
                        let condition = (self.name(op) == "cf.cond_br").then(|| data.operands.first().map(|u| self.of(u.value))).flatten();
                        for (at, successor) in data.successors.iter().enumerate() {
                            if back.contains(&(block, successor.block)) {
                                continue;
                            }
                            let values = successor.args.iter().map(|u| self.of(u.value)).collect();
                            let mut next = state.clone();
                            if let Some(condition) = condition {
                                self.values.assume(&mut next.facts, condition, at == 0);
                                next.reach = self.terms.and(&self.values, next.reach, condition, at == 0);
                            } else if data.successors.len() > 1 {
                                next.reach = self.terms.some_way(next.reach);
                            }
                            incoming.entry(successor.block).or_default().push(Edge { state: next, values });
                        }
                    }
                    "func.return" | "scf.yield" | "scf.condition" | "affine.yield" => {
                        let values = data.operands.iter().map(|u| self.of(u.value)).collect();
                        exits.push(Edge { state: state.clone(), values });
                    }
                    // an `assert` whose message is put together on the way out is reached only if it fails
                    "cf.panic" if self.reported(op) => {
                        let never = self.values.constant(1, 0);
                        if !self.values.holds(&state.facts, never, true) && !self.terms.holds(&self.values, state.reach, never) {
                            self.unshown.push(op);
                        }
                    }
                    _ => self.op(op, &mut state),
                }
            }
        }
        exits
    }

    /// One state and one value per place, from all the ways in.
    fn join(&mut self, mut edges: Vec<Edge>) -> Edge {
        let Some(first) = edges.pop() else { return Edge { state: State::default(), values: Vec::new() } };
        if edges.is_empty() {
            return first;
        }
        edges.push(first);
        let count = edges[0].values.len();
        let values = (0..count)
            .map(|i| {
                let out = self.merge(&edges.iter().map(|e| (&e.state.facts, e.values.get(i).copied())).collect::<Vec<_>>());
                self.joined(out, edges.iter().map(|e| (e.state.reach, e.values.get(i).copied())));
                out
            })
            .collect();
        let mut state = edges[0].state.clone();
        state.reach = self.terms.either(edges.iter().map(|e| e.state.reach).collect());
        for edge in &edges[1..] {
            state.facts.meet(&edge.state.facts);
            if edge.state.memory != state.memory {
                self.wrote(&mut state);
            }
        }
        let slots: Vec<ValueId> = state.slots.keys().copied().collect();
        for slot in slots {
            let held: Vec<(&Facts, Option<Vn>)> = edges.iter().map(|e| (&e.state.facts, e.state.slots.get(&slot).copied())).collect();
            if held.iter().any(|(_, v)| v.is_none()) {
                state.slots.remove(&slot);
            } else {
                let merged = self.merge(&held);
                self.joined(merged, edges.iter().map(|e| (e.state.reach, e.state.slots.get(&slot).copied())));
                state.slots.insert(slot, merged);
            }
        }
        Edge { state, values }
    }

    /// Tells the solver that `out` is the one of `from` whose way was taken.
    fn joined(&mut self, out: Vn, from: impl Iterator<Item = (terms::Reach, Option<Vn>)>) {
        let from: Vec<(terms::Reach, Vn)> = from.filter_map(|(reach, v)| v.map(|v| (reach, v))).collect();
        self.terms.joined(&self.values, out, &from);
    }

    /// A value that is one of `from`: itself if they are all one, else anything in the range they span.
    fn merge(&mut self, from: &[(&Facts, Option<Vn>)]) -> Vn {
        let Some(first) = from.first().and_then(|&(_, v)| v) else { return self.values.any(0) };
        if from.iter().all(|&(_, v)| v == Some(first)) {
            return first;
        }
        let width = self.values.width(first);
        if width == 0 || from.iter().any(|&(_, v)| v.is_none_or(|v| self.values.width(v) != width)) {
            return self.values.any(width);
        }
        let lo = from.iter().filter_map(|&(facts, v)| v.map(|v| self.values.lower(facts, v))).min().unwrap_or(0);
        let hi = from.iter().filter_map(|&(facts, v)| v.map(|v| self.values.upper(facts, v))).max().unwrap_or_else(|| max_of(width));
        self.values.ranged(width, lo, hi.max(lo))
    }

    fn op(&mut self, op: OpId, state: &mut State) {
        let data = self.module.op(op);
        let name = self.name(op);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let results: Vec<ValueId> = data.results.iter().map(|&(r, _)| r).collect();
        let width = results.first().map_or(0, |&r| self.width(r));
        let out = match name {
            "cf.assert" => {
                self.checks += 1;
                if let Some(&condition) = operands.first() {
                    let condition = self.of(condition);
                    if self.values.holds(&state.facts, condition, true) {
                        self.shown.push(op);
                    } else if self.terms.holds(&self.values, state.reach, condition) {
                        self.solved += 1;
                        self.shown.push(op);
                    } else if self.reported(op) {
                        self.unshown.push(op);
                    }
                    // it is so afterwards either way
                    self.values.assume(&mut state.facts, condition, true);
                    state.reach = self.terms.and(&self.values, state.reach, condition, true);
                }
                return;
            }
            "arith.constant" => {
                let value = attr(self.module, self.ctx, op, "value").and_then(|v| integer(self.module, self.ctx, v));
                value.filter(|_| width > 0).map(|n| self.values.constant(width, n as u128))
            }
            "arith.cmpi" if operands.len() == 2 => {
                let (a, b) = (self.of(operands[0]), self.of(operands[1]));
                let relation = match text(self.module, self.ctx, op, "predicate").as_deref() {
                    Some("eq") => Some((Rel::Eq, a, b)),
                    Some("ne") => Some((Rel::Ne, a, b)),
                    Some("ult") => Some((Rel::Ult, a, b)),
                    Some("ule") => Some((Rel::Ule, a, b)),
                    Some("ugt") => Some((Rel::Ult, b, a)),
                    Some("uge") => Some((Rel::Ule, b, a)),
                    Some("slt") => Some((Rel::Slt, a, b)),
                    Some("sle") => Some((Rel::Sle, a, b)),
                    Some("sgt") => Some((Rel::Slt, b, a)),
                    Some("sge") => Some((Rel::Sle, b, a)),
                    _ => None,
                };
                relation.filter(|_| self.values.width(a) > 0).map(|(rel, a, b)| self.expr(1, Expr::Cmp(rel, a, b)))
            }
            "arith.andi" | "arith.ori" | "arith.xori" if width == 1 && operands.len() == 2 => {
                let (a, b) = (self.of(operands[0]), self.of(operands[1]));
                let truth = self.values.constant(1, 1);
                match name {
                    "arith.andi" => Some(self.expr(1, Expr::And(a, b))),
                    "arith.ori" => Some(self.expr(1, Expr::Or(a, b))),
                    _ if b == truth => Some(self.expr(1, Expr::Not(a))),
                    _ if a == truth => Some(self.expr(1, Expr::Not(b))),
                    _ => None,
                }
            }
            "arith.addi" | "arith.subi" | "arith.muli" | "arith.divui" | "arith.remui" | "arith.andi" | "arith.shrui" if width > 0 && operands.len() == 2 => {
                let operands = self.env_of(&operands);
                Some(self.arithmetic(name, width, operands, state))
            }
            "arith.extui" | "arith.extsi" | "arith.trunci" | "arith.index_cast" | "arith.index_castui" if width > 0 && operands.len() == 1 => {
                let a = self.of(operands[0]);
                let signed = matches!(name, "arith.extsi" | "arith.index_cast");
                Some(self.cast(a, width, signed, state))
            }
            "arith.select" if operands.len() == 3 => {
                let (a, b) = (self.of(operands[1]), self.of(operands[2]));
                let merged = self.merge(&[(&state.facts, Some(a)), (&state.facts, Some(b))]);
                Some(merged)
            }
            "llvm.intr.sadd.with.overflow" | "llvm.intr.uadd.with.overflow" | "llvm.intr.ssub.with.overflow" | "llvm.intr.usub.with.overflow"
            | "llvm.intr.smul.with.overflow" | "llvm.intr.umul.with.overflow" => {
                // (the pair is one value; its parts are read by `llvm.extractvalue`)
                if let (Some(&pair), [a, b]) = (results.first(), operands.as_slice()) {
                    let (a, b) = (self.of(*a), self.of(*b));
                    let kind = if name.contains("add") { Arith::Add } else if name.contains("sub") { Arith::Sub } else { Arith::Mul };
                    let overflows = self.expr(1, Expr::Overflows(kind, name.starts_with("llvm.intr.s"), a, b));
                    let plain = match kind {
                        Arith::Add => "arith.addi",
                        Arith::Sub => "arith.subi",
                        Arith::Mul => "arith.muli",
                    };
                    let bits = self.values.width(a);
                    let sum = self.arithmetic(plain, bits, vec![a, b], state);
                    self.terms.operation(&self.values, plain, sum, &[a, b]);
                    let v = self.values.any(0);
                    self.env.insert(pair, v);
                    self.numbered.insert(Key::Part(v, 0), sum);
                    self.numbered.insert(Key::Part(v, 1), overflows);
                }
                return;
            }
            "llvm.extractvalue" if operands.len() == 1 => {
                let pair = self.of(operands[0]);
                let at = match attr(self.module, self.ctx, op, "position") {
                    Some(AttrValue::List(at, _) | AttrValue::DenseArray { values: at, .. }) => at.first().and_then(|v| integer(self.module, self.ctx, v)),
                    _ => None,
                };
                let part = at.and_then(|at| self.numbered.get(&Key::Part(pair, at as u32)).copied());
                part.or_else(|| results.first().map(|&r| self.read(op, &operands, r)))
            }
            // (an index goes into a slice's `[]` as an array of one)
            "struct.make" | "array.make" => {
                let whole = self.values.any(0);
                for (at, &operand) in operands.iter().enumerate() {
                    let part = self.of(operand);
                    self.numbered.insert(Key::Part(whole, at as u32), part);
                }
                Some(whole)
            }
            "struct.extract" | "array.extract" if operands.len() == 1 => {
                let whole = self.of(operands[0]);
                let at = self.position(op, self.module.value(operands[0]).ty);
                let part = at.and_then(|at| self.numbered.get(&Key::Part(whole, at)).copied()).filter(|&v| self.values.width(v) == width);
                part.or_else(|| results.first().map(|&r| self.read(op, &operands, r)))
            }
            "llvm.getelementptr" | "memref.as_ptr" | "memref.from_ptr" | "memref.subview" | "memref.field" | "gen.cast" if results.len() == 1 => {
                Some(self.read(op, &operands, results[0]))
            }
            "memref.dim" if operands.len() == 2 => {
                let memref = self.of(operands[0]);
                Some(self.number(Key::Length(memref), |values| values.any(width)))
            }
            "memref.load" if operands.len() == 1 && self.local.contains(&operands[0]) => {
                let held = state.slots.get(&operands[0]).copied().filter(|&v| self.values.width(v) == width);
                let held = held.unwrap_or_else(|| self.values.any(width));
                state.slots.insert(operands[0], held);
                Some(held)
            }
            "memref.store" if operands.len() == 2 && self.local.contains(&operands[1]) => {
                let value = self.of(operands[0]);
                state.slots.insert(operands[1], value);
                return;
            }
            "llvm.load" | "memref.load" if !operands.is_empty() => {
                // a load is the one before it while nothing was written between; not so for one that says other threads write
                let shared = ["volatile_", "volatile", "atomic", "ordering"].iter().any(|k| attr(self.module, self.ctx, op, k).is_some());
                let address = self.env_of(&operands);
                let memory = state.memory;
                let ty = results.first().map_or(0, |&r| self.module.value(r).ty.base().value() as u32);
                (!shared).then(|| self.number(Key::Load(memory, address, ty), |values| values.any(width)))
            }
            "scf.execute_region" => {
                let exits = data.regions.first().map(|&r| self.region(r, Vec::new(), state.clone())).unwrap_or_default();
                if exits.is_empty() {
                    return;
                }
                let Edge { state: after, values } = self.join(exits);
                *state = after;
                for (&result, value) in results.iter().zip(values) {
                    self.env.insert(result, value);
                }
                return;
            }
            "scf.for" | "scf.while" | "affine.for" => {
                self.structured_loop(op, state);
                return;
            }
            _ => None,
        };
        if let (Some(out), Some(&result)) = (out, results.first()) {
            self.env.insert(result, out);
        }
        // and what the solver is told of it
        if let [result] = results.as_slice()
            && width > 0
        {
            let out = self.of(*result);
            match name {
                "arith.constant" => {
                    if let Some(n) = attr(self.module, self.ctx, op, "value").and_then(|v| integer(self.module, self.ctx, v)) {
                        self.terms.constant(&self.values, out, n as u128);
                    }
                }
                _ if name.starts_with("arith.") => {
                    let from = self.env_of(&operands);
                    self.terms.operation(&self.values, name, out, &from);
                }
                _ => {}
            }
        }
        if !data.regions.is_empty() {
            self.forget_written(op, state);
        } else if self.may_write(op) {
            self.wrote(state);
        }
    }

    /// The position of the field `op` names in `ty`.
    fn position(&self, op: OpId, ty: TypeId) -> Option<u32> {
        let name = text(self.module, self.ctx, op, "field")?;
        match self.ctx.get_type(ty.base())? {
            Type::Struct { fields, .. } => fields.iter().position(|f| self.module.get_string(f.name) == name).map(|at| at as u32),
            _ => name.parse().ok(),
        }
    }

    fn env_of(&mut self, operands: &[ValueId]) -> Vec<Vn> {
        operands.iter().map(|&v| self.of(v)).collect()
    }

    /// A bound of an `affine.for`: the number it writes, or the next of its `operands`.
    fn affine_bound(&mut self, op: OpId, key: &str, width: u32, operands: &mut impl Iterator<Item = ValueId>) -> Option<Vn> {
        match attr(self.module, self.ctx, op, key) {
            Some(written) => integer(self.module, self.ctx, written).map(|n| self.values.constant(width, n as u128)),
            None => operands.next().map(|v| self.of(v)),
        }
    }

    /// An `scf.for`, `affine.for` or `scf.while`: its body is walked once, from a state in which all it writes is arbitrary.
    fn structured_loop(&mut self, op: OpId, state: &mut State) {
        let data = self.module.op(op);
        let regions = data.regions.to_vec();
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let kind = self.name(op);
        self.forget_written(op, state);
        if kind != "scf.while" {
            let Some(&body) = regions.first() else { return };
            let iv = self.module.region(body).blocks.first().and_then(|&b| self.module.block(b).args.first().copied());
            let mut inside = state.clone();
            let mut args = Vec::new();
            if let Some(iv) = iv {
                let width = self.width(iv);
                let v = self.values.any(width);
                let (from, to) = if kind == "affine.for" {
                    let mut rest = operands.iter().copied();
                    (self.affine_bound(op, "lower_bound", width, &mut rest), self.affine_bound(op, "upper_bound", width, &mut rest))
                } else {
                    (operands.first().map(|&v| self.of(v)), operands.get(1).map(|&v| self.of(v)))
                };
                let unsigned = attr(self.module, self.ctx, op, "unsignedCmp").is_some();
                if width > 0
                    && let (Some(from), Some(to)) = (from, to)
                {
                    Values::relate(&mut inside.facts, if unsigned { Rel::Ule } else { Rel::Sle }, from, v);
                    Values::relate(&mut inside.facts, if unsigned { Rel::Ult } else { Rel::Slt }, v, to);
                    inside.reach = self.terms.related(&self.values, inside.reach, if unsigned { Rel::Ule } else { Rel::Sle }, from, v);
                    inside.reach = self.terms.related(&self.values, inside.reach, if unsigned { Rel::Ult } else { Rel::Slt }, v, to);
                }
                args.push(v);
            }
            self.region(body, args, inside);
            return;
        }
        let [before, after] = regions.as_slice() else { return };
        let exits = self.region(*before, Vec::new(), state.clone());
        for Edge { state: mut inside, values } in exits {
            let mut values = values.into_iter();
            if let Some(condition) = values.next() {
                self.values.assume(&mut inside.facts, condition, true);
                inside.reach = self.terms.and(&self.values, inside.reach, condition, true);
            }
            self.region(*after, values.collect(), inside);
        }
    }

    fn cast(&mut self, a: Vn, width: u32, signed: bool, state: &State) -> Vn {
        let from = self.values.width(a);
        // the same bits read the same
        if from == width {
            return a;
        }
        let (lo, hi) = (self.values.lower(&state.facts, a), self.values.upper(&state.facts, a));
        let natural = from > 0 && hi <= max_of(from) >> 1;
        let fits = from > 0 && if width > from { !signed || natural } else { hi <= max_of(width) };
        if fits {
            // (the range depends on where this is reached: the same conversion is one value where it has the same range)
            return self.number(Key::Cast(signed, width, a, lo, hi), |values| values.ranged(width, lo, hi));
        }
        self.number(Key::Cast(signed, width, a, 0, max_of(width)), |values| values.any(width))
    }

    fn arithmetic(&mut self, name: &str, width: u32, operands: Vec<Vn>, state: &mut State) -> Vn {
        let [a, b] = operands[..] else { return self.values.any(width) };
        let facts = &state.facts;
        let (al, ah) = (self.values.lower(facts, a), self.values.upper(facts, a));
        let (bl, bh) = (self.values.lower(facts, b), self.values.upper(facts, b));
        let full = (0, max_of(width));
        let (lo, hi) = match name {
            "arith.addi" if self.values.fits(facts, Arith::Add, false, a, b) => (al.saturating_add(bl), ah.saturating_add(bh)),
            "arith.subi" if self.values.fits(facts, Arith::Sub, false, a, b) => (al.saturating_sub(bh), ah.saturating_sub(bl)),
            "arith.muli" if self.values.fits(facts, Arith::Mul, false, a, b) => (al.saturating_mul(bl), ah.saturating_mul(bh)),
            "arith.divui" if bl > 0 => (al / bh.max(1), ah / bl),
            // (where the facts contradict each other, on a path nothing takes, `bh` can be below `bl`)
            "arith.remui" if bl > 0 => (0, ah.min(bh.saturating_sub(1))),
            "arith.andi" => (0, ah.min(bh)),
            "arith.shrui" if bh < u128::from(width) => (al >> bh, ah >> bl.min(bh)),
            _ => full,
        };
        let hi = hi.max(lo);
        // the same computation is the same value, where it is known to the same range
        let name_key = match name {
            "arith.addi" => "add",
            "arith.subi" => "sub",
            "arith.muli" => "mul",
            "arith.divui" => "div",
            "arith.remui" => "rem",
            "arith.andi" => "and",
            _ => "shr",
        };
        let out = self.number(Key::Arith(name_key, width, a, b, lo, hi), |values| values.ranged(width, lo, hi));
        match name {
            "arith.addi" if self.values.fits(facts, Arith::Add, false, a, b) => {
                Values::relate(&mut state.facts, Rel::Ule, a, out);
                Values::relate(&mut state.facts, Rel::Ule, b, out);
                if bl == 1 && bh == 1 {
                    Values::successor(&mut state.facts, a, out);
                }
            }
            "arith.subi" if self.values.fits(facts, Arith::Sub, false, a, b) => Values::relate(&mut state.facts, Rel::Ule, out, a),
            "arith.divui" | "arith.shrui" => Values::relate(&mut state.facts, Rel::Ule, out, a),
            "arith.remui" if bl > 0 => Values::relate(&mut state.facts, Rel::Ult, out, b),
            "arith.andi" => {
                Values::relate(&mut state.facts, Rel::Ule, out, a);
                Values::relate(&mut state.facts, Rel::Ule, out, b);
            }
            _ => {}
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    /// The `cf.assert`s of `source` left after the pass.
    fn left(source: &str) -> usize {
        after("check-elim", source).matches("cf.assert").count()
    }

    /// `source` after the pass `pass`.
    fn after(pass: &str, source: &str) -> String {
        let mut c = run(source);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse(&format!("{pass}, verify-structure, verify-types"), &registry).expect("known passes"));
        let ran = manager.run(&c.ctx, &mut c.module, &consumer, &dark_lang_diagnostics::code_registry());
        assert!(ran.is_ok(), "{}", capture.take());
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        text
    }

    /// `body` after `%i`, `%n` and a check that they are in order where `%c` holds.
    fn guarded(body: &str) -> usize {
        left(&format!(
            "func.func @f(%i: i32, %n: i32) {{\n %c = arith.cmpi ult, %i, %n : i32\n cf.cond_br %c, ^in, ^out\n^in:\n{body}\n cf.br ^out\n^out:\n func.return\n}}"
        ))
    }

    #[test]
    fn what_a_branch_says_is_used_where_it_holds() {
        assert_eq!(guarded(" %d = arith.cmpi ult, %i, %n : i32\n cf.assert %d, \"x\""), 0);
        assert_eq!(guarded(" %d = arith.cmpi ugt, %n, %i : i32\n cf.assert %d, \"x\""), 0);
        assert_eq!(guarded(" %d = arith.cmpi ule, %i, %n : i32\n cf.assert %d, \"x\""), 0);
        // one more than `i` is at most `n`, not below it
        let next = " %one = arith.constant 1 : i32\n %j = arith.addi %i, %one : i32\n";
        assert_eq!(guarded(&format!("{next} %d = arith.cmpi ule, %j, %n : i32\n cf.assert %d, \"x\"")), 0);
        assert_eq!(guarded(&format!("{next} %d = arith.cmpi ult, %j, %n : i32\n cf.assert %d, \"x\"")), 1);
        // not so as signed values
        assert_eq!(guarded(" %d = arith.cmpi slt, %i, %n : i32\n cf.assert %d, \"x\""), 1);
    }

    #[test]
    fn what_does_not_hold_on_every_way_in_is_not_known() {
        let after = "func.func @f(%i: i32, %n: i32) {\n %c = arith.cmpi ult, %i, %n : i32\n cf.cond_br %c, ^a, ^b\n^a:\n cf.br ^b\n^b:\n cf.assert %c, \"x\"\n func.return\n}";
        assert_eq!(left(after), 1);
    }

    #[test]
    fn a_check_that_stays_holds_after_it() {
        let twice = "func.func @f(%i: i32, %n: i32) {\n %c = arith.cmpi ult, %i, %n : i32\n cf.assert %c, \"x\"\n %d = arith.cmpi ult, %i, %n : i32\n cf.assert %d, \"y\"\n func.return\n}";
        assert_eq!(left(twice), 1);
    }

    #[test]
    fn what_a_helper_without_a_check_calls_is_inlined_too() {
        let helper = |name: &str, body: &str| {
            format!("func.func private @{name}(%k: i32) -> i32 attributes {{alwaysinline}} {{\n{body}\n func.return %r : i32\n}}\n")
        };
        let low = helper("low", " %seven = arith.constant 7 : i32\n %r = arith.andi %k, %seven : i32");
        let mid = helper("mid", " %r = func.call @low(%k) : (i32) -> i32");
        let top = helper("top", " %r = func.call @mid(%k) : (i32) -> i32");
        let f = "func.func @f(%k: i32) {\n %r = func.call @top(%k) : (i32) -> i32\n %eight = arith.constant 8 : i32\n %c = arith.cmpi ult, %r, %eight : i32\n cf.assert %c, \"x\"\n func.return\n}\n";
        // whichever comes first in the module
        assert_eq!(left(&format!("{low}{mid}{top}{f}")), 0);
        assert_eq!(left(&format!("{f}{top}{mid}{low}")), 0);
    }

    #[test]
    fn a_local_written_in_a_loop_is_arbitrary_in_it() {
        let loops = |store: &str| {
            left(&format!(
                "func.func @f(%i: i32, %n: i32, %c: i1) {{\n %s = memref.alloca() : memref<i32>\n %z = arith.constant 0 : i32\n memref.store %z, %s[] : memref<i32>\n cf.br ^head\n^head:\n \
                 %v = memref.load %s[] : memref<i32>\n %ten = arith.constant 10 : i32\n %d = arith.cmpi ult, %v, %ten : i32\n cf.assert %d, \"x\"\n{store} cf.cond_br %c, ^head, ^out\n^out:\n func.return\n}}"
            ))
        };
        assert_eq!(loops(""), 0);
        assert_eq!(loops(" memref.store %i, %s[] : memref<i32>\n"), 1);
    }

    /// An address or a field written twice is one value, so what is checked of the first read is known of the second.
    #[test]
    fn the_same_address_or_field_read_again_is_the_same_value() {
        // two reads through `first` and `second`, with `between` in between: the checks left of the two
        let twice = |first: &str, between: &str, second: &str| {
            left(&format!(
                "func.func @f(%p: !llvm.ptr, %m: memref<4xi32>, %s: !llvm.struct<(i32, i32)>, %i: i32, %j: i32, %x: index, %y: index) {{\n {first}\n %c = arith.cmpi ult, %i, %a : i32\n \
                 cf.assert %c, \"x\"\n {between}\n {second}\n %d = arith.cmpi ult, %i, %b : i32\n cf.assert %d, \"y\"\n func.return\n}}"
            ))
        };
        let gep = |out: &str, at: &str| format!("%g{out} = llvm.getelementptr %p[{at}] : (!llvm.ptr, i32) -> !llvm.ptr, i32\n %{out} = llvm.load %g{out} : !llvm.ptr -> i32");
        let element = |out: &str, at: &str| format!("%{out} = memref.load %m[{at}] : memref<4xi32>");
        let part = |out: &str, at: u32| format!("%{out} = llvm.extractvalue %s[{at}] : !llvm.struct<(i32, i32)>");
        assert_eq!(twice(&gep("a", "%j"), "", &gep("b", "%j")), 1);
        assert_eq!(twice(&gep("a", "%j"), "", &gep("b", "%i")), 2);
        assert_eq!(twice(&gep("a", "%j"), "llvm.store %j, %p : i32, !llvm.ptr", &gep("b", "%j")), 2);
        assert_eq!(twice(&element("a", "%x"), "", &element("b", "%x")), 1);
        assert_eq!(twice(&element("a", "%x"), "", &element("b", "%y")), 2);
        // and at an index converted again
        let at = |out: &str, from: &str| format!("%k{out} = arith.index_castui {from} : i32 to index\n %{out} = memref.load %m[%k{out}] : memref<4xi32>");
        assert_eq!(twice(&at("a", "%j"), "", &at("b", "%j")), 1);
        assert_eq!(twice(&at("a", "%j"), "", &at("b", "%i")), 2);
        assert_eq!(twice(&element("a", "%x"), "memref.store %j, %m[%y] : memref<4xi32>", &element("b", "%x")), 2);
        assert_eq!(twice(&part("a", 0), "", &part("b", 0)), 1);
        assert_eq!(twice(&part("a", 0), "", &part("b", 1)), 2);
        // (a value does not change, whatever is written)
        assert_eq!(twice(&part("a", 0), "llvm.store %j, %p : i32, !llvm.ptr", &part("b", 0)), 1);
    }

    #[test]
    fn a_load_is_the_same_only_until_something_is_written() {
        let loads = |between: &str| {
            left(&format!(
                "func.func @f(%p: !llvm.ptr, %q: !llvm.ptr, %i: i32) {{\n %a = llvm.load %p : !llvm.ptr -> i32\n %c = arith.cmpi ult, %i, %a : i32\n cf.assert %c, \"x\"\n{between} \
                 %b = llvm.load %p : !llvm.ptr -> i32\n %d = arith.cmpi ult, %i, %b : i32\n cf.assert %d, \"y\"\n func.return\n}}"
            ))
        };
        assert_eq!(loads(""), 1);
        assert_eq!(loads(" llvm.store %i, %q : i32, !llvm.ptr\n"), 2);
    }

    /// The checks of `body` left, after `%a` and `%b` of 32 bits and `%c`.
    fn solved(body: &str) -> usize {
        left(&format!(
            "func.func @f(%a: i32, %b: i32, %c: i1) {{\n %zero = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n %seven = arith.constant 7 : i32\n{body}\n func.return\n}}"
        ))
    }

    /// What the ranges do not show and the solver does.
    #[test]
    fn what_the_ranges_leave_is_asked_of_the_solver() {
        for body in [
            " %x = arith.xori %a, %a : i32\n %d = arith.cmpi eq, %x, %zero : i32\n cf.assert %d, \"x\"",
            " %m = arith.andi %a, %seven : i32\n %x = arith.ori %m, %one : i32\n %d = arith.cmpi ne, %x, %zero : i32\n cf.assert %d, \"x\"",
            // `a - b + b` is `a`
            " %s = arith.subi %a, %b : i32\n %t = arith.addi %s, %b : i32\n %d = arith.cmpi eq, %t, %a : i32\n cf.assert %d, \"x\"",
            // on the way a branch says `a < b`, `b - a` is not zero
            " %l = arith.cmpi ult, %a, %b : i32\n cf.cond_br %l, ^in, ^out\n^in:\n %s = arith.subi %b, %a : i32\n %d = arith.cmpi ne, %s, %zero : i32\n cf.assert %d, \"x\"\n cf.br ^out\n^out:",
            // either way in, what arrives is odd
            " cf.cond_br %c, ^l, ^r\n^l:\n %p = arith.ori %a, %one : i32\n cf.br ^m(%p : i32)\n^r:\n %q = arith.ori %b, %one : i32\n cf.br ^m(%q : i32)\n^m(%v: i32):\n %y = arith.andi %v, %one : i32\n %d = arith.cmpi eq, %y, %one : i32\n cf.assert %d, \"x\"",
        ] {
            assert_eq!(solved(body), 0, "{body}");
        }
    }

    #[test]
    fn what_can_fail_stays_with_the_solver_too() {
        for body in [
            // wraps at the largest number
            " %n = arith.addi %a, %one : i32\n %d = arith.cmpi ugt, %n, %a : i32\n cf.assert %d, \"x\"",
            // false on one way in
            " cf.cond_br %c, ^l, ^r\n^l:\n cf.br ^m(%one : i32)\n^r:\n cf.br ^m(%zero : i32)\n^m(%v: i32):\n %d = arith.cmpi ne, %v, %zero : i32\n cf.assert %d, \"x\"",
            // nothing says a shift by the width gives zero
            " %w = arith.constant 40 : i32\n %s = arith.shli %a, %w : i32\n %d = arith.cmpi eq, %s, %zero : i32\n cf.assert %d, \"x\"",
            // what a branch says does not hold past where the ways meet
            " %l = arith.cmpi ult, %a, %b : i32\n cf.cond_br %l, ^in, ^out\n^in:\n cf.br ^out\n^out:\n %d = arith.cmpi ne, %a, %b : i32\n cf.assert %d, \"x\"",
        ] {
            assert_eq!(solved(body), 1, "{body}");
        }
    }

    /// The condition of a branch may be one the solver leaves out; the way it guards is then not taken for every input.
    #[test]
    fn a_way_whose_condition_is_left_out_is_not_the_only_one() {
        let joined = "func.func @f(%a: i32) {\n %two = arith.constant 2 : i32\n %z = arith.constant 0 : i32\n %one = arith.constant 1 : i32\n \
             %r = arith.remui %a, %two : i32\n %even = arith.cmpi eq, %r, %z : i32\n %big = arith.cmpi ugt, %a, %one : i32\n \
             %t = arith.constant true\n cf.cond_br %even, ^join(%t : i1), ^odd\n^odd:\n cf.br ^join(%big : i1)\n^join(%o: i1):\n \
             cf.assert %o, \"x\"\n func.return\n}";
        assert_eq!(left(joined), 1);
    }

    /// On a path nothing takes the facts contradict each other, and a value's lower bound can be above its upper one.
    #[test]
    fn bounds_that_cross_on_a_path_never_taken_are_no_trouble() {
        for (low, high, op) in [(1, 0, "remui"), (200, 5, "shrui")] {
            let source = format!(
                "func.func @f(%a: i32, %x: i32) {{\n %low = arith.constant {low} : i32\n %high = arith.constant {high} : i32\n %c = arith.cmpi ule, %x, %high : i32\n \
                 cf.cond_br %c, ^in, ^out\n^in:\n %d = arith.cmpi ule, %low, %x : i32\n cf.cond_br %d, ^never, ^out\n^never:\n %r = arith.{op} %a, %x : i32\n \
                 %e = arith.cmpi ule, %r, %a : i32\n cf.assert %e, \"x\"\n cf.br ^out\n^out:\n func.return\n}}"
            );
            left(&source);
        }
    }

    #[test]
    fn trap_mode_keeps_the_check_and_says_so() {
        let twice = "func.func @f(%i: i32, %n: i32) {\n %c = arith.cmpi ult, %i, %n : i32\n cf.assert %c, \"x\"\n cf.assert %c, \"y\"\n func.return\n}";
        let text = after("check-elim-trap", twice);
        assert_eq!(text.matches("cf.assert").count(), 2, "{text}");
        assert!(text.contains("\"x\"") && text.contains("\"the prover was wrong here: y\""), "{text}");
    }
}
