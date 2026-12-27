//! `inline`: a call to a function becomes the function's body.
//!
//! ```text
//! func.func @f(%a: i32) -> i32 attributes {inline} { … func.return %v : i32 }
//!
//! ^b:  …  %r = func.call @f(%x) : (i32) -> i32   …          ^b:  …  cf.br ^f_entry
//!                                                =>         ^f_entry: …  cf.br ^cont(%v)
//!                                                            ^cont(%r: i32):  …
//! ```
//!
//! Which calls: those to a function marked `alwaysinline` or `inline` always (LLVM's `alwaysinline`:
//! no heuristic is asked), those to one marked `noinline` never, and for the rest the cost model of LLVM's inliner:
//!
//! - each op of the callee costs 5 (`InstrCost`); constants, an unconditional branch, a return and the
//!   casts between a `memref` and its descriptor are free; a call costs 25 (`CallPenalty`) and 5 for
//!   each argument;
//! - the callee is inlined when its cost, less the bonuses, is under the threshold: 225, or 325 for
//!   a function marked `inlinehint`, or 50 or 5 when the function the call is in is `optsize` or
//!   `minsize`;
//! - a private function called from one place gets `LastCallToStaticBonus` (15000): the callee is
//!   dead once it is inlined, so the code does not grow; each constant argument gets a bonus of 10, for
//!   the folding it allows.
//!
//! A generic function and one with no body are never inlined. A function that
//! holds a call to another inlinable function is inlined into after that one (in a later round), so
//! a function that calls itself, or two that call each other, are never inlined and the pass ends. A
//! call inside a structured op (`scf.for`) is left until the structure is lowered: a block is split
//! only in the body of a function.
//!
//! The block the call is in is split at the call; the callee's blocks are copied between the two
//! halves, with the call's operands where the parameters were; each `func.return` becomes a branch
//! to the second half, which takes the call's results as block arguments. The callee stays (it may
//! have callers that do not inline, or be called from outside).
//!
//! This is what lets `sroa` see a `memref` descriptor that was passed to a function: it is not
//! passed once the function is part of the caller.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, ValueId},
        module::Module,
        types::{Bindings, Type},
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassResult, Place},
    passes::specialize::copy_detached,
    rewrite::Matchers,
};

/// Rounds of inlining: each inlines into the functions that were leaves in the one before.
const MAX_ROUNDS: usize = 8;

/// LLVM's numbers (`InlineConstants`, and `-inline-threshold` at `-O2`).
const INSTR_COST: i64 = 5;
const CALL_PENALTY: i64 = 25;
const LAST_CALL_TO_STATIC_BONUS: i64 = 15_000;
const CONSTANT_ARG_BONUS: i64 = 10;
/// Bonus when EVERY argument of a pure call is a compile-time constant (enables comptime folding!).
const ALL_CONST_PURE_BONUS: i64 = 600;
const HOT_LOOP_BONUS: i64 = 150;
/// Bonus when a call passes a known closure/function pointer (enables indirect-call elimination
/// and inlining of higher-order wrappers such as `vstack`/`hstack`/`map`/`withArena`).
const CLOSURE_ARG_BONUS: i64 = 450;
/// Penalty against inlining `@cold` helpers into non-cold callers.
const COLD_CALLEE_PENALTY: i64 = 500;
const HINT_THRESHOLD: i64 = 325;
const OPTSIZE_THRESHOLD: i64 = 50;
const MINSIZE_THRESHOLD: i64 = 5;

#[derive(Clone, Copy)]
pub struct InlinePass {
    /// A callee is inlined when its cost, less the bonuses, is under this.
    pub threshold: i64,
}

impl Default for InlinePass {
    fn default() -> Self {
        InlinePass { threshold: 225 }
    }
}

impl Pass for InlinePass {
    fn name(&self) -> &'static str {
        "inline"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let mut inlined = 0u64;
        for _ in 0..MAX_ROUNDS {
            let calls = find_calls(cx.module(), ctx, target, self.threshold);
            if calls.is_empty() {
                break;
            }
            let mut ed = cx.edit()?;
            let mut any = false;
            for (call, callee) in calls {
                if ed.module().ops.contains(call)
                    && inline_call(&mut ed, ctx, call, callee).is_some()
                {
                    any = true;
                    inlined += 1;
                }
            }
            if !any {
                break;
            }
        }
        cx.stat("inlined", inlined);
        Ok(())
    }
}

/// The calls to inline, with the function each calls.
fn find_calls(module: &Module, ctx: &Context, target: OpId, threshold: i64) -> Vec<(OpId, OpId)> {
    let (func, call) = (
        module.intern_string("func.func"),
        module.intern_string("func.call"),
    );
    // most programs have nothing to inline: one look at the arena
    if !module.ops.iter().any(|(_, op)| op.name == call) {
        return Vec::new();
    }
    let generics = module.keys.generics;
    let (force, force_always, never) = (
        module.attr_key("inline"),
        module.attr_key("alwaysinline"),
        module.attr_key("noinline"),
    );
    // the functions that may be inlined: a body, not marked `noinline`
    // (generic callees are only inlined into generic callers with identical type parameter bindings)
    let mut eligible: AHashMap<IdentifierId, OpId> = AHashMap::new();
    for (id, op) in module.ops.iter() {
        if op.name != func
            || !op.sym_name.is_valid()
            || op.regions.len() != 1
            // a copy left behind by an earlier inlining has no parent and no blocks
            || !op.parent.is_valid()
            || module.region(op.regions[0]).blocks.is_empty()
            || has_key(module, ctx, id, never)
        {
            continue;
        }
        eligible.insert(op.sym_name, id);
    }
    if eligible.is_empty() {
        return Vec::new();
    }
    // Exclude directly or mutually recursive functions from `eligible` before computing
    // bottom-up leaf candidates; otherwise a recursive callee permanently prevents any
    // non-recursive wrapper calling it from ever being selected for inlining.
    let mut edges: AHashMap<IdentifierId, Vec<IdentifierId>> = AHashMap::with_capacity(eligible.len());
    for (&name, &id) in &eligible {
        let mut callees = Vec::new();
        for o in ops_under(module, id) {
            if module.op(o).name == call
                && let Some(c) = callee_of(module, ctx, o)
                && eligible.contains_key(&c)
            {
                callees.push(c);
            }
        }
        edges.insert(name, callees);
    }
    // O(V + E) Tarjan SCC to find all directly or mutually recursive functions.
    let mut recursive: ahash::AHashSet<IdentifierId> = ahash::AHashSet::new();
    {
        struct Tarjan<'a> {
            edges: &'a AHashMap<IdentifierId, Vec<IdentifierId>>,
            next_idx: u32,
            index: AHashMap<IdentifierId, u32>,
            lowlink: AHashMap<IdentifierId, u32>,
            on_stack: ahash::AHashSet<IdentifierId>,
            stack: Vec<IdentifierId>,
            recursive: &'a mut ahash::AHashSet<IdentifierId>,
        }
        impl Tarjan<'_> {
            fn dfs(&mut self, v: IdentifierId) {
                let idx = self.next_idx;
                self.next_idx += 1;
                self.index.insert(v, idx);
                self.lowlink.insert(v, idx);
                self.stack.push(v);
                self.on_stack.insert(v);

                if let Some(nexts) = self.edges.get(&v) {
                    for &w in nexts {
                        if !self.index.contains_key(&w) {
                            self.dfs(w);
                            let lw = self.lowlink[&w];
                            let lv = self.lowlink.get_mut(&v).unwrap();
                            if lw < *lv {
                                *lv = lw;
                            }
                        } else if self.on_stack.contains(&w) {
                            let iw = self.index[&w];
                            let lv = self.lowlink.get_mut(&v).unwrap();
                            if iw < *lv {
                                *lv = iw;
                            }
                        }
                    }
                }

                if self.lowlink[&v] == self.index[&v] {
                    let mut scc = Vec::new();
                    while let Some(w) = self.stack.pop() {
                        self.on_stack.remove(&w);
                        scc.push(w);
                        if w == v {
                            break;
                        }
                    }
                    let is_cycle = scc.len() > 1
                        || self.edges.get(&v).is_some_and(|ns| ns.contains(&v));
                    if is_cycle {
                        self.recursive.extend(scc);
                    }
                }
            }
        }
        let mut t = Tarjan {
            edges: &edges,
            next_idx: 0,
            index: AHashMap::with_capacity(eligible.len()),
            lowlink: AHashMap::with_capacity(eligible.len()),
            on_stack: ahash::AHashSet::with_capacity(eligible.len()),
            stack: Vec::with_capacity(eligible.len()),
            recursive: &mut recursive,
        };
        for &start in eligible.keys() {
            if !t.index.contains_key(&start) {
                t.dfs(start);
            }
        }
    }
    if !recursive.is_empty() {
        eligible.retain(|name, _| !recursive.contains(name));
    }
    if eligible.is_empty() {
        return Vec::new();
    }
    // Bottom-up first: try leaf eligible functions (those calling no other eligible functions)
    // so callees are inlined into callers before callers are inlined further up. If no leaf
    // call passes `worth_it`, fall back to all non-recursive eligible functions so a declined
    // callee never blocks `@inline` or closure-receiving callers from inlining.
    let leaves: AHashMap<IdentifierId, OpId> = eligible
        .iter()
        .filter(|&(name, _)| {
            edges
                .get(name)
                .is_none_or(|cs| cs.iter().all(|c| !eligible.contains_key(c)))
        })
        .map(|(&name, &id)| (name, id))
        .collect();
    // how many calls name each function, for the last-call bonus
    let mut calls_to: AHashMap<OpId, usize> = AHashMap::new();
    for (id, op) in module.ops.iter() {
        if op.name == call {
            if let Some(&f) = callee_of(module, ctx, id)
                .and_then(|n| eligible.get(&n))
                .as_ref()
            {
                *calls_to.entry(*f).or_default() += 1;
            }
        }
    }
    let cold_key = module.attr_key("cold");
    let cold_fns: AHashSet<IdentifierId> = module
        .ops
        .iter()
        .filter_map(|(id, op)| {
            (op.name == func && op.sym_name.is_valid() && has_key(module, ctx, id, cold_key))
                .then_some(op.sym_name)
        })
        .collect();
    let pick_from = |pool: &AHashMap<IdentifierId, OpId>| -> Vec<(OpId, OpId)> {
        let mut costs: AHashMap<OpId, i64> = AHashMap::new();
        let mut cfg_loop_blocks: AHashMap<OpId, ahash::AHashSet<BlockId>> = AHashMap::new();
        ops_under(module, target)
            .into_iter()
            .filter(|&o| module.op(o).name == call)
            .filter_map(|o| {
                let callee =
                    callee_of(module, ctx, o).and_then(|name| pool.get(&name).copied())?;
                let (owner, structured_loop) = enclosing_func(module, o)?;
                if owner == callee {
                    return None;
                }
                // A generic callee can only be inlined into a generic caller when the call binds
                // every generic parameter to the caller's own parameter at the same position
                // (`bindings[i] == !gen.t<i>`) and the signature types match verbatim.
                if has_key(module, ctx, callee, generics) {
                    if !has_key(module, ctx, owner, generics) {
                        return None;
                    }
                    let Some(AttrValue::List(callee_params, _)) = m_attr(module, ctx, callee, "generics") else {
                        return None;
                    };
                    let Some(AttrValue::List(owner_params, _)) = m_attr(module, ctx, owner, "generics") else {
                        return None;
                    };
                    if callee_params.len() > owner_params.len() {
                        return None;
                    }
                    // (a call that names what drops its values keeps them: an inlined `gen.drop` would take the caller's)
                    if m_attr(module, ctx, o, crate::parser::dialects::generic::DROPS).is_some() {
                        return None;
                    }
                    if let Some(AttrValue::List(binds, _)) = m_attr(module, ctx, o, "bindings") {
                        let identity = binds.len() == callee_params.len()
                            && binds.iter().enumerate().all(|(i, b)| {
                                matches!(
                                    b,
                                    AttrValue::Type(ty, _)
                                        if matches!(
                                            ctx.get_type(ty.base()),
                                            Some(Type::Generic(v)) if !v.is_value() && v.index == i as u32
                                        )
                                )
                            });
                        if !identity {
                            return None;
                        }
                    }
                }
                // the call must agree with the function it names
                let Some(AttrValue::Type(ty, _)) = m_attr(module, ctx, callee, "function_type") else {
                    return None;
                };
                let Some(Type::Func(sig)) = ctx.get_type(ty.base()) else {
                    return None;
                };
                let data = module.op(o);
                let same = data.operands.len() == sig.inputs.len()
                    && data.results.len() == sig.outputs.len()
                    && data
                        .operands
                        .iter()
                        .zip(&sig.inputs)
                        .all(|(u, t)| module.value(u.value).ty == *t)
                    && data
                        .results
                        .iter()
                        .zip(&sig.outputs)
                        .all(|((v, _), t)| module.value(*v).ty == *t);
                if !same {
                    return None;
                }
                let in_loop = structured_loop || {
                    let block = module.op(o).parent;
                    let region = module.block(block).parent;
                    if module.region(region).parent == owner {
                        cfg_loop_blocks
                            .entry(owner)
                            .or_insert_with(|| find_cfg_loop_blocks(module, owner))
                            .contains(&block)
                    } else {
                        false
                    }
                };
                let wanted = has_key(module, ctx, callee, force)
                    || has_key(module, ctx, callee, force_always)
                    || worth_it(
                        module,
                        ctx,
                        o,
                        callee,
                        owner,
                        threshold,
                        calls_to.get(&callee).copied().unwrap_or(0),
                        in_loop,
                        &cold_fns,
                        &mut costs,
                    );
                wanted.then_some((o, callee))
            })
            .collect()
    };
    let chosen = pick_from(&leaves);
    if !chosen.is_empty() || leaves.len() == eligible.len() {
        return chosen;
    }
    pick_from(&eligible)
}

/// Walks upward from `op` to its enclosing `func.func`, returning `(func_op, inside_structured_loop)`.
/// Only allows standard CFG and structured SCF/affine control-flow regions.
fn enclosing_func(module: &Module, op: OpId) -> Option<(OpId, bool)> {
    let mut cur = op;
    let mut in_loop = false;
    loop {
        let block = module.op(cur).parent;
        if !block.is_valid() {
            return None;
        }
        let region = module.block(block).parent;
        if !region.is_valid() {
            return None;
        }
        let owner = module.region(region).parent;
        if !owner.is_valid() {
            return None;
        }
        match module.get_string(module.op(owner).name) {
            "func.func" => return Some((owner, in_loop)),
            "scf.for" | "affine.for" | "scf.while" | "scf.parallel" | "scf.forall" => {
                in_loop = true;
                cur = owner;
            }
            "scf.if" | "scf.execute_region" | "scf.index_switch" => {
                cur = owner;
            }
            _ => return None,
        }
    }
}

/// Blocks inside `func`'s CFG region that lie on a directed cycle (CFG loop).
fn find_cfg_loop_blocks(module: &Module, func: OpId) -> ahash::AHashSet<BlockId> {
    let mut result = ahash::AHashSet::new();
    let Some(&region) = module.op(func).regions.first() else {
        return result;
    };
    let blocks = &module.region(region).blocks;
    if blocks.len() <= 1 {
        if let Some(&b) = blocks.first() {
            let tail = module.block_tail(b);
            if tail.is_valid() && module.op(tail).successors.iter().any(|s| s.block == b) {
                result.insert(b);
            }
        }
        return result;
    }
    let mut seen = ahash::AHashSet::new();
    let mut stack = Vec::new();
    for &start in blocks {
        seen.clear();
        stack.clear();
        let tail = module.block_tail(start);
        if !tail.is_valid() {
            continue;
        }
        for s in &module.op(tail).successors {
            if seen.insert(s.block) {
                stack.push(s.block);
            }
        }
        while let Some(b) = stack.pop() {
            if b == start {
                result.insert(start);
                break;
            }
            let t = module.block_tail(b);
            if t.is_valid() {
                for s in &module.op(t).successors {
                    if seen.insert(s.block) {
                        stack.push(s.block);
                    }
                }
            }
        }
    }
    result
}

/// What inlining the body of `callee` costs: the ops in it.
/// Ops in cold trap blocks (ending in `cf.panic` / `llvm.unreachable`) and range assumptions
/// contribute 0 cost so panic formatting never prevents small helpers from inlining.
fn cost_of(module: &Module, ctx: &Context, callee: OpId, cold_fns: &AHashSet<IdentifierId>) -> i64 {
    let call = module.intern_string("func.call");
    let mut cold_blocks: AHashSet<BlockId> = AHashSet::new();
    for reg in &module.op(callee).regions {
        for &blk in &module.region(*reg).blocks {
            let tail = module.block_tail(blk);
            if tail.is_valid()
                && matches!(module.get_string(module.op(tail).name), "cf.panic" | "llvm.unreachable")
            {
                cold_blocks.insert(blk);
            }
        }
    }
    ops_under(module, callee)
        .into_iter()
        .filter(|&o| o != callee)
        .map(|o| {
            let op = module.op(o);
            if op.parent.is_valid() && cold_blocks.contains(&op.parent) {
                return 0;
            }
            match module.get_string(op.name) {
                "arith.constant"
                | "ub.poison"
                | "builtin.unrealized_conversion_cast"
                | "func.return"
                | "cf.br"
                | "cf.panic"
                | "llvm.unreachable"
                | "arith.assume_range"
                | "llvm.intr.assume" => 0,
                _ if op.name == call => {
                    let is_cold_call = matches!(
                        m_attr(module, ctx, o, "callee"),
                        Some(AttrValue::SymbolRef(path, _))
                            if path.last().is_some_and(|s| cold_fns.contains(s))
                    );
                    if is_cold_call {
                        INSTR_COST
                    } else {
                        CALL_PENALTY + INSTR_COST * op.operands.len() as i64
                    }
                }
                _ => INSTR_COST,
            }
        })
        .sum()
}

/// LLVM's decision: the cost of the callee, less what inlining here saves, is under the threshold.
#[allow(clippy::too_many_arguments)]
fn worth_it(
    module: &Module,
    ctx: &Context,
    call: OpId,
    callee: OpId,
    caller: OpId,
    base: i64,
    call_sites: usize,
    in_loop: bool,
    cold_fns: &AHashSet<IdentifierId>,
    costs: &mut AHashMap<OpId, i64>,
) -> bool {
    let cost = *costs
        .entry(callee)
        .or_insert_with(|| cost_of(module, ctx, callee, cold_fns));
    let mut threshold = base;
    if has_key(module, ctx, callee, module.attr_key("inlinehint")) {
        threshold = threshold.max(HINT_THRESHOLD);
    }
    let size_constrained = has_key(module, ctx, caller, module.attr_key("minsize"))
        || has_key(module, ctx, caller, module.attr_key("optsize"));
    if has_key(module, ctx, caller, module.attr_key("minsize")) {
        threshold = threshold.min(MINSIZE_THRESHOLD);
    } else if has_key(module, ctx, caller, module.attr_key("optsize")) {
        threshold = threshold.min(OPTSIZE_THRESHOLD);
    }
    let m = Matchers::new(module, ctx);
    let mut bonus = 0;
    let is_cold_callee = has_key(module, ctx, callee, module.attr_key("cold"))
        && !has_key(module, ctx, caller, module.attr_key("cold"));
    let private = matches!(m_attr(module, ctx, callee, "sym_visibility"), Some(AttrValue::Str(s, _)) if module.get_string(*s) == "private");
    if private && call_sites == 1 && !is_cold_callee {
        bonus += LAST_CALL_TO_STATIC_BONUS;
    }
    if (in_loop || has_key(module, ctx, callee, module.attr_key("hot"))) && !size_constrained && !is_cold_callee {
        bonus += HOT_LOOP_BONUS;
    }
    let mut const_args = 0usize;
    let mut has_known_closure = false;
    let total_args = module.op(call).operands.len();
    for used in &module.op(call).operands {
        if m.defined_by(used.value, "arith.constant").is_some() {
            bonus += CONSTANT_ARG_BONUS;
            const_args += 1;
        } else if !has_known_closure && is_known_closure_arg(module, call, used.value) {
            has_known_closure = true;
        }
    }
    if has_known_closure && !size_constrained && !is_cold_callee {
        bonus += CLOSURE_ARG_BONUS;
    }
    // Auto-comptime promotion: a pure call with ALL constant arguments folds away after inlining!
    let is_pure_call = module.op(call).flags.contains(crate::parser::ir::flags::OpFlags::PURE)
        || has_key(module, ctx, callee, module.attr_key("pure"));
    if is_pure_call && total_args > 0 && const_args == total_args && !size_constrained {
        bonus += ALL_CONST_PURE_BONUS;
    }
    // Keep `@cold` helpers out of non-cold callers unless explicitly forced.
    if is_cold_callee {
        bonus -= COLD_CALLEE_PENALTY;
    }
    cost - bonus < threshold
}

fn m_attr<'a>(module: &Module, ctx: &'a Context, op: OpId, key: &str) -> Option<&'a AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(module.op(op).attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            ctx.get_attr(*v)
        }
        _ => None,
    }
}

fn has_key(
    module: &Module,
    ctx: &Context,
    op: OpId,
    key: dark_lang_common::value_store::StringLiteralId,
) -> bool {
    matches!(ctx.get_attr(module.op(op).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
}

fn is_func_const_value(module: &Module, v: ValueId) -> bool {
    let crate::parser::ir::value::ValueDef::OpResult { op } = module.value(v).def else {
        return false;
    };
    match module.get_string(module.op(op).name) {
        "func.constant" => true,
        "builtin.unrealized_conversion_cast" => module
            .op(op)
            .operands
            .first()
            .is_some_and(|u| is_func_const_value(module, u.value)),
        "struct.make" => module
            .op(op)
            .operands
            .first()
            .is_some_and(|u| is_func_const_value(module, u.value)),
        _ => false,
    }
}

/// True if `val` is a compile-time-known function/closure argument (a `func.constant`, a
/// `struct.make` closure fat pointer wrapping `func.constant`, or a stack `llvm.alloca`
/// storing such a closure right before `call` for `inout fn(...)`).
fn is_known_closure_arg(module: &Module, call: OpId, val: ValueId) -> bool {
    if is_func_const_value(module, val) {
        return true;
    }
    let crate::parser::ir::value::ValueDef::OpResult { op: def_op } = module.value(val).def else {
        return false;
    };
    if module.get_string(module.op(def_op).name) != "llvm.alloca" {
        return false;
    }
    // Walk backwards from `call` in the same block (up to 16 ops) for a store into `val`.
    let mut cur = module.op(call).prev;
    let mut steps = 0usize;
    while cur.is_valid() && steps < 16 {
        let data = module.op(cur);
        if module.get_string(data.name) == "llvm.store"
            && data.operands.len() == 2
            && data.operands[1].value == val
        {
            return is_func_const_value(module, data.operands[0].value);
        }
        cur = data.prev;
        steps += 1;
    }
    false
}

fn callee_of(module: &Module, ctx: &Context, call: OpId) -> Option<IdentifierId> {
    match m_attr(module, ctx, call, "callee")? {
        AttrValue::SymbolRef(path, _) if path.len() == 1 => path.last().copied(),
        _ => None,
    }
}

/// Gives each op of `copy` (and its results) the location `callsite(its own at the call's)`, as MIR
/// records the scope an op was inlined from. A call with no location leaves them as they were.
fn callsites(ed: &mut crate::parser::pass::Editor<'_>, copy: OpId, call: OpId) {
    use crate::parser::ir::loc::{Loc, LocId};
    let caller = ed.module().op(call).loc;
    if !caller.is_valid() {
        return;
    }
    let (module, _, _) = ed.parts();
    let mut made: AHashMap<LocId, LocId> = AHashMap::new();
    let mut wrap = |module: &mut Module, own: LocId| -> LocId {
        if !own.is_valid() {
            return caller;
        }
        *made.entry(own).or_insert_with(|| {
            let id = module.add_location(Loc::Callsite {
                callee: own,
                caller,
            });
            // the locations are shared with shards that read them: nothing is made then
            if id.is_valid() { id } else { own }
        })
    };
    for op in ops_under(module, copy) {
        let own = module.op(op).loc;
        let at = wrap(module, own);
        module.op_mut(op).loc = at;
        let results: Vec<ValueId> = module.op(op).results.iter().map(|(v, _)| *v).collect();
        for v in results {
            let own = module.value(v).loc;
            let at = wrap(module, own);
            module.value_mut(v).loc = at;
        }
    }
}

/// Renumbers the names passes made (`r<n>`, `a<n>`, see [`rename_values`]) in the order they are printed. `n` there is the
/// value's slot, which differs with how threads shared the work, so a dump of the same program would differ from run to run.
pub fn number_made_names(module: &mut Module) {
    fn made(name: &str) -> Option<char> {
        let mut chars = name.chars();
        let letter = chars.next().filter(|c| matches!(c, 'r' | 'a'))?;
        let digits = chars.as_str();
        (!digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(letter)
    }
    let mut values: Vec<ValueId> = Vec::new();
    let top: Vec<OpId> = module.block_ops(module.module_block()).collect();
    for root in top {
        for op in std::iter::once(root).chain(ops_under(module, root)) {
            values.extend(module.op(op).results.iter().map(|(v, _)| *v));
            for region in module.op(op).regions.iter() {
                for &b in module.region(*region).blocks.iter() {
                    values.extend(module.block(b).args.iter().copied());
                }
            }
        }
    }
    let mut next = 0usize;
    for v in values {
        let name = module.value(v).name;
        if !name.is_valid() {
            continue;
        }
        let Some(letter) = made(module.get_ident(name)) else { continue };
        let ident = module.intern_ident(&format!("{letter}{next}"));
        module.value_mut(v).name = ident;
        next += 1;
    }
}

/// Gives the values of the copy `root` (its own blocks' arguments too) new names (`r<n>` for a result, `a<n>` for an
/// argument, `n` the value's own slot), so that the function it goes into does not name two values alike.
pub(super) fn rename_values(ed: &mut crate::parser::pass::Editor<'_>, root: OpId) {
    use dark_lang_adt::arena::ArenaKey;
    let (module, _, _) = ed.parts();
    let mut names: Vec<(ValueId, String)> = Vec::new();
    for op in std::iter::once(root).chain(ops_under(module, root)) {
        for (r, _) in module.op(op).results.iter() {
            names.push((*r, format!("r{}", r.index())));
        }
        for region in module.op(op).regions.iter() {
            for &b in module.region(*region).blocks.iter() {
                for a in module.block(b).args.iter() {
                    names.push((*a, format!("a{}", a.index())));
                }
            }
        }
    }
    for (v, name) in names {
        let ident = module.intern_ident(&name);
        module.value_mut(v).name = ident;
    }
}

/// Replaces `call` by a copy of the body of `callee`.
pub(crate) fn inline_call(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    call: OpId,
    callee: OpId,
) -> Option<()> {
    let copy = {
        let (module, uses, _) = ed.parts();
        let copy = copy_detached(module, ctx, callee, &Bindings::default())?;
        uses.add_tree(module, copy);
        copy
    };
    // what the copy does, it does for the call: a message about it says so
    callsites(ed, copy, call);
    // the callee's names are the caller's too now: a function names each value once
    rename_values(ed, copy);
    let region = ed.module().op(copy).regions[0];
    let entry = *ed.module().region(region).blocks.first()?;
    let arguments: Vec<ValueId> = ed
        .module()
        .op(call)
        .operands
        .iter()
        .map(|u| u.value)
        .collect();
    let params: Vec<ValueId> = ed.module().block(entry).args.to_vec();
    if params.len() != arguments.len() {
        return None;
    }
    // the parameters are what the call was given
    for (&param, &value) in params.iter().zip(&arguments) {
        ed.replace_all_uses(param, value);
    }
    for _ in 0..params.len() {
        ed.remove_block_arg(entry, 0, &[]);
    }

    // Hoist static entry-block stack allocas (`llvm.alloca` with constant count and 0-operand
    // `memref.alloca`) to the enclosing caller `func.func` entry block so inlining into loops
    // never grows the stack per iteration and `sroa`/`mem2reg` can promote them.
    {
        let mut cur_blk = ed.module().op(call).parent;
        let mut caller_entry: Option<BlockId> = None;
        while cur_blk.is_valid() {
            let reg = ed.module().block(cur_blk).parent;
            if !reg.is_valid() {
                break;
            }
            let owner = ed.module().region(reg).parent;
            if !owner.is_valid() {
                break;
            }
            if ed.module().get_string(ed.module().op(owner).name) == "func.func" {
                caller_entry = ed.module().region(reg).blocks.first().copied();
                break;
            }
            cur_blk = ed.module().op(owner).parent;
        }
        if let Some(c_entry) = caller_entry {
            let entry_ops: Vec<OpId> = ed.module().block_ops(entry).collect();
            let mut to_hoist: Vec<(Option<OpId>, OpId)> = Vec::new();
            for op in entry_ops {
                let d = ed.module().op(op);
                let name = ed.module().get_string(d.name);
                if name == "memref.alloca" && d.operands.is_empty() {
                    to_hoist.push((None, op));
                } else if name == "llvm.alloca" && d.operands.len() == 1 {
                    let cnt = d.operands[0].value;
                    if let crate::parser::ir::value::ValueDef::OpResult { op: cnt_op } =
                        ed.module().value(cnt).def
                    {
                        let cnt_name = ed.module().get_string(ed.module().op(cnt_op).name);
                        if matches!(cnt_name, "arith.constant" | "llvm.mlir.constant") {
                            let need_cnt = (ed.module().op(cnt_op).parent == entry).then_some(cnt_op);
                            to_hoist.push((need_cnt, op));
                        }
                    }
                }
            }
            if !to_hoist.is_empty() {
                let anchor = ed.module().block(c_entry).head;
                if anchor.is_valid() {
                    let mut hoisted_consts: AHashSet<OpId> = AHashSet::new();
                    for (cnt_opt, alloca_op) in to_hoist {
                        if let Some(cnt_op) = cnt_opt
                            && hoisted_consts.insert(cnt_op)
                        {
                            ed.move_before(cnt_op, anchor);
                        }
                        ed.move_before(alloca_op, anchor);
                    }
                }
            }
        }
    }

    // Choose CFG-splitting vs structured-region inlining based on the immediate parent region.
    let first = ed.module().op(call).parent;
    let first_region = ed.module().block(first).parent;
    let immediate_owner = ed.module().region(first_region).parent;
    let can_split_cfg = matches!(
        ed.module().get_string(ed.module().op(immediate_owner).name),
        "func.func" | "scf.execute_region"
    );

    if !can_split_cfg {
        // Inside a single-block structured region (`scf.for`, `scf.if`, `scf.while`, `affine.for`):
        // - Single-block callee ending in `func.return`: splice ops flat before `call`.
        // - Multi-block callee: wrap in `scf.execute_region` with `func.return` -> `scf.yield`.
        let callee_blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
        let results: Vec<(ValueId, crate::parser::ir::ids::TypeId)> = ed
            .module()
            .op(call)
            .results
            .iter()
            .map(|(v, _)| (*v, ed.module().value(*v).ty))
            .collect();
        if callee_blocks.len() == 1 {
            let tail = ed.module().block_tail(entry);
            if tail.is_valid() && ed.module().get_string(ed.module().op(tail).name) == "func.return"
            {
                let ops: Vec<OpId> = ed.module().block_ops(entry).collect();
                let ret_vals: Vec<ValueId> = ed
                    .module()
                    .op(tail)
                    .operands
                    .iter()
                    .map(|u| u.value)
                    .collect();
                if ret_vals.len() != results.len() {
                    ed.erase_op(copy);
                    return None;
                }
                for op in ops {
                    if op != tail {
                        ed.move_before(op, call);
                    }
                }
                for ((old_res, _), new_val) in results.iter().zip(ret_vals) {
                    ed.replace_all_uses(*old_res, new_val);
                }
                ed.erase_op(tail);
                ed.erase_op(call);
                ed.erase_op(copy);
                return Some(());
            }
        }
        // Multi-block callee inside structured op -> `scf.execute_region`
        let res_tys: Vec<crate::parser::ir::ids::TypeId> =
            results.iter().map(|(_, t)| *t).collect();
        let exec_op = ed.create_op_at(
            ctx,
            Place::Before(call),
            "scf.execute_region",
            &[],
            &res_tys,
            &[],
            &[],
        );
        let exec_results: Vec<ValueId> = ed
            .module()
            .op(exec_op)
            .results
            .iter()
            .map(|&(v, _)| v)
            .collect();
        {
            let (module, _, _) = ed.parts();
            module.region_mut(region).kind = crate::parser::ir::op::RegionKind::SsaCfg;
            module.region_mut(region).params.clear();
            module.region_mut(region).parent = exec_op;
            module.op_mut(exec_op).regions.push(region);
            module.op_mut(copy).regions.clear();
        }
        for block in callee_blocks {
            let tail = ed.module().block_tail(block);
            if !tail.is_valid()
                || ed.module().get_string(ed.module().op(tail).name) != "func.return"
            {
                continue;
            }
            let values: Vec<ValueId> = ed
                .module()
                .op(tail)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            ed.create_op_at(
                ctx,
                Place::Before(tail),
                "scf.yield",
                &values,
                &[],
                &[],
                &[],
            );
            ed.erase_op(tail);
        }
        for ((old_res, _), new_res) in results.iter().zip(exec_results) {
            ed.replace_all_uses(*old_res, new_res);
        }
        ed.erase_op(call);
        ed.erase_op(copy);
        return Some(());
    }

    // the call opens the second half, which takes its results
    let cont = ed.split_block(call);
    let results: Vec<(ValueId, crate::parser::ir::ids::TypeId)> = ed
        .module()
        .op(call)
        .results
        .iter()
        .map(|(v, _)| (*v, ed.module().value(*v).ty))
        .collect();
    for (value, ty) in results {
        let arg = ed.add_block_arg(cont, ty);
        ed.replace_all_uses(value, arg);
    }
    ed.erase_op(call);

    let first_moved = ed.inline_region_after(region, first)?;
    ed.create_op_at(
        ctx,
        Place::End(first),
        "cf.br",
        &[],
        &[],
        &[],
        &[(first_moved, &[])],
    );

    // every return goes on to the second half
    let moved: Vec<BlockId> = {
        let blocks = &ed.module().region(ed.module().block(first).parent).blocks;
        let start = blocks.iter().position(|&b| b == first)? + 1;
        let end = blocks.iter().position(|&b| b == cont)?;
        blocks[start..end].to_vec()
    };
    for block in moved {
        let tail = ed.module().block_tail(block);
        if !tail.is_valid() || ed.module().get_string(ed.module().op(tail).name) != "func.return" {
            continue;
        }
        let values: Vec<ValueId> = ed
            .module()
            .op(tail)
            .operands
            .iter()
            .map(|u| u.value)
            .collect();
        ed.create_op_at(
            ctx,
            Place::Before(tail),
            "cf.br",
            &[],
            &[],
            &[],
            &[(cont, &values)],
        );
        ed.erase_op(tail);
    }
    // what is left of the copy is an empty shell
    ed.erase_op(copy);
    let _ = <ValueId as Default>::default().is_valid();
    Some(())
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

    fn after(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const CHECKED: &str = "inline, verify-structure, verify-types";

    #[test]
    fn a_call_becomes_the_body() {
        let src = "func.func @inc(%x: i32) -> i32 attributes {inline} {\n %one = arith.constant 1 : i32\n %r = arith.addi %x, %one : i32\n func.return %r : i32\n}\n\
            func.func @main(%a: i32) -> i32 {\n %b = func.call @inc(%a) : (i32) -> i32\n %c = arith.muli %b, %b : i32\n func.return %c : i32\n}";
        let text = after(src, CHECKED);
        let main = &text[text.find("@main").unwrap()..];
        assert!(!main.contains("func.call"), "{text}");
        assert!(main.contains("arith.addi %a"), "{text}");
        // the callee is still there for its other callers
        assert!(text.contains("func.func @inc"), "{text}");
    }

    #[test]
    fn a_callee_with_several_returns_joins_in_the_second_half() {
        let src = "func.func @pick(%c: i1, %x: i32, %y: i32) -> i32 attributes {inline} {\n cf.cond_br %c, ^a, ^b\n^a:\n func.return %x : i32\n^b:\n func.return %y : i32\n}\n\
            func.func @main(%c: i1, %p: i32, %q: i32) -> i32 {\n %r = func.call @pick(%c, %p, %q) : (i1, i32, i32) -> i32\n %s = arith.addi %r, %r : i32\n func.return %s : i32\n}";
        let text = after(src, CHECKED);
        let main = &text[text.find("@main").unwrap()..];
        assert!(
            !main.contains("func.call") && main.contains("cf.cond_br"),
            "{text}"
        );
        assert_eq!(main.matches("cf.br ^").count(), 3, "{text}");
    }

    #[test]
    fn a_chain_of_calls_is_inlined_from_the_inside_out() {
        let src = "func.func @c(%x: i32) -> i32 attributes {inline} {\n func.return %x : i32\n}\n\
            func.func @b(%x: i32) -> i32 attributes {inline} {\n %y = func.call @c(%x) : (i32) -> i32\n func.return %y : i32\n}\n\
            func.func @a(%x: i32) -> i32 {\n %y = func.call @b(%x) : (i32) -> i32\n func.return %y : i32\n}";
        let text = after(src, CHECKED);
        let a = &text[text.find("@a").unwrap()..];
        assert!(!a.contains("func.call"), "{text}");
    }

    #[test]
    fn a_small_function_is_inlined_without_a_mark_and_noinline_stops_it() {
        let body = "{\n func.return %x : i32\n}\n";
        let src = format!(
            "func.func @small(%x: i32) -> i32 {body}func.func @kept(%x: i32) -> i32 attributes {{noinline}} {body}\
            func.func @main(%a: i32) -> i32 {{\n %b = func.call @small(%a) : (i32) -> i32\n %c = func.call @kept(%b) : (i32) -> i32\n func.return %c : i32\n}}"
        );
        let text = after(&src, CHECKED);
        let main = &text[text.find("@main").unwrap()..];
        assert!(
            !main.contains("func.call @small") && main.contains("func.call @kept"),
            "{text}"
        );
    }

    /// A function of `n` adds (cost 5 each) and a main that calls it.
    fn adds(
        n: usize,
        callee_attrs: &str,
        visibility: &str,
        caller_attrs: &str,
        calls: usize,
    ) -> String {
        let ops: String = (0..n)
            .map(|i| format!(" %v{i} = arith.addi %x, %x : i32\n"))
            .collect();
        let last = n - 1;
        let uses: String = (0..calls)
            .map(|i| format!(" %c{i} = func.call @f(%a) : (i32) -> i32\n"))
            .collect();
        format!(
            "func.func {visibility}@f(%x: i32) -> i32 {callee_attrs} {{\n{ops} func.return %v{last} : i32\n}}\n\
            func.func @main(%a: i32) -> i32 {caller_attrs} {{\n{uses} func.return %c0 : i32\n}}"
        )
    }

    fn inlined(src: &str) -> bool {
        let text = after(src, CHECKED);
        !text[text.find("@main").unwrap()..].contains("func.call")
    }

    #[test]
    fn the_cost_of_a_function_against_the_threshold_decides() {
        // 44 ops are 220 (< 225): inlined; 46 are 230: not
        assert!(inlined(&adds(44, "", "", "", 2)));
        assert!(!inlined(&adds(46, "", "", "", 2)));
    }

    #[test]
    fn inline_forces_it_whatever_the_cost_and_inlinehint_raises_the_threshold() {
        assert!(inlined(&adds(100, "attributes {inline}", "", "", 2)));
        assert!(inlined(&adds(100, "attributes {alwaysinline}", "", "", 2)));
        // 60 ops are 300: over 225, under the hint's 325
        assert!(!inlined(&adds(60, "", "", "", 2)));
        assert!(inlined(&adds(60, "attributes {inlinehint}", "", "", 2)));
    }

    #[test]
    fn a_private_function_called_once_is_inlined_whatever_its_size() {
        assert!(inlined(&adds(100, "", "private ", "", 1)));
        // two calls: no bonus
        assert!(!inlined(&adds(100, "", "private ", "", 2)));
    }

    #[test]
    fn a_caller_that_is_optsize_or_minsize_inlines_less() {
        // 20 ops are 100: inlined, unless the caller wants small code (threshold 50, or 5)
        assert!(inlined(&adds(20, "", "", "", 2)));
        assert!(!inlined(&adds(20, "", "", "attributes {optsize}", 2)));
        assert!(!inlined(&adds(2, "", "", "attributes {minsize}", 2)));
    }

    #[test]
    fn marked_functions_that_call_each_other_are_left_alone() {
        let src = "func.func @ping(%x: i32) -> i32 attributes {inline} {\n %y = func.call @pong(%x) : (i32) -> i32\n func.return %y : i32\n}\n\
            func.func @pong(%x: i32) -> i32 attributes {inline} {\n %y = func.call @ping(%x) : (i32) -> i32\n func.return %y : i32\n}\n\
            func.func @main(%x: i32) -> i32 {\n %y = func.call @ping(%x) : (i32) -> i32\n func.return %y : i32\n}";
        let text = after(src, CHECKED);
        assert_eq!(text.matches("func.call").count(), 3, "{text}");
    }

    #[test]
    fn a_function_that_calls_itself_is_not_inlined() {
        let src = "func.func @loop(%x: i32) -> i32 attributes {inline} {\n %y = func.call @loop(%x) : (i32) -> i32\n func.return %y : i32\n}\n\
            func.func @main(%x: i32) -> i32 {\n %y = func.call @loop(%x) : (i32) -> i32\n func.return %y : i32\n}";
        let text = after(src, CHECKED);
        assert_eq!(text.matches("func.call").count(), 2, "{text}");
    }

    #[test]
    fn a_memref_passed_to_a_function_has_no_descriptor_once_it_is_inlined() {
        let src = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\n\
            func.func @fill(%m: memref<4xi32>, %x: i32) attributes {inline} {\n %z = arith.constant 0 : index\n memref.store %x, %m[%z] : memref<4xi32>\n func.return\n}\n\
            func.func @main(%x: i32) -> i32 {\n %z = arith.constant 0 : index\n %m = memref.alloc() : memref<4xi32>\n \
            func.call @fill(%m, %x) : (memref<4xi32>, i32) -> ()\n %v = memref.load %m[%z] : memref<4xi32>\n memref.dealloc %m : memref<4xi32>\n func.return %v : i32\n}";
        let text = after(
            src,
            "inline, lower, convert-memref-types, simplify, verify-structure, verify-types",
        );
        let main = &text[text.find("@main").unwrap()..];
        assert!(
            !main.contains("func.call @fill")
                && !main.contains("struct.make")
                && !main.contains("memref"),
            "{text}"
        );
    }

    #[test]
    fn a_call_inside_scf_for_inlines_flat_and_gets_hot_loop_bonus() {
        use crate::vm::{Value, Vm};
        // 1. Single-block callee inlines flat inside `scf.for` (no `scf.execute_region`, no `func.call`).
        let flat_src = "\
func.func private @step(%acc: i64, %i: index) -> i64 {
  %ii = arith.index_cast %i : index to i64
  %r = arith.addi %acc, %ii : i64
  func.return %r : i64
}
func.func @sum(%n: index) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i64
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
    %next = func.call @step(%acc, %i) : (i64, index) -> i64
    scf.yield %next : i64
  }
  func.return %res : i64
}";
        let flat_out = after(flat_src, CHECKED);
        let sum_ir = &flat_out[flat_out.find("@sum").unwrap()..];
        assert!(!sum_ir.contains("func.call"), "single-block callee inlines flat:\n{sum_ir}");
        assert!(!sum_ir.contains("scf.execute_region"), "flat splice avoids execute_region:\n{sum_ir}");
        let vm = Vm::new();
        vm.add_source(&flat_out).unwrap();
        assert_eq!(vm.call("sum", &[Value::Int(5)]).unwrap(), Value::Int(10));

        // 2. Multi-block callee inside `scf.for` wraps in `scf.execute_region` and runs identically.
        let cfg_src = "\
func.func private @clamp_add(%acc: i64, %x: i64) -> i64 {
  %ten = arith.constant 10 : i64
  %gt = arith.cmpi sgt, %x, %ten : i64
  cf.cond_br %gt, ^big, ^small
^big:
  %b = arith.addi %acc, %ten : i64
  func.return %b : i64
^small:
  %s = arith.addi %acc, %x : i64
  func.return %s : i64
}
func.func @sum_clamped(%n: index) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0 : i64
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
    %ii = arith.index_cast %i : index to i64
    %next = func.call @clamp_add(%acc, %ii) : (i64, i64) -> i64
    scf.yield %next : i64
  }
  func.return %res : i64
}";
        let cfg_out = after(cfg_src, CHECKED);
        let sum_c = &cfg_out[cfg_out.find("@sum_clamped").unwrap()..];
        assert!(!sum_c.contains("func.call"), "multi-block callee inlined:\n{sum_c}");
        assert!(sum_c.contains("scf.execute_region"), "{sum_c}");
        let vm2 = Vm::new();
        vm2.add_source(&cfg_out).unwrap();
        // 0+1+2+3+4+5+6+7+8+9+10+10 = 65 for n=12
        assert_eq!(vm2.call("sum_clamped", &[Value::Int(12)]).unwrap(), Value::Int(65));

        // 3. Hot-loop bonus: 55-op function (cost 275 > 225) does not inline at cold sites,
        //    but DOES inline inside `scf.for` (275 - 150 = 125 < 225).
        let ops: String = (0..55).map(|i| format!(" %v{i} = arith.addi %x, %x : i32\n")).collect();
        let loop_src = format!(
            "func.func @medium(%x: i32) -> i32 {{\n{ops} func.return %v54 : i32\n}}\n\
             func.func @hot(%n: index, %a: i32) -> i32 {{\n\
               %c0 = arith.constant 0 : index\n\
               %c1 = arith.constant 1 : index\n\
               %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %a) -> (i32) {{\n\
                 %nxt = func.call @medium(%acc) : (i32) -> i32\n\
                 scf.yield %nxt : i32\n\
               }}\n\
               func.return %r : i32\n\
             }}"
        );
        let loop_out = after(&loop_src, CHECKED);
        let hot_ir = &loop_out[loop_out.find("@hot").unwrap()..];
        assert!(!hot_ir.contains("func.call @medium"), "hot-loop bonus should inline medium fn:\n{hot_ir}");
    }

    #[test]
    fn inlining_into_loop_hoists_static_allocas_to_caller_entry() {
        let src = r#"
func.func private @use_slot(%x: i64) -> i64 attributes {alwaysinline} {
    %c1 = arith.constant 1 : i64
    %s = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %x, %s : i64, !llvm.ptr
    %v = llvm.load %s : !llvm.ptr -> i64
    func.return %v : i64
}
func.func @loop_caller(%n: index) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0 : i64
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (i64) {
        %v = func.call @use_slot(%acc) : (i64) -> i64
        %next = arith.addi %v, %v : i64
        scf.yield %next : i64
    }
    func.return %res : i64
}
"#;
        let out = after(src, CHECKED);
        let caller_ir = &out[out.find("@loop_caller").unwrap()..];
        let alloca_pos = caller_ir.find("llvm.alloca").expect("alloca must exist in caller");
        let for_pos = caller_ir.find("scf.for").expect("scf.for must exist in caller");
        assert!(alloca_pos < for_pos, "inlined static alloca must be hoisted before scf.for:\n{caller_ir}");
    }
}
