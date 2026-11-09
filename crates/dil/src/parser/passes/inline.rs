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
//! Which calls: those to a function marked `inline` always (LLVM's `alwaysinline`: no heuristic is
//! asked), those to one marked `noinline` never, and for the rest the cost model of LLVM's inliner:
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
//! A generic function, one with a `type.if`, and one with no body are never inlined. A function that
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

use ahash::AHashMap;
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
    let (force, never) = (module.attr_key("inline"), module.attr_key("noinline"));
    // the functions that may be inlined: a body, not generic, no `type.if`, not marked `noinline`
    let mut eligible: AHashMap<IdentifierId, OpId> = AHashMap::new();
    for (id, op) in module.ops.iter() {
        if op.name != func
            || !op.sym_name.is_valid()
            || op.regions.len() != 1
            // a copy left behind by an earlier inlining has no parent and no blocks
            || !op.parent.is_valid()
            || module.region(op.regions[0]).blocks.is_empty()
            || has_key(module, ctx, id, generics)
            || has_key(module, ctx, id, never)
        {
            continue;
        }
        let body = ops_under(module, id);
        if body
            .iter()
            .any(|&o| module.get_string(module.op(o).name) == "type.if")
        {
            continue;
        }
        eligible.insert(op.sym_name, id);
    }
    if eligible.is_empty() {
        return Vec::new();
    }
    // those that call none of the others: they go first, and the rest in a later round
    let candidates: AHashMap<IdentifierId, OpId> = eligible
        .iter()
        .filter(|&(_, &id)| {
            ops_under(module, id).into_iter().all(|o| {
                module.op(o).name != call
                    || callee_of(module, ctx, o).is_none_or(|c| !eligible.contains_key(&c))
            })
        })
        .map(|(&name, &id)| (name, id))
        .collect();
    let m = Matchers::new(module, ctx);
    let _ = m;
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
    let mut costs: AHashMap<OpId, i64> = AHashMap::new();
    ops_under(module, target)
        .into_iter()
        .filter(|&o| module.op(o).name == call)
        .filter_map(|o| {
            let callee =
                callee_of(module, ctx, o).and_then(|name| candidates.get(&name).copied())?;
            // only the body of a function is split: the call's block is a block of a function's region
            let block = module.op(o).parent;
            let region = module.block(block).parent;
            let owner = module.region(region).parent;
            if module.get_string(module.op(owner).name) != "func.func" || owner == callee {
                return None;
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
            let wanted = has_key(module, ctx, callee, force)
                || worth_it(
                    module,
                    ctx,
                    o,
                    callee,
                    owner,
                    threshold,
                    calls_to.get(&callee).copied().unwrap_or(0),
                    &mut costs,
                );
            wanted.then_some((o, callee))
        })
        .collect()
}

/// What inlining the body of `callee` costs: the ops in it.
fn cost_of(module: &Module, callee: OpId) -> i64 {
    let call = module.intern_string("func.call");
    ops_under(module, callee)
        .into_iter()
        .filter(|&o| o != callee)
        .map(|o| {
            let op = module.op(o);
            match module.get_string(op.name) {
                "arith.constant"
                | "ub.poison"
                | "memref.descriptor"
                | "memref.from_descriptor"
                | "func.return"
                | "cf.br" => 0,
                _ if op.name == call => CALL_PENALTY + INSTR_COST * op.operands.len() as i64,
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
    costs: &mut AHashMap<OpId, i64>,
) -> bool {
    let cost = *costs
        .entry(callee)
        .or_insert_with(|| cost_of(module, callee));
    let mut threshold = base;
    if has_key(module, ctx, callee, module.attr_key("inlinehint")) {
        threshold = threshold.max(HINT_THRESHOLD);
    }
    if has_key(module, ctx, caller, module.attr_key("minsize")) {
        threshold = threshold.min(MINSIZE_THRESHOLD);
    } else if has_key(module, ctx, caller, module.attr_key("optsize")) {
        threshold = threshold.min(OPTSIZE_THRESHOLD);
    }
    let m = Matchers::new(module, ctx);
    let mut bonus = 0;
    let private = matches!(m_attr(module, ctx, callee, "sym_visibility"), Some(AttrValue::Str(s, _)) if module.get_string(*s) == "private");
    if private && call_sites == 1 {
        bonus += LAST_CALL_TO_STATIC_BONUS;
    }
    for used in &module.op(call).operands {
        if m.defined_by(used.value, "arith.constant").is_some() {
            bonus += CONSTANT_ARG_BONUS;
        }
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

/// Gives the values of the copy new names (`r<n>` for a result, `a<n>` for an argument), so that
/// the caller does not name two values alike.
fn rename_values(ed: &mut crate::parser::pass::Editor<'_>, copy: OpId) {
    let (module, _, _) = ed.parts();
    let mut names: Vec<(ValueId, String)> = Vec::new();
    for op in ops_under(module, copy) {
        for (r, _) in module.op(op).results.iter() {
            names.push((
                *r,
                format!("r{}", dark_lang_adt::arena::ArenaKey::index(*r)),
            ));
        }
        for region in module.op(op).regions.iter() {
            for &b in module.region(*region).blocks.iter() {
                for a in module.block(b).args.iter() {
                    names.push((
                        *a,
                        format!("a{}", dark_lang_adt::arena::ArenaKey::index(*a)),
                    ));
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
fn inline_call(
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

    // the call opens the second half, which takes its results
    let first = ed.module().op(call).parent;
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
        let src = "func.func private @malloc(index) -> ptr\nfunc.func private @free(ptr)\nfunc.func private @memcpy(ptr, ptr, index)\n\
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
}
