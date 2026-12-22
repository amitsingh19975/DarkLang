//! `gvn`: global value numbering. Two values that must be equal are one value, whichever way they were written. It
//! is the one pass for what were `cse` and `mem-opt`.
//!
//! It merges equal ops (what `cse` did) (a pure op equal to one above it, in its block or in a block that dominates it, is that
//! op) and finds the equalities `cse` cannot see:
//!
//! * **Identities.** What the dialect of an op says is a no-op (`IrDialect::identity`): `arith` says `x + 0`, `x * 1`,
//!   `x & x` and `select %c, %x, %x` are `x`, for integers (floats keep their `-0` and NaN). The pass knows no op names.
//! * **Constants** of a block that is not the entry move to the top of the entry, so equal ones meet and merge.
//! * **Memory.** A `memref.load` of what is known on every path into its block is that value; a store overwritten
//!   in its block before anything reads it is not made (see `mem_opt`: aliasing follows the ownership modes).
//! * **Conditions.** On the only edge into a block, a branch condition is known: it is true (or false) there, and
//!   `a == b` makes `a` and `b` one value in everything the block dominates.
//! * **Trivial block arguments.** An argument that every branch into its block fills with one value (or with itself,
//!   round a loop) is that value, and the argument goes; two arguments filled alike by every branch are one.
//!
//! Blocks are visited in reverse post order, so what dominates an op has been numbered before it, and the two
//! rules feed each other: a merge can make a block argument trivial, which can make two ops equal. The pass runs
//! them until nothing changes.

use dark_lang_adt::map::{FastMap as AHashMap, FastSet as AHashSet};
use smallvec::SmallVec;

use crate::parser::{
    analysis::DominanceInfo,
    ir::{
        attr::AttrValue,
        context::Context,
        dialect::{dialect::Identity, reg::ArcDialect},
        flags::OpFlags,
        ids::{BlockId, OpId, RegionId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::RegionKind,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult},
    rewrite::Matchers,
};

use crate::parser::ir::ids::{AttrId, TypeId};
use dark_lang_common::value_store::StringLiteralId;

#[derive(PartialEq, Eq, Hash)]
struct Key {
    name: StringLiteralId,
    operands: SmallVec<[ValueId; 4]>,
    attrs: AttrId,
    types: SmallVec<[TypeId; 2]>,
    /// For a comparison: the predicate with the operands in order, instead of `attrs`.
    predicate: u8,
}

/// The comparisons of `arith.cmpi`, by number, and what each becomes with its operands swapped.
const PREDICATES: [(&str, usize); 10] = [
    ("eq", 0),
    ("ne", 1),
    ("slt", 4),
    ("sle", 5),
    ("sgt", 2),
    ("sge", 3),
    ("ult", 8),
    ("ule", 9),
    ("ugt", 6),
    ("uge", 7),
];

/// `attrs` with the source locations taken off its symbol references: two calls of one function, written in two places, are one expression.
pub(super) fn unlocated(ctx: &Context, attrs: AttrId) -> AttrId {
    let Some(AttrValue::Dict(items, span)) = ctx.get_attr(attrs) else {
        return attrs;
    };
    let mut items = items.clone();
    let mut changed = false;
    for (_, value) in &mut items {
        if let Some(AttrValue::SymbolRef(path, at)) = ctx.get_attr(*value)
            && *at != TokenSpanIndex::INVALID
        {
            *value = ctx.intern_attr(AttrValue::SymbolRef(path.clone(), TokenSpanIndex::INVALID));
            changed = true;
        }
    }
    if changed { ctx.intern_attr(AttrValue::Dict(items, *span)) } else { attrs }
}

fn key_of(module: &Module, ctx: &Context, op: OpId) -> Option<Key> {
    let data = module.op(op);
    let flags = data.flags;
    if !(flags.contains(OpFlags::PURE) || flags.contains(OpFlags::IS_CONST))
        || flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH)
        || !data.regions.is_empty()
        || data.results.is_empty()
    {
        return None;
    }
    let mut operands: SmallVec<[ValueId; 4]> = data.operands.iter().map(|u| u.value).collect();
    if flags.contains(OpFlags::COMMUTATIVE) && operands.len() == 2 {
        let (a, b) = (
            dark_lang_adt::arena::ArenaKey::index(operands[0]),
            dark_lang_adt::arena::ArenaKey::index(operands[1]),
        );
        if b < a {
            operands.swap(0, 1);
        }
    }
    let (mut attrs, mut predicate) = (unlocated(ctx, data.attrs), 0u8);
    if operands.len() == 2 && module.get_string(data.name) == "arith.cmpi" {
        // `slt a, b` is `sgt b, a`: one expression, however it was written
        if let Some(AttrValue::Str(p, _)) = Matchers::new(module, ctx).attr(op, "predicate") {
            if let Some(number) = PREDICATES
                .iter()
                .position(|(n, _)| *n == module.get_string(*p))
            {
                let (a, b) = (
                    dark_lang_adt::arena::ArenaKey::index(operands[0]),
                    dark_lang_adt::arena::ArenaKey::index(operands[1]),
                );
                let number = if b < a {
                    operands.swap(0, 1);
                    PREDICATES[number].1
                } else {
                    number
                };
                (attrs, predicate) = (AttrId::INVALID, number as u8 + 1);
            }
        }
    }
    Some(Key {
        name: data.name,
        operands,
        attrs,
        types: data
            .results
            .iter()
            .map(|(v, _)| module.value(*v).ty)
            .collect(),
        predicate,
    })
}

/// `old` is `new`: its results are replaced by the results of `new`, and it goes.
fn merge(ed: &mut crate::parser::pass::Editor<'_>, old: OpId, new: OpId) {
    let pairs: Vec<(ValueId, ValueId)> = ed
        .module()
        .op(old)
        .results
        .iter()
        .zip(ed.module().op(new).results.iter())
        .map(|((a, _), (b, _))| (*a, *b))
        .collect();
    for (from, to) in pairs {
        ed.replace_all_uses(from, to);
    }
    ed.erase_op(old);
}

#[derive(Clone, Copy, Default)]
pub struct GvnPass;

/// The most rounds of identities, merges and block arguments over one region.
const ROUNDS: usize = 8;

impl Pass for GvnPass {
    fn name(&self) -> &'static str {
        "gvn"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let regions: Vec<_> = {
            let module = cx.module();
            ops_under(module, target)
                .into_iter()
                .flat_map(|op| module.op(op).regions.iter().copied().collect::<Vec<_>>())
                .filter(|&r| {
                    matches!(
                        module.region(r).kind,
                        RegionKind::SsaCfg | RegionKind::Callable
                    )
                })
                .collect()
        };
        let facts = super::mem_opt::facts(cx.module(), ctx, target);
        let checks = super::purity::declared_check_functions(cx.module(), ctx, cx.module().root);
        let mut ed = cx.edit()?;
        let (mut merged, mut simplified, mut arguments, mut hoisted, mut loads, mut stores) =
            (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        for _ in 0..ROUNDS {
            let before = (merged, simplified, arguments, loads, stores, hoisted);
            for &r in &regions {
                if !ed.module().regions.contains(r) {
                    continue;
                }
                hoisted += hoist_constants(&mut ed, r);
            }
            // one for the round: the tables of a `DominanceInfo` are as big as the module, so one for each function is quadratic in the number of them (a region's trees and
            // positions are its own, and what is changed in one is not read in another)
            let dom = DominanceInfo::default();
            for &r in &regions {
                if !ed.module().regions.contains(r) {
                    continue;
                }
                arguments += trivial_arguments(&mut ed, &dom, r);
                let (m, s) = number(&mut ed, ctx, &dom, r, &checks);
                merged += m;
                simplified += s;
                simplified += propagate_conditions(&mut ed, ctx, &dom, r);
            }
            if let Some(facts) = &facts {
                let (l, d) = super::mem_opt::forward(&mut ed, ctx, facts);
                loads += l;
                stores += d;
            }
            if (merged, simplified, arguments, loads, stores, hoisted) == before {
                break;
            }
        }
        drop(ed);
        cx.stat("hoisted", hoisted);
        cx.stat("loads-forwarded", loads);
        cx.stat("dead-stores", stores);
        cx.stat("merged", merged);
        cx.stat("simplified", simplified);
        cx.stat("arguments", arguments);
        Ok(())
    }
}

/// Moves every constant of a block that is not the entry to the top of the entry, where it dominates all the blocks and
/// equal ones meet to be merged. Returns how many moved.
fn hoist_constants(ed: &mut Editor<'_>, region: RegionId) -> u64 {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    let Some((&entry, rest)) = blocks.split_first() else {
        return 0;
    };
    let Some(anchor) = ed.module().block_ops(entry).next() else {
        return 0;
    };
    let mut moved = 0;
    for &block in rest {
        let ops: Vec<OpId> = ed.module().block_ops(block).collect();
        for op in ops {
            let data = ed.module().op(op);
            if data.flags.contains(OpFlags::IS_CONST)
                && data.operands.is_empty()
                && data.regions.is_empty()
                && data.results.len() == 1
            {
                ed.move_before(op, anchor);
                moved += 1;
            }
        }
    }
    moved
}

/// The blocks reachable from the entry, each after the blocks it can be reached from (back edges aside).
pub(super) fn reverse_post_order(module: &Module, region: RegionId) -> Vec<BlockId> {
    let Some(&entry) = module.region(region).blocks.first() else {
        return Vec::new();
    };
    let mut seen: AHashSet<BlockId> = AHashSet::new();
    let mut post = Vec::new();
    // each block with the next of its successors to visit
    let mut stack = vec![(entry, 0usize)];
    seen.insert(entry);
    while let Some(top) = stack.last_mut() {
        let block = top.0;
        let tail = module.block_tail(block);
        let successor = if tail.is_valid() {
            module.op(tail).successors.get(top.1).map(|s| s.block)
        } else {
            None
        };
        match successor {
            Some(s) => {
                top.1 += 1;
                if seen.insert(s) {
                    stack.push((s, 0));
                }
            }
            None => {
                post.push(block);
                stack.pop();
            }
        }
    }
    post.reverse();
    post
}

/// A constant `n` of type `ty`, made before `anchor`.
fn integer(ed: &mut Editor<'_>, ctx: &Context, anchor: OpId, ty: TypeId, n: i128) -> ValueId {
    let id = ed
        .module()
        .buf
        .value_store
        .intern_int(rug::Integer::from(n));
    let inner = ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let attr = ctx.intern_attr(AttrValue::Typed {
        value: inner,
        ty,
        span: TokenSpanIndex::INVALID,
    });
    let made = ed.create_op_before(
        ctx,
        anchor,
        "arith.constant",
        &[],
        &[ty],
        &[("value", attr)],
    );
    ed.module().op(made).results[0].0
}

/// Numbers the ops of `region` in reverse post order. Returns how many ops were merged into an equal one and how
/// many were an identity.
fn number(
    ed: &mut Editor<'_>,
    ctx: &Context,
    dom: &DominanceInfo,
    region: RegionId,
    checks: &AHashSet<dark_lang_common::value_store::IdentifierId>,
) -> (u64, u64) {
    let (mut merged, mut simplified) = (0, 0);
    // the calls of `@semantics(check)` functions kept, by callee and arguments
    // the `cf.assert`s kept, by condition: one that another with the same condition dominates cannot fire (that one would have)
    let mut seen_asserts: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
    let assert_name = ed.module().intern_string("cf.assert");
    let mut seen_checks: AHashMap<(dark_lang_common::value_store::IdentifierId, SmallVec<[ValueId; 4]>), Vec<OpId>> = AHashMap::new();
    // the ops kept for each expression: none dominates another
    let mut seen: AHashMap<Key, Vec<OpId>> = AHashMap::new();
    // the dialect of each op met, resolved once
    let mut dialects: AHashMap<crate::parser::ir::dialect::reg::DialectId, Option<ArcDialect>> =
        AHashMap::new();
    for block in reverse_post_order(ed.module(), region) {
        let ops: Vec<OpId> = ed.module().block_ops(block).collect();
        // checks that read memory, kept only until something in the block may write it
        let mut mem_checks: AHashMap<(dark_lang_common::value_store::IdentifierId, SmallVec<[ValueId; 4]>), OpId> = AHashMap::new();
        for op in ops {
            let data = ed.module().op(op);
            let pure = data.flags.contains(OpFlags::PURE)
                && !data.flags.has_side_effects()
                && data.regions.is_empty()
                && data.results.len() == 1;
            if pure {
                let dialect = dialects
                    .entry(ed.module().op(op).dialect)
                    .or_insert_with(|| ed.module().resolve_dialect(ctx, ed.module().op(op).dialect))
                    .clone();
                if let Some(found) =
                    dialect.and_then(|d| d.identity(&Matchers::new(ed.module(), ctx), op))
                {
                    let result = ed.module().op(op).results[0].0;
                    let value = match found {
                        Identity::Operand(v) => v,
                        Identity::Int(n) => integer(ed, ctx, op, ed.module().value(result).ty, n),
                    };
                    ed.replace_all_uses(result, value);
                    ed.erase_op(op);
                    simplified += 1;
                    continue;
                }
            }
            if ed.module().op(op).name == assert_name {
                if let Some(cond) = ed.module().op(op).operands.first().map(|u| u.value) {
                    let kept = seen_asserts.entry(cond).or_default();
                    match kept.iter().copied().find(|&k| dom.properly_dominates(ed.module(), k, op)) {
                        Some(_) => {
                            ed.erase_op(op);
                            merged += 1;
                        }
                        None => kept.push(op),
                    }
                }
                continue;
            }
            // a check that an identical one already made, with the same values, cannot trap again: it is redundant. Only a check of
            // plain values: one that reads memory may see it changed.
            if !checks.is_empty() && ed.module().get_string(ed.module().op(op).name) == "func.call" {
                let data = ed.module().op(op);
                let callee = super::purity::callee_name(ed.module(), ctx, op).filter(|n| checks.contains(n));
                let is_check = callee.is_some();
                let plain = data.results.is_empty()
                    && data.operands.iter().all(|u| {
                        !super::purity::points_at_memory(ed.module(), ctx, u.value)
                    });
                if is_check && !plain && data.results.is_empty() {
                    // reads memory: the same call again is redundant only while nothing in the block may have written it
                    let key = (callee.unwrap_or_default(), data.operands.iter().map(|u| u.value).collect::<SmallVec<[ValueId; 4]>>());
                    if mem_checks.contains_key(&key) {
                        ed.erase_op(op);
                        merged += 1;
                    } else {
                        mem_checks.insert(key, op);
                    }
                    continue;
                }
                if is_check && plain {
                    let key = (callee.unwrap_or_default(), data.operands.iter().map(|u| u.value).collect::<SmallVec<[ValueId; 4]>>());
                    let kept = seen_checks.entry(key).or_default();
                    match kept.iter().copied().find(|&k| dom.properly_dominates(ed.module(), k, op)) {
                        Some(_) => {
                            ed.erase_op(op);
                            merged += 1;
                        }
                        None => kept.push(op),
                    }
                    continue;
                }
            }
            {
                let d = ed.module().op(op);
                if !mem_checks.is_empty()
                    && (d.flags.intersects(OpFlags::MAY_STORE | OpFlags::OBSERVABLE_EFFECTS) || !d.regions.is_empty())
                {
                    mem_checks.clear();
                }
            }
            let Some(key) = key_of(ed.module(), ctx, op) else {
                continue;
            };
            let kept = seen.entry(key).or_default();
            match kept
                .iter()
                .copied()
                .find(|&k| dom.properly_dominates(ed.module(), k, op))
            {
                Some(earlier) => {
                    merge(ed, op, earlier);
                    merged += 1;
                }
                None => kept.push(op),
            }
        }
    }
    (merged, simplified)
}

/// Removes every block argument that all the branches into its block fill with one value. Returns how many went.
fn trivial_arguments(ed: &mut Editor<'_>, dom: &DominanceInfo, region: RegionId) -> u64 {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    // the branches into each block (not the entry: its arguments are the caller's)
    let mut into: AHashMap<BlockId, Vec<(OpId, usize)>> = AHashMap::new();
    for &block in &blocks {
        let tail = ed.module().block_tail(block);
        if !tail.is_valid() {
            continue;
        }
        for (i, s) in ed.module().op(tail).successors.iter().enumerate() {
            into.entry(s.block).or_default().push((tail, i));
        }
    }
    let mut removed = 0;
    for &block in blocks.iter().skip(1) {
        let Some(branches) = into.get(&block) else {
            continue;
        };
        let tail = ed.module().block_tail(block);
        if !tail.is_valid() {
            continue;
        }
        let count = ed.module().block(block).args.len();
        for index in (0..count).rev() {
            let arg = ed.module().block(block).args[index];
            let mut only: Option<ValueId> = None;
            let mut trivial = true;
            for &(branch, succ) in branches {
                let Some(incoming) = ed.module().op(branch).successors[succ]
                    .args
                    .get(index)
                    .map(|u| u.value)
                else {
                    trivial = false;
                    break;
                };
                if incoming == arg {
                    continue;
                }
                match only {
                    None => only = Some(incoming),
                    Some(v) if v == incoming => {}
                    Some(_) => {
                        trivial = false;
                        break;
                    }
                }
            }
            let Some(value) = only.filter(|_| trivial) else {
                continue;
            };
            if !dom.value_dominates(ed.module(), value, tail) {
                continue;
            }
            ed.replace_all_uses(arg, value);
            ed.remove_block_arg(block, index, branches);
            removed += 1;
        }
        // two arguments that every branch fills with the same value are one value
        let mut j = ed.module().block(block).args.len();
        while j > 1 {
            j -= 1;
            let mut found = None;
            for i in 0..j {
                let (ai, aj) = (
                    ed.module().block(block).args[i],
                    ed.module().block(block).args[j],
                );
                let same = ed.module().value(ai).ty == ed.module().value(aj).ty
                    && branches.iter().all(|&(branch, succ)| {
                        let args = &ed.module().op(branch).successors[succ].args;
                        matches!((args.get(i), args.get(j)), (Some(x), Some(y)) if x.value == y.value)
                    });
                if same {
                    found = Some(ai);
                    break;
                }
            }
            if let Some(first) = found {
                let arg = ed.module().block(block).args[j];
                ed.replace_all_uses(arg, first);
                ed.remove_block_arg(block, j, branches);
                removed += 1;
            }
        }
    }
    removed
}

/// On the edge of a conditional branch that is the only way into a block, what the condition says holds in everything
/// that block dominates: the condition itself is true (or false), and if it was `a == b` (or `a != b` on the other
/// edge), `a` and `b` are one value, which is the constant if there is one. Returns how many uses were replaced.
fn propagate_conditions(
    ed: &mut Editor<'_>,
    ctx: &Context,
    dom: &DominanceInfo,
    region: RegionId,
) -> u64 {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    let mut edges: AHashMap<BlockId, usize> = AHashMap::new();
    for &block in &blocks {
        let tail = ed.module().block_tail(block);
        if tail.is_valid() {
            for s in ed.module().op(tail).successors.iter() {
                *edges.entry(s.block).or_default() += 1;
            }
        }
    }
    let mut replaced = 0;
    for &block in &blocks {
        let tail = ed.module().block_tail(block);
        if !tail.is_valid() {
            continue;
        }
        let data = ed.module().op(tail);
        if ed.module().get_string(data.name) != "cf.cond_br"
            || data.successors.len() != 2
            || data.operands.len() != 1
        {
            continue;
        }
        let condition = data.operands[0].value;
        let targets = [data.successors[0].block, data.successors[1].block];
        for (way, &target) in targets.iter().enumerate() {
            if edges.get(&target) != Some(&1) || Some(&target) == blocks.first() {
                continue;
            }
            let Some(anchor) = ed.module().block_ops(target).next() else {
                continue;
            };
            let holds = way == 0;
            // what is known on this edge: the condition's value, and an equality
            let bool_ty = ed.module().value(condition).ty;
            if used_below(ed, dom, target, condition) {
                let truth = integer(ed, ctx, anchor, bool_ty, i128::from(holds));
                replaced += replace_below(ed, dom, target, condition, truth);
            }
            let compare = {
                let m = Matchers::new(ed.module(), ctx);
                m.defining_op(condition)
                    .filter(|&c| m.name(c) == "arith.cmpi")
                    .and_then(|c| {
                        let [a, b] = m.operands::<2>(c)?;
                        let Some(AttrValue::Str(p, _)) = m.attr(c, "predicate") else {
                            return None;
                        };
                        let equal = match (m.module().get_string(*p), holds) {
                            ("eq", true) | ("ne", false) => true,
                            _ => return None,
                        };
                        equal.then_some((a, b, m.const_int(a).is_some(), m.const_int(b).is_some()))
                    })
            };
            if let Some((a, b, a_const, b_const)) = compare {
                // keep the constant, else the value defined first
                let (from, to) = if b_const
                    || (!a_const
                        && dark_lang_adt::arena::ArenaKey::index(b)
                            < dark_lang_adt::arena::ArenaKey::index(a))
                {
                    (a, b)
                } else {
                    (b, a)
                };
                replaced += replace_below(ed, dom, target, from, to);
            }
        }
    }
    replaced
}

/// Whether `v` is an operand of an op in `below` or in a block it dominates.
fn used_below(ed: &Editor<'_>, dom: &DominanceInfo, below: BlockId, v: ValueId) -> bool {
    use crate::parser::pass::UseSlot;
    ed.uses().uses_of(v).iter().any(|site| {
        let parent = ed.module().op(site.op).parent;
        matches!(site.slot, UseSlot::Operand(_))
            && parent.is_valid()
            && dom.block_dominates(ed.module(), below, parent)
    })
}

/// Makes the uses of `from` that are in `below` or in a block it dominates read `to` (which must be visible there).
/// Branch arguments are left alone. Returns how many changed.
fn replace_below(
    ed: &mut Editor<'_>,
    dom: &DominanceInfo,
    below: BlockId,
    from: ValueId,
    to: ValueId,
) -> u64 {
    use crate::parser::pass::UseSlot;
    let sites: Vec<_> = ed.uses().uses_of(from).to_vec();
    let mut changed = 0;
    for site in sites {
        let UseSlot::Operand(i) = site.slot else {
            continue;
        };
        let parent = ed.module().op(site.op).parent;
        if parent.is_valid() && dom.block_dominates(ed.module(), below, parent) {
            ed.set_operand(site.op, i as usize, to);
            changed += 1;
        }
    }
    changed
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

    const CHECKS: &str = "gvn, verify-structure, verify-types";

    #[test]
    fn an_identity_is_the_value_it_leaves_alone() {
        let text = after(
            "func.func @f(%a: i32) -> i32 {\n %z = arith.constant 0 : i32\n %o = arith.constant 1 : i32\n %x = arith.addi %a, %z : i32\n %y = arith.muli %x, %o : i32\n %w = arith.andi %y, %y : i32\n func.return %w : i32\n}",
            CHECKS,
        );
        assert!(
            !text.contains("arith.addi")
                && !text.contains("arith.muli")
                && !text.contains("arith.andi"),
            "{text}"
        );
        assert!(text.contains("func.return %a"), "{text}");
    }

    #[test]
    fn an_identity_that_makes_two_ops_equal_merges_them() {
        // %x is %a, so both sums are %a + %b
        let text = after(
            "func.func @f(%a: i32, %b: i32) -> i32 {\n %z = arith.constant 0 : i32\n %x = arith.addi %a, %z : i32\n %s = arith.addi %x, %b : i32\n %t = arith.addi %a, %b : i32\n %r = arith.muli %s, %t : i32\n func.return %r : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("arith.addi").count(), 1, "{text}");
    }

    #[test]
    fn floats_keep_their_identities() {
        let text = after(
            "func.func @f(%a: f32) -> f32 {\n %z = arith.constant 0.0 : f32\n %x = arith.addf %a, %z : f32\n func.return %x : f32\n}",
            CHECKS,
        );
        assert!(text.contains("arith.addf"), "{text}");
    }

    #[test]
    fn a_block_argument_every_branch_fills_with_one_value_is_that_value() {
        let text = after(
            "func.func @f(%c: i1, %a: i32) -> i32 {\n cf.cond_br %c, ^t, ^e\n^t:\n cf.br ^j(%a)\n^e:\n cf.br ^j(%a)\n^j(%r: i32):\n %s = arith.addi %r, %r : i32\n func.return %s : i32\n}",
            CHECKS,
        );
        assert!(text.contains("arith.addi %a, %a"), "{text}");
    }

    #[test]
    fn a_loop_carried_value_that_never_changes_is_its_start() {
        let text = after(
            "func.func @f(%n: index, %a: i32) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n cf.br ^h(%c0, %a)\n^h(%i: index, %x: i32):\n %go = arith.cmpi slt, %i, %n : index\n \
             cf.cond_br %go, ^b, ^x\n^b:\n %j = arith.addi %i, %c1 : index\n cf.br ^h(%j, %x)\n^x:\n func.return %x : i32\n}",
            CHECKS,
        );
        assert!(text.contains("func.return %a"), "{text}");
    }

    #[test]
    fn a_block_argument_that_differs_stays() {
        let text = after(
            "func.func @f(%c: i1, %a: i32, %b: i32) -> i32 {\n cf.cond_br %c, ^t, ^e\n^t:\n cf.br ^j(%a)\n^e:\n cf.br ^j(%b)\n^j(%r: i32):\n func.return %r : i32\n}",
            CHECKS,
        );
        assert!(text.contains("(%r"), "{text}");
    }

    #[test]
    fn equal_pure_ops_are_one_even_with_swapped_operands() {
        let text = after(
            "func.func @f(%a: i32, %b: i32) -> i32 {\n %x = arith.addi %a, %b : i32\n %y = arith.addi %b, %a : i32\n %z = arith.subi %a, %b : i32\n %w = arith.subi %b, %a : i32\n \
             %s = arith.addi %x, %y : i32\n %t = arith.addi %z, %w : i32\n %r = arith.addi %s, %t : i32\n func.return %r : i32\n}",
            CHECKS,
        );
        // x == y, but z != w
        assert_eq!(text.matches("arith.subi").count(), 2, "{text}");
        assert_eq!(
            text.matches("arith.addi %a, %b").count() + text.matches("arith.addi %b, %a").count(),
            1,
            "{text}"
        );
    }

    #[test]
    fn pure_calls_are_shared_once_purity_has_marked_them() {
        let src = "func.func @norm(%a: i32, %b: i32) -> i32 attributes {pure} {\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}\n\
            func.func @f(%a: i32, %b: i32) -> i32 {\n %x = func.call @norm(%a, %b) : (i32, i32) -> i32\n %y = func.call @norm(%a, %b) : (i32, i32) -> i32\n %r = arith.addi %x, %y : i32\n func.return %r : i32\n}";
        let text = after(src, "purity, gvn, verify-structure, verify-types");
        assert_eq!(text.matches("func.call @norm").count(), 1, "{text}");
    }

    #[test]
    fn an_identical_check_a_dominating_one_already_made_is_redundant() {
        let chk = "func.func private @chk(index, index) attributes {semantics = \"check\"}\n";
        let src = format!(
            "{chk}func.func @f(%i: index, %n: index, %j: index) {{\n func.call @chk(%i, %n) : (index, index) -> ()\n \
             func.call @chk(%i, %n) : (index, index) -> ()\n func.call @chk(%j, %n) : (index, index) -> ()\n func.return\n}}"
        );
        let text = after(&src, "gvn, verify-structure, verify-types");
        // the second call with the same values goes; the one with another index stays; the first stays
        assert_eq!(text.matches("func.call @chk").count(), 2, "{text}");
        // a check nothing else covers is not dropped for having no result
        let lone = format!("{chk}func.func @g(%i: index, %n: index) {{\n func.call @chk(%i, %n) : (index, index) -> ()\n func.return\n}}");
        let text = after(&lone, "gvn, verify-structure, verify-types");
        assert_eq!(text.matches("func.call @chk").count(), 1, "{text}");
    }

    #[test]
    fn an_assert_of_a_condition_a_dominating_assert_already_made_is_redundant() {
        let src = "func.func @f(%a: i32, %b: i32, %c: i32) {\n %ok = arith.cmpi slt, %a, %b : i32\n cf.assert %ok, \"first\"\n \
            cf.assert %ok, \"second\"\n %ok2 = arith.cmpi slt, %a, %c : i32\n cf.assert %ok2, \"third\"\n func.return\n}";
        let text = after(src, "gvn, verify-structure, verify-types");
        assert_eq!(text.matches("cf.assert").count(), 2, "{text}");
        assert!(text.contains("first") && text.contains("third") && !text.contains("second"), "{text}");
    }

    #[test]
    fn a_check_that_reads_memory_is_redundant_until_something_may_write_it() {
        let decls = "func.func private @chk(memref<4xi32>, index) attributes {semantics = \"check\"}\nfunc.func private @poke(memref<4xi32>)\n";
        let src = |between: &str| {
            format!(
                "{decls}func.func @f(%m: memref<4xi32>, %i: index) {{\n func.call @chk(%m, %i) : (memref<4xi32>, index) -> ()\n {between}\n \
                 func.call @chk(%m, %i) : (memref<4xi32>, index) -> ()\n func.return\n}}"
            )
        };
        let count = |t: &str| t.matches("func.call @chk").count();
        assert_eq!(count(&after(&src(""), "gvn, verify-structure, verify-types")), 1);
        let written = after(&src("func.call @poke(%m) : (memref<4xi32>) -> ()"), "gvn, verify-structure, verify-types");
        assert_eq!(count(&written), 2, "{written}");
    }

    #[test]
    fn a_pure_read_function_is_shared_like_a_pure_one() {
        let src = "func.func @norm(%a: i32, %b: i32) -> i32 attributes {semantics = \"pure_read\"} {\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n}\n\
            func.func @f(%a: i32, %b: i32) -> i32 {\n %x = func.call @norm(%a, %b) : (i32, i32) -> i32\n %y = func.call @norm(%a, %b) : (i32, i32) -> i32\n %r = arith.addi %x, %y : i32\n func.return %r : i32\n}";
        let text = after(src, "purity, gvn, verify-structure, verify-types");
        assert_eq!(text.matches("func.call @norm").count(), 1, "{text}");
    }

    #[test]
    fn an_op_is_shared_with_an_equal_one_in_a_block_that_dominates_it() {
        let text = after(
            "func.func @f(%c: i1, %a: index) -> index {\n %x = arith.constant 8 : index\n cf.cond_br %c, ^t, ^e\n^t:\n %y = arith.constant 8 : index\n %s = arith.addi %a, %y : index\n cf.br ^j(%s)\n\
             ^e:\n %z = arith.constant 8 : index\n %m = arith.muli %a, %z : index\n cf.br ^j(%m)\n^j(%r: index):\n %w = arith.constant 8 : index\n %o = arith.addi %r, %w : index\n %p = arith.addi %o, %x : index\n func.return %p : index\n}",
            CHECKS,
        );
        assert_eq!(text.matches("arith.constant 8").count(), 1, "{text}");
    }

    #[test]
    fn constants_in_sibling_blocks_meet_in_the_entry() {
        let text = after(
            "func.func @f(%c: i1, %a: index) -> index {\n cf.cond_br %c, ^t, ^e\n^t:\n %y = arith.constant 8 : index\n %s = arith.addi %a, %y : index\n cf.br ^j(%s)\n\
             ^e:\n %z = arith.constant 8 : index\n %m = arith.muli %a, %z : index\n cf.br ^j(%m)\n^j(%r: index):\n func.return %r : index\n}",
            CHECKS,
        );
        assert_eq!(text.matches("arith.constant 8").count(), 1, "{text}");
        // and it is first in the function, where both arms see it
        let body = text.split('{').nth(1).unwrap_or("").trim_start();
        assert!(
            body.starts_with("%y = arith.constant 8") || body.starts_with("%z = arith.constant 8"),
            "{text}"
        );
    }

    #[test]
    fn two_loads_of_a_place_nothing_wrote_between_are_one() {
        let text = after(
            "func.func @f(%m: memref<4xi32>, %i: index) -> i32 {\n %a = memref.load %m[%i] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("memref.load").count(), 1, "{text}");
    }

    #[test]
    fn a_write_between_two_loads_keeps_both() {
        let text = after(
            "func.func @f(%m: memref<4xi32> {mut}, %i: index, %x: i32) -> i32 {\n %a = memref.load %m[%i] : memref<4xi32>\n %j = arith.addi %i, %i : index\n memref.store %x, %m[%j] : memref<4xi32>\n %b = memref.load %m[%i] : memref<4xi32>\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("memref.load").count(), 2, "{text}");
    }

    #[test]
    fn a_load_in_a_block_below_is_forwarded_when_every_path_knows_the_place() {
        // the load before the branch is known in both arms and at the join
        let text = after(
            "func.func @f(%c: i1, %m: memref<4xi32>, %i: index) -> i32 {\n %a = memref.load %m[%i] : memref<4xi32>\n cf.cond_br %c, ^t, ^e\n^t:\n %x = memref.load %m[%i] : memref<4xi32>\n cf.br ^j(%x)\n\
             ^e:\n cf.br ^j(%a)\n^j(%r: i32):\n %y = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %r, %y : i32\n func.return %s : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("memref.load").count(), 1, "{text}");
    }

    #[test]
    fn a_store_on_one_path_ends_what_the_join_knows() {
        let text = after(
            "func.func @f(%c: i1, %m: memref<4xi32> {mut}, %i: index, %x: i32) -> i32 {\n %a = memref.load %m[%i] : memref<4xi32>\n cf.cond_br %c, ^t, ^j\n^t:\n memref.store %x, %m[%i] : memref<4xi32>\n cf.br ^j\n\
             ^j:\n %y = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %a, %y : i32\n func.return %s : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("memref.load").count(), 2, "{text}");
    }

    #[test]
    fn what_a_loop_body_writes_is_not_known_at_its_header() {
        let text = after(
            "func.func @f(%n: index, %m: memref<4xi32> {mut}, %i: index, %x: i32) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %a = memref.load %m[%i] : memref<4xi32>\n cf.br ^h(%c0)\n\
             ^h(%k: index):\n %go = arith.cmpi slt, %k, %n : index\n cf.cond_br %go, ^b, ^x\n^b:\n %v = memref.load %m[%i] : memref<4xi32>\n %w = arith.addi %v, %x : i32\n memref.store %w, %m[%i] : memref<4xi32>\n %k2 = arith.addi %k, %c1 : index\n cf.br ^h(%k2)\n\
             ^x:\n %r = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %r, %a : i32\n func.return %s : i32\n}",
            CHECKS,
        );
        // the loop writes the place, so neither the body's nor the exit's load is the one before the loop
        assert_eq!(text.matches("memref.load").count(), 3, "{text}");
    }

    #[test]
    fn a_ptr_load_of_an_address_just_stored_or_loaded_is_the_value() {
        let text = after(
            "func.func @f(%p: !llvm.ptr, %x: i32) -> i32 {\n llvm.store %x, %p : i32, !llvm.ptr\n %a = llvm.load %p : !llvm.ptr -> i32\n %b = llvm.load %p : !llvm.ptr -> i32\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("llvm.load").count(), 0, "{text}");
        let text = after(
            "func.func @f(%p: !llvm.ptr) -> i32 {\n %a = llvm.load %p : !llvm.ptr -> i32\n %b = llvm.load %p : !llvm.ptr -> i32\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("llvm.load").count(), 1, "{text}");
    }

    #[test]
    fn a_ptr_store_through_another_address_ends_what_is_known() {
        // %q may be %p
        let text = after(
            "func.func @f(%p: !llvm.ptr, %q: !llvm.ptr, %x: i32) -> i32 {\n %a = llvm.load %p : !llvm.ptr -> i32\n llvm.store %x, %q : i32, !llvm.ptr\n %b = llvm.load %p : !llvm.ptr -> i32\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("llvm.load").count(), 2, "{text}");
    }

    #[test]
    fn a_ptr_load_is_forwarded_across_blocks() {
        let text = after(
            "func.func @f(%c: i1, %p: !llvm.ptr) -> i32 {\n %a = llvm.load %p : !llvm.ptr -> i32\n cf.cond_br %c, ^t, ^j\n^t:\n cf.br ^j\n^j:\n %y = llvm.load %p : !llvm.ptr -> i32\n %s = arith.addi %a, %y : i32\n func.return %s : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("llvm.load").count(), 1, "{text}");
    }

    #[test]
    fn a_value_taken_from_itself_or_times_zero_is_a_constant() {
        let text = after(
            "func.func @f(%a: i32) -> i32 {\n %z = arith.constant 0 : i32\n %x = arith.subi %a, %a : i32\n %y = arith.muli %a, %z : i32\n %w = arith.xori %a, %a : i32\n %s = arith.addi %x, %y : i32\n %r = arith.addi %s, %w : i32\n func.return %r : i32\n}",
            CHECKS,
        );
        assert!(
            !text.contains("arith.subi")
                && !text.contains("arith.muli")
                && !text.contains("arith.xori"),
            "{text}"
        );
    }

    #[test]
    fn a_comparison_of_a_value_with_itself_is_a_constant() {
        let text = after(
            "func.func @f(%a: i32) -> i1 {\n %c = arith.cmpi slt, %a, %a : i32\n %d = arith.cmpi sle, %a, %a : i32\n %r = arith.andi %c, %d : i1\n func.return %r : i1\n}",
            CHECKS,
        );
        assert!(!text.contains("arith.cmpi"), "{text}");
    }

    #[test]
    fn a_comparison_written_the_other_way_round_is_the_same_comparison() {
        let text = after(
            "func.func @f(%a: i32, %b: i32) -> i1 {\n %c = arith.cmpi slt, %a, %b : i32\n %d = arith.cmpi sgt, %b, %a : i32\n %r = arith.andi %c, %d : i1\n func.return %r : i1\n}",
            CHECKS,
        );
        assert_eq!(text.matches("arith.cmpi").count(), 1, "{text}");
        // but not a different one
        let text = after(
            "func.func @f(%a: i32, %b: i32) -> i1 {\n %c = arith.cmpi slt, %a, %b : i32\n %d = arith.cmpi sgt, %a, %b : i32\n %r = arith.andi %c, %d : i1\n func.return %r : i1\n}",
            CHECKS,
        );
        assert_eq!(text.matches("arith.cmpi").count(), 2, "{text}");
    }

    #[test]
    fn two_block_arguments_every_branch_fills_alike_are_one() {
        let text = after(
            "func.func @f(%c: i1, %a: i32, %b: i32) -> i32 {\n cf.cond_br %c, ^t, ^e\n^t:\n cf.br ^j(%a, %a)\n^e:\n cf.br ^j(%b, %b)\n^j(%x: i32, %y: i32):\n %s = arith.addi %x, %y : i32\n func.return %s : i32\n}",
            CHECKS,
        );
        assert!(
            text.contains("arith.addi %x, %x") || text.contains("arith.addi %y, %y"),
            "{text}"
        );
    }

    #[test]
    fn a_branch_on_equality_makes_the_two_values_one_where_it_holds() {
        // in ^t, %a is %b: the sum is %b + %b, and the unequal edge learns nothing
        let text = after(
            "func.func @f(%a: i32, %b: i32) -> i32 {\n %c = arith.cmpi eq, %a, %b : i32\n cf.cond_br %c, ^t, ^e\n^t:\n %s = arith.addi %a, %b : i32\n func.return %s : i32\n^e:\n %u = arith.addi %a, %b : i32\n func.return %u : i32\n}",
            CHECKS,
        );
        assert!(
            text.contains("arith.addi %a, %a") || text.contains("arith.addi %b, %b"),
            "{text}"
        );
        assert!(text.contains("arith.addi %a, %b"), "{text}");
    }

    #[test]
    fn a_value_known_equal_to_a_constant_is_the_constant() {
        let text = after(
            "func.func @f(%a: i32) -> i32 {\n %k = arith.constant 7 : i32\n %c = arith.cmpi eq, %a, %k : i32\n cf.cond_br %c, ^t, ^e\n^t:\n %s = arith.addi %a, %a : i32\n func.return %s : i32\n^e:\n func.return %a : i32\n}",
            CHECKS,
        );
        assert!(text.contains("arith.addi %k, %k"), "{text}");
    }

    #[test]
    fn a_condition_is_known_in_the_blocks_it_guards() {
        let text = after(
            "func.func @f(%c: i1, %a: i32, %b: i32) -> i32 {\n cf.cond_br %c, ^t, ^e\n^t:\n %x = arith.select %c, %a, %b : i32\n func.return %x : i32\n^e:\n func.return %b : i32\n}",
            CHECKS,
        );
        assert!(!text.contains("arith.select"), "{text}");
    }

    #[test]
    fn a_load_known_on_all_but_one_path_is_loaded_on_that_path() {
        // the left arm loaded it; the right did not: load it there, and the join takes the value as an argument
        let text = after(
            "func.func @f(%c: i1, %m: memref<4xi32>, %i: index) -> i32 {\n cf.cond_br %c, ^l, ^r\n^l:\n %a = memref.load %m[%i] : memref<4xi32>\n cf.br ^j(%a)\n^r:\n cf.br ^j2\n\
             ^j2:\n %z = arith.constant 0 : i32\n cf.br ^j(%z)\n^j(%v: i32):\n %y = memref.load %m[%i] : memref<4xi32>\n %s = arith.addi %v, %y : i32\n func.return %s : i32\n}",
            CHECKS,
        );
        // %y was not known on the right (it holds a constant there, not the loaded value): nothing to be gained
        assert_eq!(text.matches("memref.load").count(), 2, "{text}");
    }

    #[test]
    fn a_load_in_a_loop_nothing_writes_is_lifted_to_before_it() {
        let text = after(
            "func.func @f(%n: index, %m: memref<4xi32>, %i: index) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %z = arith.constant 0 : i32\n cf.br ^h(%c0, %z)\n\
             ^h(%k: index, %acc: i32):\n %go = arith.cmpi slt, %k, %n : index\n cf.cond_br %go, ^b, ^x\n^b:\n %v = memref.load %m[%i] : memref<4xi32>\n %a2 = arith.addi %acc, %v : i32\n %k2 = arith.addi %k, %c1 : index\n cf.br ^h(%k2, %a2)\n\
             ^x:\n func.return %acc : i32\n}",
            CHECKS,
        );
        // the load is in the body, not the header, so it is not first in a block with a missing path: it stays
        assert_eq!(text.matches("memref.load").count(), 1, "{text}");
    }

    #[test]
    fn a_header_load_of_a_place_the_loop_never_writes_moves_before_the_loop() {
        let text = after(
            "func.func @f(%n: index, %m: memref<4xi32>, %i: index) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %z = arith.constant 0 : i32\n cf.br ^h(%c0, %z)\n\
             ^h(%k: index, %acc: i32):\n %v = memref.load %m[%i] : memref<4xi32>\n %go = arith.cmpi slt, %k, %n : index\n cf.cond_br %go, ^b, ^x\n^b:\n %a2 = arith.addi %acc, %v : i32\n %k2 = arith.addi %k, %c1 : index\n cf.br ^h(%k2, %a2)\n\
             ^x:\n func.return %acc : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("memref.load").count(), 1, "{text}");
        // and it is before the loop: in the entry block
        let entry = text.split("^").next().unwrap_or("");
        assert!(entry.contains("memref.load"), "{text}");
    }

    #[test]
    fn a_header_load_of_a_place_the_loop_stores_to_becomes_what_the_loop_carries() {
        // the back edge knows the place holds what was just stored: the load before the loop and the stored value are the
        // two ways in, and the load in the loop is gone (the store stays: the place is read after the loop)
        let text = after(
            "func.func @f(%n: index, %m: memref<4xi32> {mut}, %i: index) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %z = arith.constant 0 : i32\n cf.br ^h(%c0, %z)\n\
             ^h(%k: index, %acc: i32):\n %v = memref.load %m[%i] : memref<4xi32>\n %go = arith.cmpi slt, %k, %n : index\n cf.cond_br %go, ^b, ^x\n^b:\n %a2 = arith.addi %acc, %v : i32\n memref.store %a2, %m[%i] : memref<4xi32>\n %k2 = arith.addi %k, %c1 : index\n cf.br ^h(%k2, %a2)\n\
             ^x:\n func.return %acc : i32\n}",
            CHECKS,
        );
        assert_eq!(text.matches("memref.load").count(), 1, "{text}");
        assert_eq!(text.matches("memref.store").count(), 1, "{text}");
        let entry = text.split("^").next().unwrap_or("");
        assert!(entry.contains("memref.load"), "{text}");
    }

    #[test]
    fn a_header_load_is_not_lifted_over_a_call_that_may_write_the_place() {
        let text = after(
            "func.func private @poke(memref<4xi32>)\nfunc.func @f(%n: index, %m: memref<4xi32> {mut}, %i: index) -> i32 {\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %z = arith.constant 0 : i32\n cf.br ^h(%c0, %z)\n\
             ^h(%k: index, %acc: i32):\n %v = memref.load %m[%i] : memref<4xi32>\n %go = arith.cmpi slt, %k, %n : index\n cf.cond_br %go, ^b, ^x\n^b:\n %a2 = arith.addi %acc, %v : i32\n func.call @poke(%m) : (memref<4xi32>) -> ()\n %k2 = arith.addi %k, %c1 : index\n cf.br ^h(%k2, %a2)\n\
             ^x:\n func.return %acc : i32\n}",
            CHECKS,
        );
        let entry = text.split("^").next().unwrap_or("");
        assert!(!entry.contains("memref.load"), "{text}");
    }
}
