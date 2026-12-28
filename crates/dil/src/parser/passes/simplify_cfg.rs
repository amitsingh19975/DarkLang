//! `simplify-cfg`: blocks and branches that say nothing are removed.
//!
//! Over each function body, until nothing changes:
//!
//! - a `cf.cond_br` on a constant, or with the same target and arguments both ways, is a `cf.br`;
//! - a block no branch leads to goes (with what it holds);
//! - a block that only branches on (`^b: cf.br ^c(%x)`, no arguments of its own) is skipped: what
//!   branched to it branches to `^c`;
//! - a block that is entered by one branch only, from a block that ends in that `cf.br`, is merged
//!   into it: its arguments become what the branch passed, and its ops follow the ones before.
//!
//! The entry block never goes and is never merged into another.

use ahash::{AHashMap, AHashSet};

use crate::parser::{
    ir::{
        attr::AttrValue,
        value::ValueDef,
        context::Context,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        op::RegionKind,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place, ShardFactory},
    rewrite::Matchers,
};

#[derive(Clone, Copy, Default)]
pub struct SimplifyCfgPass;

/// Rounds over a region: a merge can make another possible.
const MAX_ROUNDS: usize = 64;

impl Pass for SimplifyCfgPass {
    fn name(&self) -> &'static str {
        "simplify-cfg"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn shard_factory(&mut self, _module: &Module) -> Option<ShardFactory> {
        Some(std::sync::Arc::new(|| Box::new(SimplifyCfgPass)))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        use dark_lang_adt::sync_bump::ArenaVec;
        let scratch = cx.scratch();
        let mut regions = ArenaVec::new_in(scratch);
        {
            let module = cx.module();
            let eligible = |r: RegionId| {
                let reg = module.region(r);
                matches!(reg.kind, RegionKind::SsaCfg | RegionKind::Callable)
                    && !reg.blocks.is_empty()
                    && worth_a_look(module, r)
            };
            if target == module.root {
                for (r, _) in module.regions.iter() {
                    if eligible(r) {
                        regions.push(r);
                    }
                }
            } else {
                for op in ops_under(module, target) {
                    for &r in &module.op(op).regions {
                        if eligible(r) {
                            regions.push(r);
                        }
                    }
                }
            }
        }
        if regions.is_empty() {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut ed = cx.edit()?;
        let mut changes = 0u64;
        for &region in regions.as_slice() {
            if !ed.module().regions.contains(region) {
                continue;
            }
            let parent = ed.module().region(region).parent;
            if !parent.is_valid() || !ed.module().ops.contains(parent) {
                continue;
            }
            changes += simplify_region(&mut ed, ctx, region);
        }
        cx.stat("rounds", changes);
        Ok(())
    }
}

/// Cleans up one region until nothing changes, and returns how many rounds changed something.
pub(crate) fn simplify_region(ed: &mut Editor<'_>, ctx: &Context, region: RegionId) -> u64 {
    let mut rounds = 0;
    for _ in 0..MAX_ROUNDS {
        let did = flatten_single_block_exec_regions(ed, region)
            | fold_branches(ed, ctx, region)
            | thread_jumps(ed, ctx, region)
            | remove_unreachable(ed, region)
            | skip_forwarding(ed, region)
            | merge_chains(ed, region);
        if !did {
            break;
        }
        rounds += 1;
    }
    rounds
}

/// Whether `op` is a single-block `scf.execute_region` with 0 block args ending in `scf.yield`.
fn is_trivially_flattenable_exec_region(module: &Module, op: OpId) -> bool {
    use crate::parser::ir::dialect::op_id::ScfOp;
    let d = module.op(op);
    if d.op_id != ScfOp::EXECUTE_REGION || d.regions.len() != 1 {
        return false;
    }
    let reg = module.region(d.regions[0]);
    if reg.blocks.len() != 1 {
        return false;
    }
    let blk = reg.blocks[0];
    if !module.block(blk).args.is_empty() {
        return false;
    }
    let tail = module.block_tail(blk);
    tail.is_valid()
        && module.op(tail).op_id == ScfOp::YIELD
        && module.op(tail).operands.len() == d.results.len()
}

/// Flattens single-block `scf.execute_region` ops (e.g. from `#ir { ... }` blocks) directly into
/// their enclosing block so `vrp`, `gvn`, `simplify`, `hl-egraph`, and `licm` see their ops directly.
fn flatten_single_block_exec_regions(ed: &mut Editor<'_>, region: RegionId) -> bool {
    let mut changed = false;
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    for blk in blocks {
        let ops: Vec<OpId> = ed.module().block_ops(blk).collect();
        for op in ops {
            if !ed.module().ops.contains(op) || ed.module().op(op).parent != blk {
                continue;
            }
            if !is_trivially_flattenable_exec_region(ed.module(), op) {
                continue;
            }
            let (body_ops, pairs) = {
                let m = ed.module();
                let d = m.op(op);
                let inner_blk = m.region(d.regions[0]).blocks[0];
                let inner_ops: Vec<OpId> = m.block_ops(inner_blk).collect();
                let last = *inner_ops.last().unwrap();
                let ld = m.op(last);
                let pairs: Vec<(ValueId, ValueId)> = d
                    .results
                    .iter()
                    .zip(ld.operands.iter())
                    .map(|(&(res, _), u)| (res, u.value))
                    .collect();
                (inner_ops[..inner_ops.len() - 1].to_vec(), pairs)
            };
            for inner_op in body_ops {
                ed.move_before(inner_op, op);
            }
            for (res, val) in pairs {
                ed.replace_all_uses(res, val);
            }
            ed.erase_op(op);
            changed = true;
        }
    }
    changed
}

/// Whether the region has more than one block, a conditional branch to fold, or a single-block `scf.execute_region`.
fn worth_a_look(module: &Module, region: RegionId) -> bool {
    let blocks = &module.region(region).blocks;
    blocks.len() > 1
        || blocks.first().is_some_and(|&b| {
            let tail = module.block_tail(b);
            (tail.is_valid()
                && module.op(tail).op_id == crate::parser::ir::dialect::op_id::CfOp::COND_BR)
                || module
                    .block_ops(b)
                    .any(|op| is_trivially_flattenable_exec_region(module, op))
        })
}

fn name(module: &Module, op: OpId) -> &'static str {
    module.op_name(op)
}

fn args_of(module: &Module, op: OpId, succ: usize) -> Vec<ValueId> {
    module.op(op).successors[succ]
        .args
        .iter()
        .map(|u| u.value)
        .collect()
}

/// The branches to each block: the op and which of its successors.
fn predecessors(module: &Module, region: RegionId) -> AHashMap<BlockId, Vec<(OpId, usize)>> {
    let mut into: AHashMap<BlockId, Vec<(OpId, usize)>> = AHashMap::new();
    for &b in &module.region(region).blocks {
        let tail = module.block_tail(b);
        if tail.is_valid() {
            for (i, s) in module.op(tail).successors.iter().enumerate() {
                into.entry(s.block).or_default().push((tail, i));
            }
        }
    }
    into
}

/// The tags of a constant `true` that guards a check a build may leave out.
pub(crate) const CHECK_GUARDS: [&str; 2] = ["safetyCheck", "contractCheck"];

fn is_check_guard(module: &Module, ctx: &Context, cond: ValueId) -> bool {
    let ValueDef::OpResult { op } = module.value(cond).def else { return false };
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else { return false };
    items.iter().any(|(k, _)| CHECK_GUARDS.contains(&module.get_string(*k)))
}

/// `cf.cond_br` on a constant, or with one target and one list of arguments, is `cf.br`.
fn fold_branches(ed: &mut Editor<'_>, ctx: &Context, region: RegionId) -> bool {
    let mut did = false;
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    for b in blocks {
        let tail = ed.module().block_tail(b);
        if !tail.is_valid() || name(ed.module(), tail) != "cf.cond_br" {
            continue;
        }
        let module = ed.module();
        if module.op(tail).successors.len() != 2 || module.op(tail).operands.is_empty() {
            continue;
        }
        let cond = module.op(tail).operands[0].value;
        let m = Matchers::new(module, ctx);
        // (a guard `strip-checks` has yet to switch off reads `true`: folding it now would keep what it guards)
        let taken = match m.const_bool(cond).filter(|_| !is_check_guard(module, ctx, cond)) {
            Some(true) => Some(0),
            Some(false) => Some(1),
            None => {
                let (a, c) = (
                    &module.op(tail).successors[0],
                    &module.op(tail).successors[1],
                );
                let same = a.block == c.block
                    && a.args.len() == c.args.len()
                    && a.args.iter().zip(&c.args).all(|(x, y)| x.value == y.value);
                same.then_some(0)
            }
        };
        let Some(which) = taken else { continue };
        let (target, args) = (
            module.op(tail).successors[which].block,
            args_of(module, tail, which),
        );
        ed.create_op_at(
            ctx,
            Place::Before(tail),
            "cf.br",
            &[],
            &[],
            &[],
            &[(target, &args)],
        );
        ed.erase_op(tail);
        did = true;
    }
    did
}

/// Evaluates an `arith.cmpi` predicate on two known integer constants.
fn eval_cmpi_const(pred: &str, a: i128, b: i128) -> Option<bool> {
    Some(match pred {
        "eq" => a == b,
        "ne" => a != b,
        "slt" => a < b,
        "sle" => a <= b,
        "sgt" => a > b,
        "sge" => a >= b,
        "ult" => (a as u128) < (b as u128),
        "ule" => (a as u128) <= (b as u128),
        "ugt" => (a as u128) > (b as u128),
        "uge" => (a as u128) >= (b as u128),
        _ => return None,
    })
}

/// Jump-threading of constant / variant-tag PHIs: when a non-entry block only branches on one
/// of its block arguments (`cf.cond_br %arg`, `arith.cmpi %arg, const; cf.cond_br`, or
/// `cf.switch %arg`), any predecessor passing a constant for that argument is retargeted
/// directly to the taken successor (substituting block arguments along the edge).
fn thread_jumps(ed: &mut Editor<'_>, ctx: &Context, region: RegionId) -> bool {
    enum BranchKind {
        CondArg { arg_idx: usize },
        CmpConst { arg_idx: usize, pred: String, rhs: i128, swapped: bool },
        SwitchArg { arg_idx: usize, cases: Vec<i128> },
    }

    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    if blocks.len() <= 1 {
        return false;
    }

    let preds = predecessors(ed.module(), region);
    let mut did = false;

    for &join in blocks.iter().skip(1) {
        let Some(incoming) = preds.get(&join) else {
            continue;
        };
        if incoming.is_empty() {
            continue;
        }
        let plan = {
            let m = ed.module();
            let join_args = &m.block(join).args;
            if join_args.is_empty() {
                continue;
            }
            let ops: Vec<OpId> = m.block_ops(join).collect();
            let Some(&tail) = ops.last() else { continue };
            let tname = name(m, tail);
            let matchers = Matchers::new(m, ctx);

            let kind = if ops.len() == 1 && tname == "cf.cond_br" {
                let d = m.op(tail);
                if d.operands.len() != 1 || d.successors.len() != 2 {
                    continue;
                }
                let cond = d.operands[0].value;
                let Some(arg_idx) = join_args.iter().position(|&a| a == cond) else {
                    continue;
                };
                BranchKind::CondArg { arg_idx }
            } else if ops.len() == 2 && tname == "cf.cond_br" && name(m, ops[0]) == "arith.cmpi" {
                let cmp = ops[0];
                let cd = m.op(cmp);
                let td = m.op(tail);
                if cd.operands.len() != 2
                    || cd.results.len() != 1
                    || td.operands.len() != 1
                    || td.successors.len() != 2
                    || td.operands[0].value != cd.results[0].0
                {
                    continue;
                }
                let Some(pred) = (match matchers.attr(cmp, "predicate") {
                    Some(crate::parser::ir::attr::AttrValue::Str(s, _)) => Some(m.get_string(*s)),
                    _ => None,
                }) else {
                    continue;
                };
                let (lhs, rhs) = (cd.operands[0].value, cd.operands[1].value);
                if let Some(arg_idx) = join_args.iter().position(|&a| a == lhs)
                    && let Some(c) = matchers.const_int(rhs)
                {
                    BranchKind::CmpConst { arg_idx, pred: pred.to_owned(), rhs: c, swapped: false }
                } else if let Some(arg_idx) = join_args.iter().position(|&a| a == rhs)
                    && let Some(c) = matchers.const_int(lhs)
                {
                    BranchKind::CmpConst { arg_idx, pred: pred.to_owned(), rhs: c, swapped: true }
                } else {
                    continue;
                }
            } else if ops.len() == 1 && tname == "cf.switch" {
                let d = m.op(tail);
                if d.operands.len() != 1 || d.successors.len() < 2 {
                    continue;
                }
                let flag = d.operands[0].value;
                let Some(arg_idx) = join_args.iter().position(|&a| a == flag) else {
                    continue;
                };
                let cases: Option<Vec<i128>> = match matchers.attr(tail, "case_values") {
                    Some(
                        crate::parser::ir::attr::AttrValue::List(vs, _)
                        | crate::parser::ir::attr::AttrValue::DenseArray { values: vs, .. },
                    ) => vs
                        .iter()
                        .map(|v| match v {
                            crate::parser::ir::attr::AttrValue::Int(id, _) => m.get_int(*id),
                            _ => None,
                        })
                        .collect(),
                    _ => None,
                };
                let Some(cases) = cases else { continue };
                if cases.len() + 1 != d.successors.len() {
                    continue;
                }
                BranchKind::SwitchArg { arg_idx, cases }
            } else {
                continue;
            };

            // Jump-threading bypasses `join`, so `join` may no longer dominate `dest_blk`.
            // Require that EVERY use of every block argument of `join` lives strictly inside `join`
            // (never referenced directly by ops in `dest_blk` or other downstream blocks, e.g. loop bodies).
            let args_local_to_join = join_args
                .iter()
                .all(|&a| ed.uses().uses_of(a).iter().all(|u| m.op(u.op).parent == join));
            if !args_local_to_join {
                continue;
            }
            // Every successor argument of `tail` must be either one of `join`'s block arguments
            // or defined strictly outside `join` (never `ops[0]`).
            let succs: Vec<(BlockId, Vec<ValueId>)> = m
                .op(tail)
                .successors
                .iter()
                .map(|s| (s.block, s.args.iter().map(|u| u.value).collect()))
                .collect();
            let ops_set: AHashSet<OpId> = ops.iter().copied().collect();
            let valid_args = succs.iter().all(|(_, args)| {
                args.iter().all(|&v| {
                    join_args.contains(&v)
                        || !matches!(
                            m.value(v).def,
                            crate::parser::ir::value::ValueDef::OpResult { op } if ops_set.contains(&op)
                        )
                })
            });
            if !valid_args {
                continue;
            }
            (kind, join_args.to_vec(), succs)
        };

        let (kind, join_args, succs) = plan;
        for &(pred_term, succ_idx) in incoming {
            if !ed.module().ops.contains(pred_term) {
                continue;
            }
            // Skip self-edges from `join` itself.
            if ed.module().op(pred_term).parent == join {
                continue;
            }
            let pred_args = {
                let m = ed.module();
                if succ_idx >= m.op(pred_term).successors.len()
                    || m.op(pred_term).successors[succ_idx].block != join
                {
                    continue;
                }
                args_of(m, pred_term, succ_idx)
            };
            let chosen_succ: Option<usize> = {
                let m = ed.module();
                let matchers = Matchers::new(m, ctx);
                match &kind {
                    BranchKind::CondArg { arg_idx } => pred_args
                        .get(*arg_idx)
                        .and_then(|&v| matchers.const_bool(v))
                        .map(|b| if b { 0 } else { 1 }),
                    BranchKind::CmpConst { arg_idx, pred, rhs, swapped } => pred_args
                        .get(*arg_idx)
                        .and_then(|&v| matchers.const_int(v))
                        .and_then(|lhs| {
                            let (a, b) = if *swapped { (*rhs, lhs) } else { (lhs, *rhs) };
                            eval_cmpi_const(pred, a, b)
                        })
                        .map(|b| if b { 0 } else { 1 }),
                    BranchKind::SwitchArg { arg_idx, cases } => pred_args
                        .get(*arg_idx)
                        .and_then(|&v| matchers.const_int(v))
                        .map(|val| {
                            cases
                                .iter()
                                .position(|&c| c == val)
                                .map_or(0, |i| i + 1)
                        }),
                }
            };
            let Some(chosen) = chosen_succ else { continue };
            let (dest_blk, ref dest_args) = succs[chosen];
            if dest_blk == join {
                continue;
            }
            let mut mapped_args = Vec::with_capacity(dest_args.len());
            let mut ok = true;
            for &v in dest_args {
                if let Some(pos) = join_args.iter().position(|&a| a == v) {
                    if let Some(&pv) = pred_args.get(pos) {
                        mapped_args.push(pv);
                    } else {
                        ok = false;
                        break;
                    }
                } else {
                    mapped_args.push(v);
                }
            }
            if ok {
                ed.retarget_successor(pred_term, succ_idx, dest_blk, &mapped_args);
                did = true;
            }
        }
    }
    did
}

/// Erases the blocks that cannot be reached from the first one.
fn remove_unreachable(ed: &mut Editor<'_>, region: RegionId) -> bool {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    let Some(&entry) = blocks.first() else {
        return false;
    };
    let mut seen: AHashSet<BlockId> = AHashSet::new();
    let mut work = vec![entry];
    while let Some(b) = work.pop() {
        if !seen.insert(b) {
            continue;
        }
        let tail = ed.module().block_tail(b);
        if tail.is_valid() {
            work.extend(ed.module().op(tail).successors.iter().map(|s| s.block));
        }
    }
    let dead: Vec<BlockId> = blocks
        .iter()
        .copied()
        .filter(|b| !seen.contains(b))
        .collect();
    if dead.is_empty() {
        return false;
    }
    // terminators first: they hold the uses of block arguments and of values from other dead blocks
    for &b in &dead {
        let tail = ed.module().block_tail(b);
        if tail.is_valid() {
            ed.erase_op(tail);
        }
    }
    // then the ops nothing uses, until none is left
    loop {
        let mut erased = false;
        for &b in &dead {
            let ops: Vec<OpId> = ed.module().block_ops(b).collect();
            for op in ops.into_iter().rev() {
                let unused = ed
                    .module()
                    .op(op)
                    .results
                    .iter()
                    .all(|(r, _)| !ed.uses().has_uses(*r));
                if unused {
                    ed.erase_op(op);
                    erased = true;
                }
            }
        }
        if !erased {
            break;
        }
    }
    let gone: Vec<BlockId> = dead
        .into_iter()
        .filter(|&b| {
            let block = ed.module().block(b);
            !block.head.is_valid() && block.args.iter().all(|a| !ed.uses().has_uses(*a))
        })
        .collect();
    ed.erase_blocks(&gone);
    !gone.is_empty()
}

/// A block of one `cf.br` and no arguments is skipped by what branches to it.
fn skip_forwarding(ed: &mut Editor<'_>, region: RegionId) -> bool {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    let mut did = false;
    // made once and kept as branches move: making it per block is quadratic in a long chain of tests
    let mut into = predecessors(ed.module(), region);
    for &b in blocks.iter().skip(1) {
        let module = ed.module();
        let (head, tail) = (module.block(b).head, module.block(b).tail);
        if !head.is_valid()
            || head != tail
            || name(module, head) != "cf.br"
            || !module.block(b).args.is_empty()
        {
            continue;
        }
        let (next, args) = (
            module.op(head).successors[0].block,
            args_of(module, head, 0),
        );
        if next == b {
            continue;
        }
        for (op, i) in into.remove(&b).unwrap_or_default() {
            if op == head {
                continue;
            }
            ed.retarget_successor(op, i, next, &args);
            into.entry(next).or_default().push((op, i));
            did = true;
        }
    }
    did
}

/// A block entered by one `cf.br` only is part of the block that ends in it.
fn merge_chains(ed: &mut Editor<'_>, region: RegionId) -> bool {
    let blocks: Vec<BlockId> = ed.module().region(region).blocks.to_vec();
    // the edges name branch ops, which stay the same when they move to another block: one map serves every merge
    let into = predecessors(ed.module(), region);
    // the blocks merged away: empty, and erased together at the end
    let mut gone = Vec::new();
    for &b in blocks.iter().skip(1) {
        let Some([(branch, 0)]) = into.get(&b).map(Vec::as_slice) else {
            continue;
        };
        let branch = *branch;
        let module = ed.module();
        let from = module.op(branch).parent;
        if name(module, branch) != "cf.br" || from == b || module.op(branch).successors.len() != 1 {
            continue;
        }
        let args = args_of(module, branch, 0);
        let params: Vec<ValueId> = module.block(b).args.to_vec();
        if params.len() != args.len() {
            continue;
        }
        for (&param, &value) in params.iter().zip(&args) {
            ed.replace_all_uses(param, value);
        }
        let ops: Vec<OpId> = ed.module().block_ops(b).collect();
        for op in ops {
            ed.move_before(op, branch);
        }
        ed.erase_op(branch);
        gone.push(b);
    }
    ed.erase_blocks(&gone);
    !gone.is_empty()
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

    const CHECKED: &str = "simplify-cfg, verify-structure, verify-types";

    #[test]
    fn an_identity_is_folded_for_any_integer_and_for_index() {
        let src = "func.func @f(%x: i32, %i: index) -> index {\n %z = arith.constant 0 : i32\n %o = arith.constant 1 : index\n %zi = arith.constant 0 : index\n \
            %a = arith.addi %x, %z : i32\n %b = arith.muli %i, %o : index\n %c = arith.addi %zi, %b : index\n %d = arith.muli %a, %z : i32\n %e = arith.shli %c, %zi : index\n func.return %e : index\n}";
        let text = after(src, "simplify, verify-structure, verify-types");
        // x + 0, i * 1, 0 + i, (x*0 is 0, unused), i << 0: all gone
        assert!(
            !text.contains("arith.addi")
                && !text.contains("arith.muli")
                && !text.contains("arith.shli"),
            "{text}"
        );
        assert!(text.contains("func.return %i : index"), "{text}");
    }

    #[test]
    fn a_chain_of_blocks_is_one_block() {
        let src = "func.func @f(%x: i32) -> i32 {\n cf.br ^a(%x : i32)\n^a(%y: i32):\n %z = arith.addi %y, %y : i32\n cf.br ^b(%z : i32)\n^b(%w: i32):\n func.return %w : i32\n}";
        let text = after(src, CHECKED);
        assert!(
            !text.contains("cf.br") && !text.contains("^a") && !text.contains("^b"),
            "{text}"
        );
        assert!(text.contains("arith.addi %x, %x"), "{text}");
    }

    #[test]
    fn a_constant_condition_takes_one_way_and_the_other_block_goes() {
        let src = "func.func @f(%x: i32) -> i32 {\n %t = arith.constant true\n cf.cond_br %t, ^yes, ^no\n^yes:\n func.return %x : i32\n^no:\n %z = arith.addi %x, %x : i32\n func.return %z : i32\n}";
        let text = after(src, CHECKED);
        assert!(
            !text.contains("cond_br") && !text.contains("^no") && !text.contains("arith.addi"),
            "{text}"
        );
    }

    #[test]
    fn a_block_that_only_branches_on_is_skipped() {
        let src = "func.func @f(%c: i1, %x: i32, %y: i32) -> i32 {\n cf.cond_br %c, ^hop, ^other\n^hop:\n cf.br ^end(%x : i32)\n^other:\n cf.br ^end(%y : i32)\n^end(%r: i32):\n func.return %r : i32\n}";
        let text = after(src, CHECKED);
        assert!(!text.contains("^hop") && !text.contains("^other"), "{text}");
        assert!(text.contains("cf.cond_br %c, ^end(%x"), "{text}");
    }

    #[test]
    fn a_loop_keeps_its_shape() {
        let src = "func.func @f(%n: i32) -> i32 {\n %z = arith.constant 0 : i32\n cf.br ^head(%z : i32)\n^head(%i: i32):\n %go = arith.cmpi slt, %i, %n : i32\n cf.cond_br %go, ^body, ^done\n^body:\n %one = arith.constant 1 : i32\n %next = arith.addi %i, %one : i32\n cf.br ^head(%next : i32)\n^done:\n func.return %i : i32\n}";
        let text = after(src, CHECKED);
        // the entry is merged into nothing and the header keeps its two ways in
        assert!(
            text.contains("^head") && text.matches("cf.cond_br").count() == 1,
            "{text}"
        );
    }

    #[test]
    fn a_block_nothing_leads_to_goes_with_what_it_holds() {
        let src = "func.func @f(%x: i32) -> i32 {\n func.return %x : i32\n^dead(%y: i32):\n %z = arith.addi %y, %y : i32\n cf.br ^dead(%z : i32)\n}";
        let text = after(src, CHECKED);
        assert!(
            !text.contains("^dead") && !text.contains("arith.addi"),
            "{text}"
        );
    }

    #[test]
    fn the_lowered_chain_of_a_call_is_tidied() {
        let src = "func.func @leaf(%x: i32) -> i32 attributes {inline} {\n %y = arith.addi %x, %x : i32\n func.return %y : i32\n}\n\
            func.func @main(%a: i32) -> i32 {\n %b = func.call @leaf(%a) : (i32) -> i32\n func.return %b : i32\n}";
        let text = after(src, "inline, simplify-cfg, verify-structure, verify-types");
        let main = &text[text.find("@main").unwrap()..];
        assert!(
            !main.contains("cf.br") && !main.contains("func.call"),
            "{text}"
        );
    }

    #[test]
    fn variant_tag_phi_threads_directly_to_matching_arm() {
        let src = "\
func.func @dispatch(%flag: i1, %a: i64, %b: i64) -> i64 {
  %t0 = arith.constant 0 : i8
  %t1 = arith.constant 1 : i8
  cf.cond_br %flag, ^make_some, ^make_none
^make_some:
  cf.br ^join(%t1, %a : i8, i64)
^make_none:
  cf.br ^join(%t0, %b : i8, i64)
^join(%tag: i8, %v: i64):
  %is_some = arith.cmpi eq, %tag, %t1 : i8
  cf.cond_br %is_some, ^on_some(%v : i64), ^on_none
^on_some(%x: i64):
  %r = arith.addi %x, %x : i64
  func.return %r : i64
^on_none:
  %z = arith.constant 0 : i64
  func.return %z : i64
}";
        let text = after(src, CHECKED);
        assert!(
            !text.contains("^join") && !text.contains("arith.cmpi"),
            "variant tag PHI should jump-thread and eliminate ^join:\n{text}"
        );
        assert_eq!(text.matches("cf.cond_br").count(), 1, "{text}");
    }
}
