//! Promotion of stack slots to SSA values (`mem2reg`).
//!
//! An `mem.alloca` whose address never escapes is just a mutable variable, and
//! its loads and stores can be replaced by ordinary SSA dataflow. Where control
//! flow merges two different stored values, the merge needs a phi — and this IR
//! spells phis as **block arguments**, so promotion inserts a block argument and
//! threads the incoming value onto every predecessor's `^label(...)` reference.
//!
//! ```text
//! ^entry:                              ^entry:
//!   %p = mem.alloca : !ptr(!i32)
//!   mem.store %p, %a
//!   ctrl.cond_br %c, ^t, ^f       =>     ctrl.cond_br %c, ^t(%a), ^f(%a)
//! ^t:
//!   mem.store %p, %b
//!   ctrl.br ^join                        ctrl.br ^join(%b)
//! ^join:                               ^join(%v: !i32):
//!   %v = mem.load %p                     ; %v is now the block argument
//! ```
//!
//! Phi placement is the textbook one: the **iterated dominance frontier** of the
//! blocks that store to the slot, via [`DomTree::idf`]. Renaming is a preorder
//! walk of the dominator tree carrying the current definition.
//!
//! # Restrictions, and why each exists
//!
//! - **Entry-block allocas only.** An `mem.alloca` inside a loop allocates fresh
//!   storage every iteration, so a load before that iteration's store must read
//!   undefined memory — not the previous iteration's value, which is what
//!   threading a value around the back edge would produce. Restricting to the
//!   entry block is what makes "the slot has one lifetime" true.
//! - **No escapes.** The pointer may appear only as the address of a plain
//!   `mem.load` / `mem.store`. Anywhere else (a call argument, a return, a
//!   branch argument, or as the *value* stored into another slot) it could be
//!   read through an alias this pass cannot see.
//! - **Unindexed access only.** `mem.load %m[%i]` addresses an element, not the
//!   whole slot.
//! - **No undefined reads.** If any load can be reached without a preceding
//!   store, the slot is left alone. Promoting it would require materializing an
//!   undef value, and this IR has no undef op.
//!
//! Anything rejected keeps its `mem.alloca` and stays in memory; rejection is
//! never a correctness risk, only a missed optimization.

use ahash::{AHashMap, AHashSet};
use dark_lang_adt::dom_tree::{Cfg, DomTree, NodeIndex};
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{
        context::Context,
        ids::{BlockId, OpId, RegionId, TypeId, ValueId},
        module::Module,
        op::RegionKind,
        operand::Operand,
        types::Type,
    },
    dialect::RegionExecution,
    op_flags::OpFlags,
    pass::{
        Pass, PassResult, PassSession,
        dominance::{CfgNode, RegionCfg},
    },
    rewrite::{Rewriter, use_def::for_each_ssa_use},
};

pub struct Mem2RegPass;

/// Where the value of a slot comes from at some program point.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Def {
    /// A value that was stored.
    Value(ValueId),
    /// The block argument this pass will add to `BlockId`.
    Arg(BlockId),
    /// The result this pass will add to a region-carrying op, carrying a
    /// definition made inside one of its regions back out to the parent.
    Result(OpId),
}

/// A fully-checked promotion, ready to apply. Nothing here is speculative: if a
/// plan exists, every load has a definition and every merge point has a value.
struct Plan {
    alloca: OpId,
    /// Type held in the slot — the block arguments' type.
    pointee: TypeId,
    /// The slot's source name, reused for the block arguments so the dump stays
    /// readable.
    name: IdentifierId,
    /// Blocks that need a new argument (the iterated dominance frontier).
    arg_blocks: Vec<BlockId>,
    /// `(predecessor, successor label, value to pass)`.
    edges: Vec<(BlockId, IdentifierId, Def)>,
    /// Loads to replace, with the definition each one reads.
    loads: Vec<(OpId, Def)>,
    /// Stores to erase.
    stores: Vec<OpId>,
    /// Region-carrying ops that must grow a result, in the order they are
    /// created (a nested op's result may feed an outer one).
    results: Vec<OpId>,
    /// `(yield terminator, definition it must hand back)` — the operand each
    /// yielding terminator gains so its op's new result has a value on every
    /// path out of the region.
    yields: Vec<(OpId, Def)>,
}

impl Pass for Mem2RegPass {
    fn name(&self) -> &'static str {
        "mem2reg"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        let Some(blocks) = ({
            let module = session.module();
            let Some(function) = module.op_func(target) else {
                return Ok(());
            };
            let region = function.body;
            if !region.is_valid() {
                return Ok(()); // forward declaration
            }
            let region_data = module.region(region);
            if !matches!(region_data.kind, RegionKind::SsaCfg | RegionKind::Callable)
                || region_data.blocks.is_empty()
            {
                return Ok(());
            }
            Some(region_data.blocks.clone())
        }) else {
            return Ok(());
        };

        // One slot at a time, re-planning after each. A promotion erases loads
        // and rewrites their uses, so a plan built against the older module can
        // name values that no longer exist — re-deriving is cheaper to reason
        // about than patching plans, and the candidate count per function is
        // small.
        while let Some(plan) = {
            let module = session.module();
            next_plan(module, session.ctx(), &blocks)
        } {
            apply(plan, session.rewriter());
        }
        Ok(())
    }
}

/// Find the first slot in the entry block that can be promoted.
fn next_plan(module: &Module, ctx: &Context, blocks: &[BlockId]) -> Option<Plan> {
    let entry = *blocks.first()?;
    for op in module.block_ops(entry) {
        let Some((ptr, pointee)) = slot_of(module, ctx, op) else {
            continue;
        };
        let Some(uses) = collect_uses(module, blocks, ptr) else {
            continue; // escapes
        };
        if let Some(plan) = plan(module, ctx, op, ptr, pointee, &uses, blocks) {
            return Some(plan);
        }
    }
    None
}

/// The pointer value and pointee type of an `mem.alloca` with a static size.
fn slot_of(module: &Module, ctx: &Context, op: OpId) -> Option<(ValueId, TypeId)> {
    let data = module.op(op);
    if module.get_string(data.op_name) != "mem.alloca" {
        return None;
    }
    // Operands on an alloca are dynamic extents — a variable-length slot is not
    // a single SSA value.
    if !data.operands.is_empty() {
        return None;
    }
    let &ptr = data.results.first()?;
    match ctx.get_type(module.value(ptr).ty)? {
        Type::Ptr(pointee) => Some((ptr, *pointee)),
        _ => None,
    }
}

/// Every load and store of `ptr`, or `None` if the pointer escapes.
struct SlotUses {
    loads: AHashSet<OpId>,
    stores: AHashSet<OpId>,
    /// Regions that transitively contain one of the above, so the walk knows
    /// which region-carrying ops it must descend into and which it can ignore.
    touched: AHashSet<RegionId>,
}

/// Collect the slot's accesses across the body **and every nested region**,
/// returning `None` the moment the pointer is used as anything but the address
/// of a plain load or store.
fn collect_uses(module: &Module, blocks: &[BlockId], ptr: ValueId) -> Option<SlotUses> {
    let mut uses = SlotUses {
        loads: AHashSet::new(),
        stores: AHashSet::new(),
        touched: AHashSet::new(),
    };
    for &block in blocks {
        collect_in_block(module, block, ptr, &mut uses)?;
    }
    Some(uses)
}

fn collect_in_block(
    module: &Module,
    block: BlockId,
    ptr: ValueId,
    uses: &mut SlotUses,
) -> Option<()> {
    for op in module.block_ops(block) {
        let data = module.op(op);
        let name = module.get_string(data.op_name);
        let operands = &data.operands;

        // `%v = mem.load %p` — the whole slot, no index operands.
        if name == "mem.load"
            && operands.len() == 1
            && operands[0] == Operand::Ssa(ptr)
            && data.results.len() == 1
        {
            uses.loads.insert(op);
            mark_enclosing_regions(module, op, uses);
            continue;
        }
        // `mem.store %p, %v` — the address leads, the value is last. If `ptr` is
        // the *value* being stored it is escaping into memory, so fall through
        // to the escape scan below.
        if name == "mem.store"
            && operands.len() == 2
            && operands[0] == Operand::Ssa(ptr)
            && operands[1] != Operand::Ssa(ptr)
        {
            uses.stores.insert(op);
            mark_enclosing_regions(module, op, uses);
            continue;
        }

        // Any other mention of the pointer — a call argument, a return, a branch
        // argument list — is an alias this pass cannot follow. Note this is the
        // op's *own* operands; a region-carrying op naming the pointer directly
        // still escapes even though its regions are walked below.
        let mut escapes = false;
        for operand in operands {
            for_each_ssa_use(operand, &mut |value| {
                if value == ptr {
                    escapes = true;
                }
            });
        }
        if escapes {
            return None;
        }

        for &region in &data.regions {
            for &inner in &module.region(region).blocks {
                collect_in_block(module, inner, ptr, uses)?;
            }
        }
    }
    Some(())
}

/// Record every region between `op` and the function body, so the renaming walk
/// descends only where the slot is actually touched.
fn mark_enclosing_regions(module: &Module, op: OpId, uses: &mut SlotUses) {
    let mut current = op;
    loop {
        let block = module.op(current).parent;
        if !block.is_valid() {
            return; // the module root, which sits in no block
        }
        let region = module.block(block).parent;
        if !region.is_valid() || !uses.touched.insert(region) {
            return; // off the top, or this chain is already recorded
        }
        let owner = module.region(region).parent;
        if !owner.is_valid() {
            return;
        }
        current = owner;
    }
}

/// Everything the renaming walk accumulates, plus the module context it needs.
struct Renamer<'a> {
    module: &'a Module,
    ctx: &'a Context,
    uses: &'a SlotUses,
    loads: Vec<(OpId, Def)>,
    edges: Vec<(BlockId, IdentifierId, Def)>,
    arg_blocks: AHashSet<BlockId>,
    results: Vec<OpId>,
    yields: Vec<(OpId, Def)>,
    /// A load result mapped to the definition that will replace it, so a store
    /// of a value this pass is folding away records the survivor.
    forwarded: AHashMap<ValueId, Def>,
}

/// What a region handed back to its parent.
struct RegionOutcome {
    /// A store inside changed the live definition, so the value has to escape
    /// the region through the owning op's results.
    modified: bool,
    /// `(yield terminator, definition live where it sits)`, one per exit.
    exits: Vec<(OpId, Def)>,
}

impl<'a> Renamer<'a> {
    /// Rename one region's blocks, given the definition live at its entry.
    /// Returns the definition live at the end of the region's entry-dominated
    /// exit, or `None` if the slot cannot be promoted.
    fn walk(&mut self, blocks: &[BlockId], incoming: Option<Def>) -> Option<RegionOutcome> {
        if blocks.is_empty() {
            return Some(RegionOutcome {
                modified: false,
                exits: Vec::new(),
            });
        }
        let cfg = RegionCfg::build(self.module, blocks);
        let tree = DomTree::compute(&cfg);

        let reachable: AHashSet<CfgNode> = cfg.rpo().into_iter().collect();
        let node_of = |block: BlockId| cfg.node(block).filter(|n| reachable.contains(n));

        // Blocks in this region that write the slot directly.
        let local_stores: Vec<CfgNode> = self
            .uses
            .stores
            .iter()
            .filter(|&&op| blocks.contains(&self.module.op(op).parent))
            .filter_map(|&op| node_of(self.module.op(op).parent))
            .collect();
        // A region-carrying op that hands a definition back also redefines the
        // slot at its own block, so it needs a merge just like a store does.
        let nested_stores: Vec<CfgNode> = blocks
            .iter()
            .filter(|&&block| node_of(block).is_some())
            .filter(|&&block| {
                self.module.block_ops(block).any(|op| {
                    self.module
                        .op(op)
                        .regions
                        .iter()
                        .any(|region| self.region_stores(*region))
                })
            })
            .filter_map(|&block| node_of(block))
            .collect();

        let arg_nodes = tree.idf(local_stores.into_iter().chain(nested_stores));
        let region_args: AHashSet<BlockId> =
            arg_nodes.iter().filter_map(|&n| cfg.block(n)).collect();
        // A region's entry block has no predecessors inside the region, so there
        // is nowhere for an incoming edge value to come from.
        if region_args.contains(&blocks[0]) {
            return None;
        }
        self.arg_blocks.extend(region_args.iter().copied());

        // Every access must sit in a block the dominator walk actually visits.
        for &op in self.uses.loads.iter().chain(&self.uses.stores) {
            let parent = self.module.op(op).parent;
            if blocks.contains(&parent) && node_of(parent).is_none() {
                return None;
            }
        }

        let mut def_out: AHashMap<BlockId, Option<Def>> = AHashMap::new();
        let mut modified = false;
        let mut exits = Vec::new();

        let mut stack = vec![CfgNode::entry()];
        while let Some(node) = stack.pop() {
            let block = cfg.block(node)?;
            let mut current = if region_args.contains(&block) {
                Some(Def::Arg(block))
            } else {
                match tree.idom(node) {
                    Some(parent) => cfg
                        .block(parent)
                        .and_then(|parent| def_out.get(&parent).copied())
                        .flatten(),
                    // The region's entry inherits from the enclosing scope.
                    None => incoming,
                }
            };

            for op in self.module.block_ops(block) {
                if self.uses.stores.contains(&op) {
                    // Unindexed store, so the value is operand 1 (also the last).
                    let Operand::Ssa(value) = self.module.op(op).operands[1] else {
                        return None;
                    };
                    current = Some(
                        self.forwarded
                            .get(&value)
                            .copied()
                            .unwrap_or(Def::Value(value)),
                    );
                    modified = true;
                } else if self.uses.loads.contains(&op) {
                    // Reached without a store on some path — needs an undef.
                    let def = current?;
                    self.loads.push((op, def));
                    self.forwarded.insert(self.module.op(op).results[0], def);
                } else if !self.module.op(op).regions.is_empty() {
                    if let Some(next) = self.descend(op, current)? {
                        current = Some(next);
                        modified = true;
                    }
                }
            }
            def_out.insert(block, current);

            let terminator = self.module.block(block).last;
            if self.module.ops.contains(terminator)
                && self.module.op(terminator).flags.contains(OpFlags::YIELD)
                && let Some(def) = current
            {
                exits.push((terminator, def));
            }

            for &succ in cfg.succs(node) {
                let Some(succ_block) = cfg.block(succ) else {
                    continue;
                };
                if region_args.contains(&succ_block) {
                    let def = current?;
                    self.edges
                        .push((block, self.module.block(succ_block).label, def));
                }
            }

            stack.extend_from_slice(tree.children(node));
        }

        Some(RegionOutcome { modified, exits })
    }

    /// Walk into `op`'s regions. Returns the definition live after the op when
    /// one of its regions changed the slot, `Ok(None)` when nothing changed, and
    /// `None` when the op's regions make promotion unsound.
    fn descend(&mut self, op: OpId, incoming: Option<Def>) -> Option<Option<Def>> {
        let regions = self.module.op(op).regions.clone();
        if !regions.iter().any(|region| self.uses.touched.contains(region)) {
            return Some(None); // the slot is not mentioned in there at all
        }

        let execution = self.execution(op);
        if !execution.accepts_incoming() {
            // Deferred, unordered, or otherwise not guaranteed to run after the
            // definitions that precede it.
            return None;
        }

        let mut outcomes = Vec::with_capacity(regions.len());
        for &region in &regions {
            let blocks = self.module.region(region).blocks.clone();
            // A region without dominance cannot be renamed no matter what the
            // op says about execution order.
            if !matches!(
                self.module.region(region).kind,
                RegionKind::SsaCfg | RegionKind::Callable
            ) {
                return None;
            }
            outcomes.push(self.walk(&blocks, incoming)?);
        }

        if !outcomes.iter().any(|outcome| outcome.modified) {
            return Some(None);
        }
        if !execution.yields_outgoing() {
            // Something inside wrote the slot, but the value has no way back
            // out — a loop body would need loop-carried values instead.
            return None;
        }

        // The op grows one result. Every exit of every region must supply a
        // value for it, including arms that never touched the slot: those yield
        // the definition that was already live.
        self.results.push(op);
        for outcome in outcomes {
            if outcome.exits.is_empty() {
                return None; // a region with no yielding exit cannot hand back
            }
            for (terminator, def) in outcome.exits {
                self.yields.push((terminator, def));
            }
        }
        Some(Some(Def::Result(op)))
    }

    /// Whether any of `region`'s contents write the slot, used to decide where a
    /// merge is needed in the enclosing region.
    fn region_stores(&self, region: RegionId) -> bool {
        if !self.uses.touched.contains(&region) {
            return false;
        }
        self.module.region(region).blocks.iter().any(|&block| {
            self.module.block_ops(block).any(|op| {
                self.uses.stores.contains(&op)
                    || self
                        .module
                        .op(op)
                        .regions
                        .iter()
                        .any(|inner| self.region_stores(*inner))
            })
        })
    }

    /// The owning dialect's declaration for `op`'s regions. A dialect that does
    /// not declare one, or that disagrees between an op's own regions, is
    /// treated as unordered.
    fn execution(&self, op: OpId) -> RegionExecution {
        let data = self.module.op(op);
        let Some(dialect) = self.module.resolve_dialect(self.ctx, data.dialect) else {
            return RegionExecution::Unordered;
        };
        let Some(semantics) = dialect.as_region_semantics() else {
            return RegionExecution::Unordered;
        };
        let mut execution = None;
        for index in 0..data.regions.len() {
            let current = semantics.region_execution(data, index, self.module);
            if *execution.get_or_insert(current) != current {
                return RegionExecution::Unordered;
            }
        }
        execution.unwrap_or(RegionExecution::Unordered)
    }
}

/// Place block arguments and resolve every load, or return `None` if the slot
/// cannot be promoted safely.
#[allow(clippy::too_many_arguments)]
fn plan(
    module: &Module,
    ctx: &Context,
    alloca: OpId,
    ptr: ValueId,
    pointee: TypeId,
    uses: &SlotUses,
    blocks: &[BlockId],
) -> Option<Plan> {
    let mut renamer = Renamer {
        module,
        ctx,
        uses,
        loads: Vec::new(),
        edges: Vec::new(),
        arg_blocks: AHashSet::new(),
        results: Vec::new(),
        yields: Vec::new(),
        forwarded: AHashMap::new(),
    };
    // The function body's entry inherits nothing: an alloca has no value until
    // something stores to it.
    renamer.walk(blocks, None)?;

    Some(Plan {
        alloca,
        pointee,
        name: module.value(ptr).name,
        arg_blocks: renamer.arg_blocks.into_iter().collect(),
        edges: renamer.edges,
        loads: renamer.loads,
        stores: uses.stores.iter().copied().collect(),
        results: renamer.results,
        yields: renamer.yields,
    })
}

fn apply(plan: Plan, rewriter: &mut Rewriter<'_>) {
    // Definitions first, so everything below can resolve to a real value: block
    // arguments, then the results carrying values out of nested regions.
    let mut arg_value: AHashMap<BlockId, ValueId> = AHashMap::new();
    for &block in &plan.arg_blocks {
        let value = rewriter.append_block_arg(block, plan.pointee, plan.name);
        arg_value.insert(block, value);
    }
    let mut result_value: AHashMap<OpId, ValueId> = AHashMap::new();
    for &op in &plan.results {
        let value = rewriter.append_op_result(op, plan.pointee);
        rewriter.set_value_name(value, plan.name);
        result_value.insert(op, value);
    }

    let resolve = |def: Def| match def {
        Def::Value(value) => Some(value),
        Def::Arg(block) => arg_value.get(&block).copied(),
        Def::Result(op) => result_value.get(&op).copied(),
    };

    // Each yielding terminator hands back the definition live where it sits.
    for (terminator, def) in plan.yields {
        let Some(value) = resolve(def) else { continue };
        rewriter.append_operand(terminator, Operand::Ssa(value));
        // A yield records what it hands back in its signature outputs, same as
        // the op whose result it feeds.
        rewriter.append_output_type(terminator, plan.pointee);
    }

    for (pred, label, def) in plan.edges {
        let Some(value) = resolve(def) else { continue };
        let terminator = rewriter.module().block(pred).last;
        rewriter.append_branch_arg(terminator, label, Operand::Ssa(value));
    }

    for (op, def) in plan.loads {
        let (Some(&result), Some(value)) =
            (rewriter.op(op).and_then(|op| op.results.first()), resolve(def))
        else {
            continue;
        };
        rewriter.replace_all_uses(result, value);
        rewriter.erase_op(op);
    }

    for op in plan.stores {
        rewriter.erase_op(op);
    }
    rewriter.erase_op(plan.alloca);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use super::Mem2RegPass;
    use crate::{
        parser::{
            pass::{manager::PassManager, target::PassTarget},
            passes::{AliasResolver, SymbolResolver, TypeInferencePass},
        },
        testing::compile,
    };

    /// Compile, resolve, infer, then run mem2reg per function.
    fn mem2reg(src: &str) -> String {
        let compiled = compile(src);
        assert!(
            compiled.diagnostics.is_empty(),
            "parse:\n{}",
            compiled.diagnostics
        );
        let mut module = compiled.module;
        let consumer: Arc<dyn Consumer> = StringConsumer::new();
        let mut passes = PassManager::new();
        passes.add_pass(AliasResolver);
        passes.add_pass(SymbolResolver);
        passes.add_pass(TypeInferencePass);
        passes.nest(PassTarget::Function).add_pass(Mem2RegPass);
        let _ = passes.run(compiled.ctx.clone(), &mut module, consumer, code_registry());
        module.dump(&compiled.ctx)
    }

    #[test]
    fn promotes_a_straight_line_slot() {
        let out = mem2reg(
            "func.def @f() -> !i32 {\n^e:\n  %p = mem.alloca : !ptr(!i32)\n  %a = arith.const 7 : !i32\n  mem.store %p, %a\n  %v = mem.load %p : !i32\n  ctrl.ret %v : !i32\n}",
        );
        assert!(!out.contains("mem."), "slot should be gone entirely:\n{out}");
        assert!(
            out.contains("ctrl.ret %a"),
            "the load should forward to the stored value:\n{out}"
        );
    }

    #[test]
    fn inserts_a_block_argument_at_a_merge() {
        // Different values stored on the two arms, so `^join` needs a phi.
        let out = mem2reg(
            "func.def @f(%c: !bool) -> !i32 {\n\
             ^e:\n  %p = mem.alloca : !ptr(!i32)\n  %a = arith.const 1 : !i32\n  mem.store %p, %a\n  ctrl.cond_br %c, ^t, ^f\n\
             ^t:\n  %b = arith.const 2 : !i32\n  mem.store %p, %b\n  ctrl.br ^join\n\
             ^f:\n  ctrl.br ^join\n\
             ^join:\n  %v = mem.load %p : !i32\n  ctrl.ret %v : !i32\n}",
        );
        assert!(!out.contains("mem."), "slot should be gone entirely:\n{out}");
        assert!(
            out.contains("^join(%p"),
            "join block should have gained an argument:\n{out}"
        );
        assert!(
            out.contains("^join(%b)"),
            "the taken arm must pass its stored value:\n{out}"
        );
        assert!(
            out.contains("^join(%a)"),
            "the fall-through arm must pass the entry value:\n{out}"
        );
    }

    #[test]
    fn threads_a_value_around_a_loop() {
        // The back edge must carry the latest definition, which is the loop
        // header's own argument — the case that needs the IDF, not just joins.
        let out = mem2reg(
            "func.def @f(%c: !bool) -> !i32 {\n\
             ^e:\n  %p = mem.alloca : !ptr(!i32)\n  %a = arith.const 0 : !i32\n  mem.store %p, %a\n  ctrl.br ^head\n\
             ^head:\n  %v = mem.load %p : !i32\n  %n = arith.addi %v, %v : !i32\n  mem.store %p, %n\n  ctrl.cond_br %c, ^head, ^exit\n\
             ^exit:\n  %r = mem.load %p : !i32\n  ctrl.ret %r : !i32\n}",
        );
        assert!(!out.contains("mem."), "slot should be gone entirely:\n{out}");
        assert!(
            out.contains("^head(%p"),
            "loop header needs an argument:\n{out}"
        );
        assert!(
            out.contains("^head(%n)"),
            "the back edge must pass the updated value:\n{out}"
        );
    }

    #[test]
    fn promotes_across_scf_if_arms() {
        // The then-arm stores; the else-arm does not. The op grows a result, the
        // storing arm yields its value, and the untouched arm yields the
        // definition that was already live.
        let out = mem2reg(
            "func.def @f(%c: !bool) -> !i32 {\n^e:\n  %p = mem.alloca : !ptr(!i32)\n  %a = arith.const 1 : !i32\n  %b = arith.const 2 : !i32\n  mem.store %p, %a\n  scf.if %c { ^t: mem.store %p, %b ctrl.yield } { ^f: ctrl.yield }\n  %v = mem.load %p : !i32\n  ctrl.ret %v : !i32\n}",
        );
        assert!(!out.contains("mem."), "slot should be gone entirely:\n{out}");
        assert!(
            out.contains("ctrl.yield %b"),
            "the storing arm must yield its value:\n{out}"
        );
        assert!(
            out.contains("ctrl.yield %a"),
            "the untouched arm must yield the incoming definition:\n{out}"
        );
    }

    #[test]
    fn reads_an_outer_definition_inside_an_scf_if() {
        // Only a load inside the arm: nothing flows out, so the op keeps its
        // shape and the load simply forwards.
        let out = mem2reg(
            "func.def @f(%c: !bool) -> !unit {\n^e:\n  %p = mem.alloca : !ptr(!i32)\n  %a = arith.const 1 : !i32\n  mem.store %p, %a\n  scf.if %c { ^t: %v = mem.load %p : !i32 ctrl.yield } { ^f: ctrl.yield }\n  ctrl.ret\n}",
        );
        assert!(!out.contains("mem."), "slot should be gone entirely:\n{out}");
    }

    #[test]
    fn leaves_a_one_armed_scf_if_that_stores_alone() {
        // With no else arm there is no region to yield the unchanged definition
        // from when the condition is false, so the value cannot flow out.
        let out = mem2reg(
            "func.def @f(%c: !bool) -> !i32 {\n^e:\n  %p = mem.alloca : !ptr(!i32)\n  %a = arith.const 1 : !i32\n  %b = arith.const 2 : !i32\n  mem.store %p, %a\n  scf.if %c { ^t: mem.store %p, %b ctrl.yield }\n  %v = mem.load %p : !i32\n  ctrl.ret %v : !i32\n}",
        );
        assert!(
            out.contains("mem.alloca"),
            "a conditional store has nowhere to flow out:\n{out}"
        );
    }

    #[test]
    fn leaves_an_escaping_slot_alone() {
        // The address is passed to a call, so another function may alias it.
        let out = mem2reg(
            "func.def @g(%q: !ptr(!i32)) -> !unit {\n^e:\n  ctrl.ret\n}\n\
             func.def @f() -> !i32 {\n^e:\n  %p = mem.alloca : !ptr(!i32)\n  %a = arith.const 7 : !i32\n  mem.store %p, %a\n  func.call @g(%p) : !unit\n  %v = mem.load %p : !i32\n  ctrl.ret %v : !i32\n}",
        );
        assert!(
            out.contains("mem.alloca"),
            "an escaping slot must stay in memory:\n{out}"
        );
        assert!(out.contains("mem.load"), "its load must stay too:\n{out}");
    }

    #[test]
    fn leaves_a_slot_used_inside_a_nested_region_alone() {
        // `mem.load` lives in a `func.graph` region, which the body's block walk
        // does not enter. Before this was handled, the pass saw no uses at all,
        // erased the slot, and tripped the `erase_op` assertion.
        let out = mem2reg(
            "func.def @f() -> !i32 {\n^e:\n  %p = mem.alloca : !ptr(!i32)\n  %a = arith.const 7 : !i32\n  mem.store %p, %a\n  %r = func.graph { ^n1: %v = mem.load %p : !i32 ctrl.yield %v : !i32 }\n  ctrl.ret %r : !i32\n}",
        );
        assert!(
            out.contains("mem.alloca"),
            "a slot used inside a nested region must survive:\n{out}"
        );
    }

    #[test]
    fn leaves_a_slot_with_an_undefined_read_alone() {
        // `^f` reaches the load without ever storing, so the merge would need an
        // undef value.
        let out = mem2reg(
            "func.def @f(%c: !bool) -> !i32 {\n\
             ^e:\n  %p = mem.alloca : !ptr(!i32)\n  ctrl.cond_br %c, ^t, ^join\n\
             ^t:\n  %b = arith.const 2 : !i32\n  mem.store %p, %b\n  ctrl.br ^join\n\
             ^join:\n  %v = mem.load %p : !i32\n  ctrl.ret %v : !i32\n}",
        );
        assert!(
            out.contains("mem.alloca"),
            "a possibly-undefined slot must stay in memory:\n{out}"
        );
    }
}
