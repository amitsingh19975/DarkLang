//! Lower dataflow (`RegionKind::Graph`) regions into the enclosing CFG.
//!
//! A graph region states *what depends on what*, not *when things run*: the
//! verifier lets values be used before they are defined there, precisely so the
//! source can be written in any order. Nothing downstream wants that — the
//! promotion passes need dominance, and the VM needs a linear instruction
//! stream — so the region is scheduled into a real order and spliced into its
//! parent block.
//!
//! ```text
//! %r = func.graph {                    %b = arith.muli %a, %a
//!   ^n1:                          =>   %a = ...            ; moved ahead of its use
//!     ctrl.yield %b : !i32              ; %r replaced by %b
//!     %b = arith.muli %a, %a
//! }
//! ```
//!
//! The order is a topological sort of the region's def-use graph, which is the
//! only ordering the region's own semantics justify.
//!
//! # Cycles
//!
//! Forward *references* are legal; a forward *cycle* is not. A cycle has no
//! topological order, so there is no execution schedule to pick and the region
//! is rejected with E094 rather than silently mis-scheduled.
//!
//! This is where MLIR stops and hands the problem to each dialect: recovering an
//! order from a cyclic graph needs to know what the edges mean (hardware
//! dialects read a cycle as a register; TensorFlow's executor used control
//! edges). Declaring `func.graph` acyclic keeps one generic pass sufficient.
//!
//! # Ordering in the pipeline
//!
//! This runs before the promotion passes, so `heap2stack` / `mem2reg` only ever
//! see `SsaCfg`. Their `RegionExecution::Unordered` guard stays meaningful
//! regardless — it is what makes them safe to run at any point.

use ahash::AHashMap;
use dark_lang_common::index::Index;
use dark_lang_diagnostics::errors::diganostic_error::CyclicDataflowRegion;

use crate::parser::{
    dialect::GraphContext,
    ir::{
        context::Context,
        ids::{BlockId, OpId, RegionId, ValueId},
        module::Module,
        op::RegionKind,
    },
    op_flags::OpFlags,
    pass::{IrDiagnosticLoc, Pass, PassResult, PassSession},
    rewrite::use_def::for_each_ssa_use,
};

pub struct GraphInlinePass;

impl Pass for GraphInlinePass {
    fn name(&self) -> &'static str {
        "graph-inline"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        // Inlining one graph can lift another out of it, so repeat to a fixed
        // point rather than walking a snapshot of the tree.
        loop {
            let Some(job) = ({
                let module = session.module();
                // The pass target is a `func` body bound for the VM, so the
                // ambient context starts as `Schedule`; an enclosing op deeper
                // in the tree may override it for the regions it contains.
                next_graph(module, session.ctx(), target, GraphContext::Schedule)
            }) else {
                return Ok(());
            };

            let Some(order) = ({
                let module = session.module();
                schedule(module, job.block)
            }) else {
                let module = session.module();
                let name = module.get_string(module.op(job.op).op_name).to_string();
                session.diagnostic().error(
                    IrDiagnosticLoc::OpName {
                        op: job.op,
                        source: module.op(job.op).src_token,
                    },
                    CyclicDataflowRegion::diag(&name),
                );
                // Leave the region alone; a later pass reporting "still a graph
                // region" is better than an arbitrary order.
                return Ok(());
            };

            apply(job, order, session);
        }
    }
}

struct Job {
    /// The op owning the graph region.
    op: OpId,
    region: RegionId,
    /// The region's single block.
    block: BlockId,
}

/// The next op owning a single-block graph region, searched depth-first so a
/// nested graph is handled before the one containing it.
///
/// `inherited` is the [`GraphContext`] flowing down from the enclosing scope.
/// `root` may override it for everything nested within, and the graph region
/// `root` itself owns is claimed only when the resolved context is `Schedule` —
/// the sole context this pass realizes. `Concurrent` / `Structural` regions are
/// left intact for their own dialect's lowering, so they never appear as a job.
fn next_graph(
    module: &Module,
    ctx: &Context,
    root: OpId,
    inherited: GraphContext,
) -> Option<Job> {
    // Context this op imposes on the regions nested inside it.
    let here = graph_context(module, ctx, root, inherited);

    for &region in &module.op(root).regions {
        for &block in &module.region(region).blocks {
            for op in module.block_ops(block) {
                if let Some(job) = next_graph(module, ctx, op, here) {
                    return Some(job);
                }
            }
        }
    }
    // Only after the children: this op itself.
    for &region in &module.op(root).regions {
        let data = module.region(region);
        if data.kind != RegionKind::Graph {
            continue;
        }
        // MLIR restricts graph regions to a single block for the same reason:
        // several blocks would imply control flow the region cannot express.
        let [block] = data.blocks[..] else { continue };
        if !module.block(block).args.is_empty() {
            continue; // a dataflow region takes no block arguments
        }
        // Scheduling into a linear CFG is the only realization this pass owns;
        // a concurrent or structural region means something else entirely and
        // is lowered elsewhere.
        if here != GraphContext::Schedule {
            continue;
        }
        return Some(Job {
            op: root,
            region,
            block,
        });
    }
    None
}

/// Resolve the [`GraphContext`] `op` imposes on its nested regions, falling back
/// to `inherited` when the op's dialect declares no override.
fn graph_context(
    module: &Module,
    ctx: &Context,
    op: OpId,
    inherited: GraphContext,
) -> GraphContext {
    let data = module.op(op);
    let Some(dialect) = module.resolve_dialect(ctx, data.dialect) else {
        return inherited;
    };
    dialect
        .as_region_semantics()
        .and_then(|semantics| semantics.graph_context(data, module))
        .unwrap_or(inherited)
}

/// Topologically order the region's non-terminator operations so each one
/// follows the operations defining its operands. `None` on a cycle.
fn schedule(module: &Module, block: BlockId) -> Option<Vec<OpId>> {
    let ops: Vec<OpId> = module
        .block_ops(block)
        .filter(|&op| !module.op(op).flags.contains(OpFlags::TERMINATOR))
        .collect();

    // Which op in this region defines each value. Values from outside are not
    // in the map and impose no ordering constraint.
    let mut defined_by: AHashMap<ValueId, OpId> = AHashMap::new();
    for &op in &ops {
        for &result in &module.op(op).results {
            defined_by.insert(result, op);
        }
    }

    // Kahn's algorithm over the def-use edges.
    let mut waiting_on: AHashMap<OpId, usize> = ops.iter().map(|&op| (op, 0)).collect();
    let mut unblocks: AHashMap<OpId, Vec<OpId>> = AHashMap::new();
    for &op in &ops {
        for operand in &module.op(op).operands {
            for_each_ssa_use(operand, &mut |value| {
                if let Some(&producer) = defined_by.get(&value)
                    && producer != op
                {
                    *waiting_on.entry(op).or_default() += 1;
                    unblocks.entry(producer).or_default().push(op);
                }
            });
        }
    }

    let mut ready: Vec<OpId> = ops
        .iter()
        .copied()
        .filter(|op| waiting_on[op] == 0)
        .collect();
    let mut order = Vec::with_capacity(ops.len());
    while let Some(op) = ready.pop() {
        order.push(op);
        for &next in unblocks.get(&op).into_iter().flatten() {
            let remaining = waiting_on.get_mut(&next)?;
            *remaining -= 1;
            if *remaining == 0 {
                ready.push(next);
            }
        }
    }

    // Anything left is part of a cycle.
    (order.len() == ops.len()).then_some(order)
}

fn apply(job: Job, order: Vec<OpId>, session: &mut PassSession<'_>) {
    // A graph region does not require its terminator last (`requires_terminators`
    // is false for this kind), so the yield is found by flag, not by position.
    let terminator = {
        let module = session.module();
        module
            .block_ops(job.block)
            .find(|&op| module.op(op).flags.contains(OpFlags::TERMINATOR))
    };
    // The yield's operands become the graph op's results at the use sites.
    let yielded: Vec<ValueId> = {
        let module = session.module();
        let mut values = Vec::new();
        if let Some(terminator) = terminator {
            for operand in &module.op(terminator).operands {
                for_each_ssa_use(operand, &mut |value| values.push(value));
            }
        }
        values
    };
    let results = session.module().op(job.op).results.clone();

    let rewriter = session.rewriter();
    // Scheduled order, spliced ahead of the op being replaced.
    for op in order {
        rewriter.move_op_before(op, job.op);
    }
    for (&result, &value) in results.iter().zip(&yielded) {
        rewriter.replace_all_uses(result, value);
    }
    if let Some(terminator) = terminator
        && rewriter.is_live(terminator)
    {
        rewriter.erase_op(terminator);
    }
    // The region is empty now; erasing the op takes it with it.
    rewriter.erase_op(job.op);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use super::GraphInlinePass;
    use crate::{
        parser::{
            pass::{manager::PassManager, target::PassTarget},
            passes::{AliasResolver, SymbolResolver, TypeInferencePass},
        },
        testing::compile,
    };

    /// Run alias/symbol/inference then graph-inline, returning `(dump, diagnostics)`.
    fn inline(src: &str) -> (String, String) {
        let compiled = compile(src);
        assert!(
            compiled.diagnostics.is_empty(),
            "parse:\n{}",
            compiled.diagnostics
        );
        let mut module = compiled.module;
        let consumer = StringConsumer::new();
        let sink: Arc<dyn Consumer> = consumer.clone();
        let mut passes = PassManager::new();
        passes.add_pass(AliasResolver);
        passes.add_pass(SymbolResolver);
        passes.add_pass(TypeInferencePass);
        passes.nest(PassTarget::Function).add_pass(GraphInlinePass);
        let _ = passes.run(compiled.ctx.clone(), &mut module, sink, code_registry());
        (module.dump(&compiled.ctx), consumer.snapshot())
    }

    #[test]
    fn schedules_a_forward_reference_before_its_use() {
        // `%b` uses `%a`, which the source defines *after* it — legal in a graph
        // region, invalid once spliced into a CFG unless reordered.
        let (out, diagnostics) = inline(
            "func.def @f(%x: !i32) -> !i32 {\n^e:\n  %r = func.graph {\n^n1:\n    %b = arith.muli %a, %a : !i32\n    %a = arith.addi %x, %x : !i32\n    ctrl.yield %b : !i32\n  }\n  ctrl.ret %r : !i32\n}",
        );
        assert!(diagnostics.is_empty(), "unexpected diagnostics:\n{diagnostics}");
        assert!(!out.contains("func.graph"), "region should be gone:\n{out}");
        let add = out.find("arith.addi").expect("addi survives");
        let mul = out.find("arith.muli").expect("muli survives");
        assert!(add < mul, "the definition must precede its use:\n{out}");
    }

    #[test]
    fn replaces_the_op_with_its_yielded_value() {
        let (out, _) = inline(
            "func.def @f(%x: !i32) -> !i32 {\n^e:\n  %r = func.graph {\n^n1:\n    %a = arith.addi %x, %x : !i32\n    ctrl.yield %a : !i32\n  }\n  ctrl.ret %r : !i32\n}",
        );
        assert!(!out.contains("func.graph"), "region should be gone:\n{out}");
        assert!(
            out.contains("ctrl.ret %a"),
            "uses of the op's result become the yielded value:\n{out}"
        );
    }

    #[test]
    fn reports_a_cycle_instead_of_guessing_an_order() {
        let (out, diagnostics) = inline(
            "func.def @f(%x: !i32) -> !i32 {\n^e:\n  %r = func.graph {\n^n1:\n    %a = arith.addi %b, %b : !i32\n    %b = arith.muli %a, %a : !i32\n    ctrl.yield %b : !i32\n  }\n  ctrl.ret %r : !i32\n}",
        );
        assert!(diagnostics.contains("E094"), "expected E094:\n{diagnostics}");
        assert!(
            out.contains("func.graph"),
            "an unschedulable region is left intact:\n{out}"
        );
    }

    #[test]
    fn finds_the_terminator_wherever_it_sits() {
        // A graph region does not require its terminator last, so the yield is
        // located by flag rather than by `block.last`.
        //
        // The yield carries no value here on purpose: when it *does*, and its
        // operand is defined later in the block, type inference cannot derive
        // the op's result type (E060) and `func.graph` has no `: sig` tail to
        // annotate it with. That gap is upstream of this pass.
        //
        // The `;` is required: a bare `ctrl.yield` would otherwise take the
        // following `%a` as its operand, since newlines are not significant.
        let (out, diagnostics) = inline(
            "func.def @f(%x: !i32) -> !unit {\n^e:\n  func.graph {\n^n1:\n    ctrl.yield;\n    %a = arith.addi %x, %x : !i32\n  }\n  ctrl.ret\n}",
        );
        assert!(diagnostics.is_empty(), "unexpected diagnostics:\n{diagnostics}");
        assert!(!out.contains("func.graph"), "region should be gone:\n{out}");
        assert!(
            out.contains("arith.addi"),
            "the body op is spliced into the parent:\n{out}"
        );
    }
}
