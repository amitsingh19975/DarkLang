//! Heap-to-stack promotion: turn `mem.alloc` into `mem.alloca` when the
//! allocation cannot outlive the frame that made it.
//!
//! ```text
//! %p = mem.alloc : !ptr(!i32)        %p = mem.alloca : !ptr(!i32)
//! mem.store %p, %v             =>    mem.store %p, %v
//! %x = mem.load %p                   %x = mem.load %p
//! mem.free %p                        ; the free goes with it
//! ```
//!
//! # This is a different escape question from mem2reg
//!
//! [`Mem2RegPass`](super::Mem2RegPass) needs a slot whose address is never taken
//! at all, because it replaces the memory with SSA values. Here the memory
//! survives — only its *storage class* changes — so the pointer may be loaded
//! from, stored through, offset with `mem.gep`, and passed along branch
//! arguments. The single question is whether it can still be reachable after the
//! frame goes away.
//!
//! Escapes, all of which reject the allocation:
//! - `ctrl.ret %p` — returned to the caller.
//! - `mem.store %q, %p` — the *pointer* written into memory someone else can read.
//! - a call argument — the callee may capture it. This is deliberately blunt:
//!   there is no interprocedural capture analysis yet, so every call escapes.
//! - any operation not on the known-safe list, including atomics and the
//!   shape-changing memref ops.
//!
//! Derived pointers are tracked transitively: if `%q = mem.gep %p[...]` then
//! `%q` escaping means `%p` escapes. Pointers flowing along a branch argument
//! are followed into the matching block argument.
//!
//! # Restrictions
//!
//! - **Static size only.** A `mem.alloc` with extent operands would become a
//!   variable-length `mem.alloca`; turning an unbounded heap request into an
//!   unbounded stack request trades a recoverable allocation failure for a stack
//!   overflow.
//! - **Not inside a loop.** A heap allocation in a loop is freed each iteration;
//!   the stack equivalent would accumulate until the function returns. Natural
//!   loop bodies are computed from the dominator tree's back edges and excluded.
//! - **`mem.alloc` only**, not `mem.alloc.gc` — moving a GC allocation to the
//!   stack takes it out of the collector's view.
//! - **Frees must name the allocation directly.** Freeing a *derived* pointer is
//!   already invalid, so rather than reason about it the allocation is rejected.
//!
//! Promotion also erases the matching `mem.free`. An allocation that was never
//! freed is still promotable — the leak simply stops existing.

use ahash::{AHashMap, AHashSet};
use dark_lang_adt::dom_tree::{Cfg, DomTree};
use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        ids::{BlockId, OpId, TypeId, ValueId},
        module::Module,
        op::{Op, RegionKind},
        operand::Operand,
    },
    op_flags::OpFlags,
    pass::{
        Pass, PassResult, PassSession,
        dominance::{CfgNode, RegionCfg},
    },
    rewrite::{Rewriter, use_def::for_each_ssa_use},
};

use super::region_use::used_in_nested_region;

/// Operations that compute a new pointer *into* an existing allocation. Their
/// results are tracked as part of the same allocation.
const DERIVING_OPS: &[&str] = &[
    "mem.gep",
    "mem.cast",
    "mem.reinterpret_cast",
    "mem.assume_alignment",
    "mem.subview",
    "mem.view",
];

/// Operations that read or write *through* a pointer without retaining it.
/// `mem.store` is handled separately because it captures when the tracked value
/// is the datum rather than the address.
const ACCESS_OPS: &[&str] = &["mem.load", "mem.copy", "mem.move", "mem.dim", "mem.rank"];

pub struct HeapToStackPass;

impl Pass for HeapToStackPass {
    fn name(&self) -> &'static str {
        "heap2stack"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        let promotions = {
            let module = session.module();
            let Some(function) = module.op_func(target) else {
                return Ok(());
            };
            let region = function.body;
            if !region.is_valid() {
                return Ok(());
            }
            let region_data = module.region(region);
            if !matches!(region_data.kind, RegionKind::SsaCfg | RegionKind::Callable)
                || region_data.blocks.is_empty()
            {
                return Ok(());
            }
            let blocks = region_data.blocks.clone();
            let cfg = RegionCfg::build(module, &blocks);
            let tree = DomTree::compute(&cfg);
            let looping = loop_blocks(&cfg, &tree);

            let mut promotions = Vec::new();
            for &block in &blocks {
                if looping.contains(&block) {
                    continue;
                }
                for op in module.block_ops(block) {
                    let Some((ptr, ty)) = heap_slot(module, op) else {
                        continue;
                    };
                    if let Some(frees) = contained(module, &blocks, ptr) {
                        promotions.push(Promotion {
                            alloc: op,
                            ptr,
                            ty,
                            frees,
                        });
                    }
                }
            }
            promotions
        };

        for promotion in promotions {
            apply(promotion, session.rewriter());
        }
        Ok(())
    }
}

struct Promotion {
    alloc: OpId,
    ptr: ValueId,
    ty: TypeId,
    frees: Vec<OpId>,
}

/// The result value and pointer type of a fixed-size `mem.alloc`.
fn heap_slot(module: &Module, op: OpId) -> Option<(ValueId, TypeId)> {
    let data = module.op(op);
    if module.get_string(data.op_name) != "mem.alloc" || !data.operands.is_empty() {
        return None;
    }
    let &ptr = data.results.first()?;
    Some((ptr, module.value(ptr).ty))
}

/// Blocks belonging to any natural loop.
///
/// For each back edge `from → header` (the header dominates `from` by
/// definition), the loop body is `header` plus everything that reaches `from`
/// without passing back through `header`.
fn loop_blocks(cfg: &RegionCfg, tree: &DomTree<CfgNode>) -> AHashSet<BlockId> {
    let mut blocks = AHashSet::new();
    for edge in tree.back_edges() {
        let (from, header) = (edge.from(), edge.to());
        let mut body = AHashSet::from_iter([header]);
        let mut stack = vec![from];
        while let Some(node) = stack.pop() {
            if !body.insert(node) {
                continue;
            }
            stack.extend_from_slice(cfg.preds(node));
        }
        blocks.extend(body.into_iter().filter_map(|node| cfg.block(node)));
    }
    blocks
}

/// Walk everything reachable from `root`, returning the frees to erase, or
/// `None` if the allocation can outlive the frame.
fn contained(module: &Module, blocks: &[BlockId], root: ValueId) -> Option<Vec<OpId>> {
    // value -> ops mentioning it, plus the label -> block map needed to follow a
    // branch argument into the matching block argument.
    let mut users: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
    let mut block_of_label = AHashMap::new();
    for &block in blocks {
        block_of_label
            .entry(module.block(block).label)
            .or_insert(block);
        for op in module.block_ops(block) {
            for operand in &module.op(op).operands {
                for_each_ssa_use(operand, &mut |value| users.entry(value).or_default().push(op));
            }
        }
    }

    let mut tracked = AHashSet::from_iter([root]);
    let mut worklist = vec![root];
    let mut frees = Vec::new();

    while let Some(value) = worklist.pop() {
        // Nested regions are not walked below, so a pointer reaching one could
        // escape through a path this analysis cannot see.
        if used_in_nested_region(module, blocks, value) {
            return None;
        }
        for &op in users.get(&value).into_iter().flatten() {
            let data = module.op(op);
            let name = module.get_string(data.op_name);

            if ACCESS_OPS.contains(&name) {
                continue;
            }
            if DERIVING_OPS.contains(&name) {
                for &result in &data.results {
                    if tracked.insert(result) {
                        worklist.push(result);
                    }
                }
                continue;
            }
            match name {
                // Safe as the destination (operand 0); an escape as the datum,
                // which is the last operand.
                "mem.store" if data.operands.last() != Some(&Operand::Ssa(value)) => continue,
                // Freeing the allocation itself is exactly what promotion drops.
                // A free of a derived pointer is invalid, so bail rather than
                // guess.
                "mem.free" | "mem.dealloc" => {
                    if value != root {
                        return None;
                    }
                    frees.push(op);
                    continue;
                }
                _ => {}
            }

            // A branch argument keeps the pointer inside the function, but the
            // receiving block argument has to be tracked as well.
            if data.flags.contains(OpFlags::TERMINATOR) && !data.flags.contains(OpFlags::RETURN) {
                if !follow_branch(module, data, value, &block_of_label, &mut tracked, &mut worklist)
                {
                    return None;
                }
                continue;
            }

            // Returns, calls, and everything unrecognized.
            return None;
        }
    }
    Some(frees)
}

/// Track the block arguments that `value` reaches through `terminator`'s branch
/// argument lists. Returns false if the value is used by the terminator in any
/// position other than a branch argument (a `ctrl.switch` selector, say) or if a
/// target block is unknown.
fn follow_branch(
    module: &Module,
    terminator: &Op,
    value: ValueId,
    block_of_label: &AHashMap<dark_lang_common::value_store::IdentifierId, BlockId>,
    tracked: &mut AHashSet<ValueId>,
    worklist: &mut Vec<ValueId>,
) -> bool {
    let mut seen_as_branch_arg = false;
    for operand in &terminator.operands {
        let Operand::BlockRef { label, args, .. } = operand else {
            // A direct use outside a block reference, e.g. a branch condition.
            let mut direct = false;
            for_each_ssa_use(operand, &mut |used| {
                if used == value {
                    direct = true;
                }
            });
            if direct {
                return false;
            }
            continue;
        };
        let Some(&target) = block_of_label.get(label) else {
            return false;
        };
        let block_args = &module.block(target).args;
        for (index, arg) in args.iter().enumerate() {
            if *arg != Operand::Ssa(value) {
                continue;
            }
            seen_as_branch_arg = true;
            let Some(&block_arg) = block_args.get(index) else {
                return false; // arity mismatch — verification owns this
            };
            if tracked.insert(block_arg) {
                worklist.push(block_arg);
            }
        }
    }
    seen_as_branch_arg
}

fn apply(promotion: Promotion, rewriter: &mut Rewriter<'_>) {
    let Some(original) = rewriter.op(promotion.alloc) else {
        return;
    };
    // Rebuild as `mem.alloca`, preserving the dialect, signature, and name. The
    // op name is not mutable in place, and a fresh op keeps the result's
    // `ValueDef` consistent.
    let mut alloca = Op::new(rewriter.module().intern_string("mem.alloca"));
    alloca.dialect = original.dialect;
    alloca.flags = original.flags;
    alloca.type_sig = original.type_sig.clone();
    alloca.attrs = original.attrs;

    let new_op = rewriter.create_op(alloca, &[promotion.ty]);
    let Some(&new_ptr) = rewriter.op(new_op).and_then(|op| op.results.first()) else {
        return;
    };
    let name = rewriter.module().value(promotion.ptr).name;
    if name.is_valid() {
        rewriter.set_value_name(new_ptr, name);
    }

    rewriter.insert_op_before(promotion.alloc, new_op);
    rewriter.replace_all_uses(promotion.ptr, new_ptr);

    // Frees first: they are the last remaining users of the old pointer.
    for free in promotion.frees {
        rewriter.erase_op(free);
    }
    rewriter.erase_op(promotion.alloc);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use super::HeapToStackPass;
    use crate::{
        parser::{
            pass::{manager::PassManager, target::PassTarget},
            passes::{AliasResolver, SymbolResolver, TypeInferencePass},
        },
        testing::compile,
    };

    fn promote(src: &str) -> String {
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
        passes.nest(PassTarget::Function).add_pass(HeapToStackPass);
        let _ = passes.run(compiled.ctx.clone(), &mut module, consumer, code_registry());
        module.dump(&compiled.ctx)
    }

    #[test]
    fn promotes_a_contained_allocation() {
        let out = promote(
            "func.def @f() -> !i32 {\n^e:\n  %p = mem.alloc : !ptr(!i32)\n  %a = arith.const 7 : !i32\n  mem.store %p, %a\n  %v = mem.load %p : !i32\n  mem.free %p\n  ctrl.ret %v : !i32\n}",
        );
        assert!(
            out.contains("mem.alloca"),
            "allocation should move to the stack:\n{out}"
        );
        assert!(!out.contains("mem.alloc "), "no heap alloc left:\n{out}");
        assert!(!out.contains("mem.free"), "the free goes with it:\n{out}");
    }

    #[test]
    fn promotes_an_unfreed_allocation() {
        // Leaked on the heap; on the stack the leak stops existing.
        let out = promote(
            "func.def @f() -> !i32 {\n^e:\n  %p = mem.alloc : !ptr(!i32)\n  %a = arith.const 7 : !i32\n  mem.store %p, %a\n  %v = mem.load %p : !i32\n  ctrl.ret %v : !i32\n}",
        );
        assert!(out.contains("mem.alloca"), "should still promote:\n{out}");
    }

    #[test]
    fn rejects_a_returned_pointer() {
        let out = promote(
            "func.def @f() -> !ptr(!i32) {\n^e:\n  %p = mem.alloc : !ptr(!i32)\n  ctrl.ret %p : !ptr(!i32)\n}",
        );
        assert!(
            !out.contains("mem.alloca"),
            "a returned pointer must stay on the heap:\n{out}"
        );
    }

    #[test]
    fn rejects_a_pointer_passed_to_a_call() {
        let out = promote(
            "func.def @g(%q: !ptr(!i32)) -> !unit {\n^e:\n  ctrl.ret\n}\n\
             func.def @f() -> !unit {\n^e:\n  %p = mem.alloc : !ptr(!i32)\n  func.call @g(%p) : !unit\n  mem.free %p\n  ctrl.ret\n}",
        );
        assert!(
            !out.contains("mem.alloca"),
            "the callee may capture it:\n{out}"
        );
    }

    #[test]
    fn rejects_a_pointer_stored_into_memory() {
        let out = promote(
            "func.def @f(%out: !ptr(!ptr(!i32))) -> !unit {\n^e:\n  %p = mem.alloc : !ptr(!i32)\n  mem.store %out, %p\n  ctrl.ret\n}",
        );
        assert!(
            !out.contains("mem.alloca"),
            "storing the pointer publishes it:\n{out}"
        );
    }

    #[test]
    fn rejects_an_allocation_inside_a_loop() {
        // Promoting would grow the stack once per iteration.
        let out = promote(
            "func.def @f(%c: !bool) -> !unit {\n\
             ^e:\n  ctrl.br ^head\n\
             ^head:\n  %p = mem.alloc : !ptr(!i32)\n  mem.free %p\n  ctrl.cond_br %c, ^head, ^exit\n\
             ^exit:\n  ctrl.ret\n}",
        );
        assert!(
            !out.contains("mem.alloca"),
            "a loop-carried allocation must stay on the heap:\n{out}"
        );
    }

    #[test]
    fn rejects_an_escape_through_a_nested_region() {
        // The pointer is yielded out of a `func.graph` region and returned. The
        // body's block walk never enters that region, so before this was handled
        // the analysis saw zero users and promoted an allocation that escapes.
        let out = promote(
            "func.def @f() -> !ptr(!i32) {\n^e:\n  %p = mem.alloc : !ptr(!i32)\n  %r = func.graph { ^n1: ctrl.yield %p : !ptr(!i32) }\n  ctrl.ret %r : !ptr(!i32)\n}",
        );
        assert!(
            !out.contains("mem.alloca"),
            "an escape through a nested region must reject promotion:\n{out}"
        );
    }

    #[test]
    fn follows_a_derived_pointer() {
        // The gep result escapes, so the base does too.
        let out = promote(
            "func.def @f() -> !ptr(!i32) {\n^e:\n  %p = mem.alloc : !ptr(!i32)\n  %i = arith.const 0 : !i64\n  %q = mem.gep %p[%i] : (!ptr(!i32), !i64) -> !ptr(!i32)\n  ctrl.ret %q : !ptr(!i32)\n}",
        );
        assert!(
            !out.contains("mem.alloca"),
            "escape through a derived pointer must reject the base:\n{out}"
        );
    }
}
