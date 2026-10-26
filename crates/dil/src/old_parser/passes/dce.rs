//! Dead-code elimination: erase pure operations whose results are unused.
//!
//! The pass is a worklist fixed point rather than a single sweep because
//! erasing one operation can orphan the operations that fed it. The rewriter
//! does that bookkeeping — [`Rewriter::erase_op`] re-enqueues the defining
//! operation of every operand it drops — so the cascade falls out of the
//! worklist instead of needing its own reverse walk.
//!
//! What counts as dead is [`UseDefInfo::is_trivially_dead`]: has results, owns
//! no regions, has no side effects, and no result is used. The region rule is
//! deliberately conservative — an op owning a region may hold effects inside it,
//! and nothing today needs region-aware DCE. Operations with no results (stores,
//! terminators) are never dead by this definition; removing those is a different
//! analysis.
//!
//! This pass does NOT remove dead *functions* — that is call-graph reachability,
//! not use-def, and belongs in its own pass.

use crate::parser::{
    ir::ids::OpId,
    pass::{Pass, PassResult, PassSession},
};

/// Guard against a non-converging worklist. Every step erases an operation, so
/// reaching this bound means the worklist is being re-fed, not that the input is
/// large.
const MAX_DCE_STEPS: usize = 1_000_000;

pub struct DeadCodeEliminationPass;

impl Pass for DeadCodeEliminationPass {
    fn name(&self) -> &'static str {
        "dce"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        let rewriter = session.rewriter();
        rewriter.enqueue_subtree(target);

        let mut steps = 0usize;
        while let Some(op) = rewriter.next() {
            // An op queued earlier may already have gone with an erased subtree.
            if !rewriter.is_live(op) {
                continue;
            }
            if !rewriter.is_trivially_dead(op) {
                continue;
            }
            rewriter.erase_op(op);

            steps += 1;
            debug_assert!(steps < MAX_DCE_STEPS, "dce failed to converge");
            if steps >= MAX_DCE_STEPS {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use super::DeadCodeEliminationPass;
    use crate::{
        parser::{
            pass::manager::PassManager,
            passes::{AliasResolver, SymbolResolver, TypeInferencePass},
        },
        testing::compile,
    };

    /// Compile, resolve, infer, then run DCE; return the resulting dump.
    fn dce(src: &str) -> String {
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
        passes.add_pass(DeadCodeEliminationPass);
        let _ = passes.run(compiled.ctx.clone(), &mut module, consumer, code_registry());
        module.dump(&compiled.ctx)
    }

    #[test]
    fn erases_an_unused_pure_op() {
        let out = dce(
            "func.def @f() -> !i32 {\n^e:\n  %a = arith.const 1 : !i32\n  %dead = arith.const 99 : !i32\n  ctrl.ret %a : !i32\n}",
        );
        assert!(!out.contains("99"), "unused constant should be gone:\n{out}");
        assert!(out.contains("arith.const 1"), "live constant kept:\n{out}");
    }

    #[test]
    fn erases_a_dead_chain_transitively() {
        // %x feeds only %y, and %y is unused. Erasing %y must orphan %x in the
        // same run — this is the cascade the worklist exists for.
        let out = dce(
            "func.def @f() -> !i32 {\n^e:\n  %a = arith.const 1 : !i32\n  %x = arith.const 7 : !i32\n  %y = arith.addi %x, %x : !i32\n  ctrl.ret %a : !i32\n}",
        );
        assert!(!out.contains("arith.addi"), "dead add should be gone:\n{out}");
        assert!(
            !out.contains("arith.const 7"),
            "the add's now-orphaned operand should also go:\n{out}"
        );
    }

    #[test]
    fn keeps_a_value_used_only_by_a_terminator() {
        let out = dce("func.def @f() -> !i32 {\n^e:\n  %a = arith.const 5 : !i32\n  ctrl.ret %a : !i32\n}");
        assert!(out.contains("arith.const 5"), "returned value is live:\n{out}");
    }

    #[test]
    fn keeps_an_impure_op_with_unused_results() {
        // `mem.load` is not PURE, so an unused result is not licence to erase it.
        let out = dce(
            "func.def @f(%p: !ptr(!i32)) -> !i32 {\n^e:\n  %a = arith.const 1 : !i32\n  %v = mem.load %p : !i32\n  ctrl.ret %a : !i32\n}",
        );
        assert!(out.contains("mem.load"), "effectful op must survive:\n{out}");
    }
}
