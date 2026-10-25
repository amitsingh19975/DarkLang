//! Dead-code elimination — the first `Rewriter` consumer, and the end-to-end
//! test of erase + use-patching + worklist cascade.
//!
//! Worklist algorithm: seed every op, pop one, erase it if trivially dead (pure,
//! no live results). Erasing drops its operand uses and re-enqueues the defs that
//! lost a user — so a chain `%a = const; %b = addi %a, %a;` with `%b` unused
//! collapses fully: erase `%b` → `%a` now has zero uses → erase `%a`.

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::old_parser::ir::module::IrModule;
use crate::old_parser::pass::{
    analysis::AnalysisManager, anchor::OpAnchor, context::PassContext, op_ref::OpRefMut,
    pass::Pass, result::PassResult,
};

use super::rewriter::Rewriter;

/// Erase all trivially-dead ops, cascading. Returns the number erased.
pub fn eliminate_dead_code(module: &mut IrModule) -> usize {
    let mut rw = Rewriter::new(module);
    rw.enqueue_all();
    while let Some(op) = rw.next() {
        if rw.is_live(op) && rw.is_trivially_dead(op) {
            rw.erase_op(op);
        }
    }
    rw.erased_count()
}

/// Pass wrapper — run DCE over the whole module. Typically last in the pipeline,
/// to sweep values left unused by earlier folds (target-eval, const-fold,
/// branch selection).
pub struct DeadCodeEliminationPass;

impl Pass for DeadCodeEliminationPass {
    fn name(&self) -> &'static str {
        "dce"
    }
    fn anchor(&self) -> OpAnchor {
        OpAnchor::Module
    }
    fn run(
        &mut self,
        mut op: OpRefMut<'_>,
        _am: &mut AnalysisManager,
        _ctx: &mut PassContext,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult {
        eliminate_dead_code(op.module_mut());
        PassResult::Success
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::old_parser::ir::ids::OpId;
    use crate::testing::compile;

    fn count_ops_named(module: &IrModule, name: &str) -> usize {
        module
            .ops
            .iter()
            .filter(|(_, o)| module.get_string(o.op_name) == name)
            .count()
    }

    fn op_named(module: &IrModule, name: &str) -> Option<OpId> {
        module
            .ops
            .iter()
            .find(|(_, o)| module.get_string(o.op_name) == name)
            .map(|(id, _)| id)
    }

    #[test]
    fn erases_single_dead_op() {
        let mut r = compile(
            r#"
            func.def @f(%n : !i32) -> !i32 {
                ^entry:
                    %dead = arith.const 0 : !i32;
                    ctrl.ret %n : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let removed = eliminate_dead_code(&mut r.module);
        assert_eq!(removed, 1, "the unused const is dead");
        assert_eq!(count_ops_named(&r.module, "arith.const"), 0);
        // The ret stays (side-effecting), as does its operand %n.
        assert_eq!(count_ops_named(&r.module, "ctrl.ret"), 1);
    }

    #[test]
    fn cascades_through_dependents() {
        // %b unused → dead. Erasing it makes %a unused → also dead. Both consts go.
        let mut r = compile(
            r#"
            func.def @f(%n : !i32) -> !i32 {
                ^entry:
                    %a = arith.const 7 : !i32;
                    %b = arith.addi %a, %a : !i32;
                    ctrl.ret %n : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let removed = eliminate_dead_code(&mut r.module);
        assert_eq!(removed, 2, "addi then its const feeder both die");
        assert_eq!(count_ops_named(&r.module, "arith.addi"), 0);
        assert_eq!(count_ops_named(&r.module, "arith.const"), 0);
    }

    #[test]
    fn keeps_live_and_side_effecting() {
        // Nothing dead here: the add feeds the ret, the ret has side effects.
        let mut r = compile(
            r#"
            func.def @f(%a : !i32, %b : !i32) -> !i32 {
                ^entry:
                    %r = arith.addi %a, %b : !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let before = r.module.ops.len();
        let removed = eliminate_dead_code(&mut r.module);
        assert_eq!(removed, 0);
        assert_eq!(r.module.ops.len(), before);
    }

    #[test]
    fn block_list_stays_walkable_after_erase() {
        // After erasing the middle op, the intrusive list must still thread
        // entry → ret with no dangling links.
        let mut r = compile(
            r#"
            func.def @f(%n : !i32) -> !i32 {
                ^entry:
                    %dead = arith.const 0 : !i32;
                    ctrl.ret %n : !i32;
            }
            "#,
        )
        .expect("parse ok");
        eliminate_dead_code(&mut r.module);

        // Walk the entry block; it should contain exactly the ret now.
        let func_op = op_named(&r.module, "ctrl.ret").expect("ret exists");
        let block = r.module.op(func_op).parent;
        let names: Vec<&str> = r
            .module
            .block_ops(block)
            .map(|oid| r.module.get_string(r.module.op(oid).op_name))
            .collect();
        assert_eq!(names, vec!["ctrl.ret"]);
    }
}
