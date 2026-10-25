//! `FoldConstScfIf` — compile-time branch selection.
//!
//! An `scf.if` whose condition is a statically-known boolean is resolved now:
//! the taken branch is inlined into the parent, the op's results are replaced by
//! the branch's `scf.yield` values, and the op + both regions are erased. This
//! is what makes `scf.if` double as conditional compilation — a target/triplet
//! predicate (or any `#const`) folds the condition to a constant, and the
//! not-taken branch (with any cross-arch asm in it) disappears before comptime
//! marking + the blocker check ever see it.
//!
//! Runs after verify. Only single-block branches fold here (the common
//! straight-line case); multi-block `scf.if` is left for scf→cf lowering.

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::old_parser::ir::{ids::ValueId, module::IrModule, operand::IrOperand, value::ValueDef};
use crate::old_parser::pass::{
    analysis::AnalysisManager, anchor::OpAnchor, context::PassContext, op_ref::OpRefMut,
    pass::Pass, result::PassResult,
};
use crate::old_parser::rewrite::Rewriter;

/// If `v` is the result of an `arith.const` boolean, return its value. Target
/// predicates are already lowered to `arith.const` by `TargetEvalPass`, so this
/// only needs to recognise plain constants.
fn const_bool(module: &IrModule, v: ValueId) -> Option<bool> {
    let ValueDef::OpResult { op, .. } = module.value(v).def else {
        return None;
    };
    let o = module.op(op);
    if module.get_string(o.op_name) != "arith.const" {
        return None;
    }
    match o.operands.first() {
        Some(IrOperand::BoolLit(b)) => Some(*b),
        _ => None,
    }
}

/// Fold every `scf.if` with a constant condition. Returns the count folded.
pub fn fold_const_scf_if(module: &mut IrModule) -> usize {
    let mut rw = Rewriter::new(module);

    let mut scf_ifs = Vec::new();
    for (id, o) in rw.module().ops.iter() {
        if rw.module().get_string(o.op_name) == "scf.if" {
            scf_ifs.push(id);
        }
    }

    let mut folded = 0;
    for op in scf_ifs {
        if !rw.is_live(op) {
            continue;
        }
        // Condition = operand 0; must resolve to a constant bool.
        let cond = match rw.op(op).operands.first() {
            Some(IrOperand::Ssa(v)) => *v,
            _ => continue,
        };
        let Some(taken_first) = const_bool(rw.module(), cond) else {
            continue;
        };
        let regions = rw.op(op).regions.clone();
        if regions.len() < 2 {
            continue;
        }
        let taken = regions[if taken_first { 0 } else { 1 }];

        // Single-block branch only; otherwise leave it for scf→cf.
        let Some(yielded) = rw.inline_region_before(taken, op) else {
            continue;
        };

        let results = rw.op(op).results.clone();
        for (&r, &y) in results.iter().zip(yielded.iter()) {
            rw.replace_all_uses(r, y);
        }
        rw.erase_op_recursive(op);
        folded += 1;
    }
    folded
}

/// Pass wrapper — runs `fold_const_scf_if` over the module.
pub struct FoldConstScfIfPass;

impl Pass for FoldConstScfIfPass {
    fn name(&self) -> &'static str {
        "fold-const-scf-if"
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
        fold_const_scf_if(op.module_mut());
        PassResult::Success
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::compile;

    fn count_named(module: &IrModule, name: &str) -> usize {
        module
            .ops
            .iter()
            .filter(|(_, o)| module.get_string(o.op_name) == name)
            .count()
    }

    #[test]
    fn folds_true_branch() {
        let mut r = compile(
            r#"
            func.def @f() -> !i32 {
                ^entry:
                    %c = arith.const true;
                    %r = scf.if %c : !bool {
                        ^then:
                            %a = arith.const 1 : !i32;
                            scf.yield %a : !i32;
                    } {
                        ^else:
                            %b = arith.const 2 : !i32;
                            scf.yield %b : !i32;
                    } : !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let n = fold_const_scf_if(&mut r.module);
        assert_eq!(n, 1, "the const scf.if folds");
        assert_eq!(count_named(&r.module, "scf.if"), 0, "scf.if gone");
        // Taken branch's const(1) survives; the else const(2) is erased.
        assert_eq!(
            count_named(&r.module, "arith.const"),
            2,
            "const true + const 1 remain"
        );
    }

    #[test]
    fn leaves_dynamic_if() {
        let mut r = compile(
            r#"
            func.def @f(%c : !bool) -> !i32 {
                ^entry:
                    %r = scf.if %c : !bool {
                        ^then:
                            %a = arith.const 1 : !i32;
                            scf.yield %a : !i32;
                    } {
                        ^else:
                            %b = arith.const 2 : !i32;
                            scf.yield %b : !i32;
                    } : !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let n = fold_const_scf_if(&mut r.module);
        assert_eq!(n, 0, "dynamic condition — not folded");
        assert_eq!(count_named(&r.module, "scf.if"), 1);
    }
}
