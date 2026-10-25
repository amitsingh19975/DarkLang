//! `PrimitiveConstFold` — fold `arith` binary ops whose operands are constants.
//!
//! Runs after `TargetEval` (which turns target queries into `arith.const`) and
//! before `FoldConstScfIf`, so combined predicates collapse to a single
//! constant the branch fold can use — e.g. `has_feature("avx") and
//! has_feature("avx2")` becomes `arith.andi (const true) (const true)` → `const
//! true`. Folds to fixpoint so trees of combined target ops collapse fully.
//!
//! Handles integer arithmetic (`addi`/`subi`/`muli`/`divsi`/`divui`) and
//! bitwise/boolean (`andi`/`ori`/`xori`) on both `!bool` and integer operands.
//! `arith.cmpi` (needs predicate decode) is left for later. Each fold is an
//! in-place rewrite to `arith.const`, so the result value/type/users are
//! unchanged and the use-map stays valid.

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::old_parser::ir::{
    block::OpDetail,
    ids::{AttrId, OpId, ValueId},
    loc::TokenSpanIndex,
    module::IrModule,
    operand::IrOperand,
    value::ValueDef,
};
use crate::old_parser::op::OpFlags;
use crate::old_parser::pass::{
    analysis::AnalysisManager, anchor::OpAnchor, context::PassContext, op_ref::OpRefMut,
    pass::Pass, result::PassResult,
};

/// A folded constant operand value.
#[derive(Clone, Copy)]
enum ConstVal {
    Bool(bool),
    Int(i64),
}

/// Resolve an SSA value to its constant value, if it is an `arith.const`.
fn const_val(module: &IrModule, v: ValueId) -> Option<ConstVal> {
    let ValueDef::OpResult { op, .. } = module.value(v).def else {
        return None;
    };
    let o = module.op(op);
    if module.get_string(o.op_name) != "arith.const" {
        return None;
    }
    match o.operands.first()? {
        IrOperand::BoolLit(b) => Some(ConstVal::Bool(*b)),
        IrOperand::IntLit { id, neg, .. } => {
            let n = module.get_int(*id)?;
            Some(ConstVal::Int(if *neg { -n } else { n }))
        }
        _ => None,
    }
}

/// Compute `op_name` on two constant operands, if foldable.
fn eval_binary(op_name: &str, a: ConstVal, b: ConstVal) -> Option<ConstVal> {
    use ConstVal::*;
    Some(match (op_name, a, b) {
        ("arith.addi", Int(x), Int(y)) => Int(x.wrapping_add(y)),
        ("arith.subi", Int(x), Int(y)) => Int(x.wrapping_sub(y)),
        ("arith.muli", Int(x), Int(y)) => Int(x.wrapping_mul(y)),
        ("arith.divsi" | "arith.divui", Int(_), Int(0)) => return None, // div-by-zero
        ("arith.divsi" | "arith.divui", Int(x), Int(y)) => Int(x / y),

        // Bitwise / boolean — same op on either operand kind.
        ("arith.andi", Bool(x), Bool(y)) => Bool(x && y),
        ("arith.ori", Bool(x), Bool(y)) => Bool(x || y),
        ("arith.xori", Bool(x), Bool(y)) => Bool(x ^ y),
        ("arith.andi", Int(x), Int(y)) => Int(x & y),
        ("arith.ori", Int(x), Int(y)) => Int(x | y),
        ("arith.xori", Int(x), Int(y)) => Int(x ^ y),
        _ => return None,
    })
}

/// Fold constant `arith` binary ops to fixpoint. Returns total folds.
pub fn primitive_const_fold(module: &mut IrModule) -> usize {
    let const_name = module.intern_string("arith.const");
    let mut total = 0;

    loop {
        let ops: Vec<OpId> = module.ops.iter().map(|(id, _)| id).collect();
        let mut folded = 0;
        for op in ops {
            let name = module.get_string(module.op(op).op_name);
            // Need exactly two SSA operands.
            let (a_v, b_v) = match module.op(op).operands.as_slice() {
                [IrOperand::Ssa(a), IrOperand::Ssa(b)] => (*a, *b),
                _ => continue,
            };
            let (Some(a), Some(b)) = (const_val(module, a_v), const_val(module, b_v)) else {
                continue;
            };
            let Some(result) = eval_binary(name, a, b) else {
                continue;
            };
            let operand = match result {
                ConstVal::Bool(v) => IrOperand::BoolLit(v),
                ConstVal::Int(v) => {
                    // Preserve the op's result type for the new constant.
                    let ty = module
                        .op(op)
                        .type_sig
                        .as_ref()
                        .and_then(|s| s.outputs.first().copied());
                    IrOperand::IntLit {
                        id: module.intern_int(v),
                        ty: ty.unwrap_or_default(),
                        neg: false,
                    }
                }
            };
            let o = module.op_mut(op);
            o.op_name = const_name;
            o.dialect = Some("arith");
            o.operands = vec![operand];
            o.operand_spans = vec![TokenSpanIndex::INVALID];
            o.attrs = AttrId::INVALID;
            o.flags = OpFlags::PURE;
            o.detail = OpDetail::None;
            folded += 1;
        }
        total += folded;
        if folded == 0 {
            break;
        }
    }
    total
}

/// Pass wrapper.
pub struct PrimitiveConstFoldPass;

impl Pass for PrimitiveConstFoldPass {
    fn name(&self) -> &'static str {
        "primitive-const-fold"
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
        primitive_const_fold(op.module_mut());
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
    fn folds_integer_add_chain() {
        // (2 + 3) + 4 → 9, all addi gone.
        let mut r = compile(
            r#"
            func.def @f() -> !i32 {
                ^entry:
                    %a = arith.const 2 : !i32;
                    %b = arith.const 3 : !i32;
                    %c = arith.const 4 : !i32;
                    %s1 = arith.addi %a, %b : !i32;
                    %s2 = arith.addi %s1, %c : !i32;
                    ctrl.ret %s2 : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let n = primitive_const_fold(&mut r.module);
        assert_eq!(n, 2, "both addi fold");
        assert_eq!(count_named(&r.module, "arith.addi"), 0);
    }

    #[test]
    fn folds_boolean_and() {
        let mut r = compile(
            r#"
            func.def @f() -> !bool {
                ^entry:
                    %t = arith.const true : !bool;
                    %f = arith.const false : !bool;
                    %r = arith.andi %t, %f : !bool;
                    ctrl.ret %r : !bool;
            }
            "#,
        )
        .expect("parse ok");
        // Track the andi op — the in-place fold keeps its id.
        let andi = r
            .module
            .ops
            .iter()
            .find(|(_, o)| r.module.get_string(o.op_name) == "arith.andi")
            .map(|(id, _)| id)
            .expect("andi present");

        let n = primitive_const_fold(&mut r.module);
        assert_eq!(n, 1);
        assert_eq!(count_named(&r.module, "arith.andi"), 0);

        // That op is now `arith.const false` (true && false).
        let o = r.module.op(andi);
        assert_eq!(r.module.get_string(o.op_name), "arith.const");
        assert!(matches!(
            o.operands.first(),
            Some(IrOperand::BoolLit(false))
        ));
    }
}
