use dark_lang_common::index::Index;
use smallvec::SmallVec;

use crate::parser::{
    dialect::{InferCtx, InferOutcome, TypeInfer},
    dialects::ctrl::{CtrlDialect, ops::CtrlOp},
    ir::ids::TypeId,
};

impl TypeInfer for CtrlDialect {
    fn infer(&self, cx: &InferCtx<'_>) -> InferOutcome {
        let op_name = cx.module.get_string(cx.op.op_name);
        if !matches!(CtrlOp::parse(op_name), Some(CtrlOp::Ret | CtrlOp::Yield)) {
            return InferOutcome::Deferred;
        }
        if cx.operands.iter().any(|ty| !ty.is_valid()) {
            return InferOutcome::Deferred;
        }

        // Terminators have no SSA results, but their operand tuple is their
        // semantic output: `ret` sends it to the caller and `yield` sends it to
        // the enclosing region-bearing op. The fixed-point engine records this
        // tuple on the terminator signature and uses `yield` to infer its parent.
        InferOutcome::Inferred {
            outputs: SmallVec::<[TypeId; 2]>::from_slice(cx.operands),
        }
    }
}
