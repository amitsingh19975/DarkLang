//! `TargetEval` — fold target/triplet predicate ops to constants.
//!
//! Evaluates `target.*` query ops against `module.target` and rewrites each into
//! a plain `arith.const`, so the rest of the pipeline (notably `FoldConstScfIf`)
//! only ever deals with ordinary constants — it needn't know about the target
//! dialect. This is what makes `scf.if (target.has_feature …)` a compile-time
//! branch: the predicate becomes `arith.const true/false`, then the `scf.if`
//! folds away.
//!
//! Runs after verify, before `FoldConstScfIf`. The rewrite is **in place**: the
//! op's result value (and its type + users) are unchanged — only the op-name,
//! operands, attrs, and flags change — so no RAUW / use-map patching is needed.
//!
//! Currently handles the boolean predicate `target.has_feature`. The
//! value-returning queries (`target.arch`/`os`/`pointer_width`/…) fold to integer
//! constants the same way once needed.

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_features::cpu::get_cache_line_size;
use dark_lang_features::predicate::{Predicate, PredicateContext};

use crate::old_parser::ir::{
    attr::{IrAttrKey, IrAttrValue},
    block::OpDetail,
    context::Context,
    ids::{AttrId, OpId},
    loc::TokenSpanIndex,
    module::IrModule,
    operand::IrOperand,
    types::IrType,
};
use crate::old_parser::op::OpFlags;
use crate::old_parser::ops::target::TargetOp;
use crate::old_parser::pass::{
    analysis::AnalysisManager, anchor::OpAnchor, context::PassContext, op_ref::OpRefMut,
    pass::Pass, result::PassResult,
};

/// Read a string attr by (ident) key off an op's attr dict.
fn str_attr(ctx: &Context, module: &IrModule, attrs: AttrId, key: IdentifierId) -> Option<String> {
    let dict = ctx.get_attr(attrs)?;
    for (k, v) in dict.iter() {
        if let (IrAttrKey::Ident(id, _), IrAttrValue::Str(sid, _)) = (k, v) {
            if *id == key {
                return Some(module.get_string(*sid).to_string());
            }
        }
    }
    None
}

/// Evaluate `target.*` query ops against `module.target`, rewriting each to an
/// `arith.const`. Booleans (`has_feature`) → `BoolLit`; everything else →
/// integer `IntLit` (`!index`). Returns the count folded.
///
/// `target.vendor` is skipped — the triple carries no vendor yet.
/// `cache_line_size`/`num_cores` are host-runtime values (not in the triple),
/// folded from host detection — correct for non-cross-compile comptime.
pub fn eval_target_ops(module: &mut IrModule, ctx: &Context) -> usize {
    let target = module.target;
    let feature_key = module.intern_ident("feature");
    let const_name = module.intern_string("arith.const");
    let index_ty = ctx.intern_type(IrType::Index);

    let ops: Vec<(OpId, TargetOp)> = module
        .ops
        .iter()
        .filter_map(|(id, o)| TargetOp::parse(module.get_string(o.op_name)).map(|t| (id, t)))
        .collect();

    let mut folded = 0;
    for (op, kind) in ops {
        let operand = match kind {
            TargetOp::HasFeature => {
                let attrs = module.op(op).attrs;
                let Some(feat) = str_attr(ctx, module, attrs, feature_key) else {
                    continue;
                };
                let v = PredicateContext::for_target(target).evaluate(&Predicate::Feature(feat));
                IrOperand::BoolLit(v)
            }
            // No vendor in the triple yet — leave it for codegen.
            TargetOp::Vendor => continue,
            int_op => {
                let n: i64 = match int_op {
                    TargetOp::PointerWidth => target.arch.bits() as i64,
                    TargetOp::WordSize => target.arch.pointer_size() as i64,
                    TargetOp::Endianness => i64::from(!target.arch.is_little_endian()),
                    TargetOp::Arch => target.arch.target_id() as i64,
                    TargetOp::Os => target.os.target_id() as i64,
                    TargetOp::CacheLineSize => get_cache_line_size() as i64,
                    TargetOp::NumCores => std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1) as i64,
                    TargetOp::HasFeature | TargetOp::Vendor => unreachable!(),
                };
                IrOperand::IntLit {
                    id: module.intern_int(n),
                    ty: index_ty,
                    neg: false,
                }
            }
        };

        // In-place rewrite to `arith.const`. The result value + its type + users
        // are untouched, so the use-map stays valid without any RAUW.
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
    folded
}

/// Pass wrapper.
pub struct TargetEvalPass;

impl Pass for TargetEvalPass {
    fn name(&self) -> &'static str {
        "target-eval"
    }

    fn anchor(&self) -> OpAnchor {
        OpAnchor::Module
    }

    fn run(
        &mut self,
        mut op: OpRefMut<'_>,
        _am: &mut AnalysisManager,
        ctx: &mut PassContext,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult {
        let ir_ctx = ctx.ir_ctx.clone();
        eval_target_ops(op.module_mut(), &ir_ctx);
        PassResult::Success
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::compile;

    fn op_kind(module: &IrModule, op: OpId) -> &'static str {
        module.get_string(module.op(op).op_name)
    }

    #[test]
    fn has_feature_folds_to_const() {
        // `neon` is present on the aarch64 host; on x86 it would fold to false.
        // We assert it becomes *some* arith.const bool (host-dependent value).
        let mut r = compile(
            r#"
            func.def @f() -> !bool {
                ^entry:
                    %h = target.has_feature #{ feature = "neon" };
                    ctrl.ret %h : !bool;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        let n = eval_target_ops(&mut r.module, &ctx);
        assert_eq!(n, 1);

        // The op is now arith.const with a BoolLit operand.
        let cst = r
            .module
            .ops
            .iter()
            .find(|(_, o)| r.module.get_string(o.op_name) == "arith.const")
            .map(|(id, _)| id)
            .expect("rewritten to arith.const");
        assert_eq!(op_kind(&r.module, cst), "arith.const");
        assert!(matches!(
            r.module.op(cst).operands.first(),
            Some(IrOperand::BoolLit(_))
        ));
        // No target.has_feature left.
        assert!(
            !r.module
                .ops
                .iter()
                .any(|(_, o)| r.module.get_string(o.op_name) == "target.has_feature")
        );
    }

    #[test]
    fn pointer_width_folds_to_int_const() {
        let mut r = compile(
            r#"
            func.def @f() -> !index {
                ^entry:
                    %w = target.pointer_width;
                    ctrl.ret %w : !index;
            }
            "#,
        )
        .expect("parse ok");
        let ctx = r.ctx.clone();
        let n = eval_target_ops(&mut r.module, &ctx);
        assert_eq!(n, 1);
        let cst = r
            .module
            .ops
            .iter()
            .find(|(_, o)| r.module.get_string(o.op_name) == "arith.const")
            .map(|(id, _)| id)
            .expect("rewritten to arith.const");
        assert!(matches!(
            r.module.op(cst).operands.first(),
            Some(IrOperand::IntLit { .. })
        ));
        assert!(
            !r.module
                .ops
                .iter()
                .any(|(_, o)| r.module.get_string(o.op_name) == "target.pointer_width")
        );
    }
}
