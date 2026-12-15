//! Lowering `dyn` ops into `llvm` + `arith` + `builtin` + `func`.
//!
//! - `dyn.slot_word %vt, "Tr"[slot] : index` ->
//!   `llvm.getelementptr %vt[slot]`, `llvm.load`, `arith.index_cast`
//! - `dyn.call %data, %vt, "Tr"[slot](%args...) : (T...) -> R` ->
//!   `llvm.getelementptr %vt[slot]`, `llvm.load`, `builtin.unrealized_conversion_cast`,
//!   `func.call_indirect`

use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Type, TypeSig},
    },
    pass::{Effect, Pass, PassCx, PassResult},
    rewrite::{OpSpec, PatternSet, Rewriter, apply_patterns_once},
};

use super::slot_of;

fn gep_slot(rw: &mut Rewriter<'_, '_>, at: OpId, vt: ValueId, elem_ty: TypeId, slot: u32) -> Option<ValueId> {
    let ptr_ty = rw.ctx().intern_type(Type::Ptr);
    let elem_attr = rw.ctx().intern_attr(AttrValue::Type(elem_ty, TokenSpanIndex::INVALID));
    let slot_int = rw.module().intern_int(i128::from(slot));
    let idx_list = rw.ctx().intern_attr(AttrValue::List(
        vec![AttrValue::Int(slot_int, TokenSpanIndex::INVALID)],
        TokenSpanIndex::INVALID,
    ));
    let spec = OpSpec::new("llvm.getelementptr")
        .operand(vt)
        .result(ptr_ty)
        .attr("elem_type", elem_attr)
        .attr("rawConstantIndices", idx_list);
    let gep_op = rw.create_before(at, spec);
    rw.results(gep_op).first().copied()
}

pub(crate) fn patterns(set: &mut PatternSet) {
    set.on("dyn.slot_word").named("lower-dyn-slot-word").run(|rw, op| {
        let [vt] = rw.operands::<1>(op)?;
        let slot = slot_of(rw.ctx(), rw.module(), op)?;
        let res_ty = rw.module().op(op).results.first().map(|&(v, _)| rw.module().value(v).ty)?;
        if matches!(rw.ctx().get_type(res_ty), Some(Type::Ptr)) {
            let slot_ptr = gep_slot(rw, op, vt, res_ty, slot)?;
            return rw.replace_with(op, OpSpec::new("llvm.load").operand(slot_ptr).result(res_ty));
        }
        let word_bits = if rw.module().target.pointer_width() <= 32 { 32 } else { 64 };
        let word_ty = rw.ctx().intern_type(Type::Integer(word_bits));
        let slot_ptr = gep_slot(rw, op, vt, word_ty, slot)?;
        let load_op = rw.create_before(op, OpSpec::new("llvm.load").operand(slot_ptr).result(word_ty));
        let raw = *rw.results(load_op).first()?;
        rw.replace_with(op, OpSpec::new("arith.index_cast").operand(raw).result(res_ty))
    });

    set.on("dyn.call").named("lower-dyn-call").run(|rw, op| {
        let ops: SmallVec<[ValueId; 8]> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        if ops.len() < 2 {
            return None;
        }
        let data_ptr = ops[0];
        let vt_ptr = ops[1];
        let extra_args = &ops[2..];
        let slot = slot_of(rw.ctx(), rw.module(), op)?;
        let res_tys: SmallVec<[TypeId; 2]> = rw
            .module()
            .op(op)
            .results
            .iter()
            .map(|&(v, _)| rw.module().value(v).ty)
            .collect();
        let ptr_ty = rw.ctx().intern_type(Type::Ptr);
        let slot_ptr = gep_slot(rw, op, vt_ptr, ptr_ty, slot)?;
        let load_op = rw.create_before(op, OpSpec::new("llvm.load").operand(slot_ptr).result(ptr_ty));
        let raw_fn = *rw.results(load_op).first()?;

        let mut inputs = Vec::with_capacity(1 + extra_args.len());
        inputs.push(ptr_ty);
        for &arg in extra_args {
            inputs.push(rw.module().value(arg).ty);
        }
        let fn_ty = rw.ctx().intern_type(Type::Func(TypeSig {
            inputs: inputs.into(),
            outputs: res_tys.iter().copied().collect(),
        }));
        let cast_op = rw.create_before(
            op,
            OpSpec::new("builtin.unrealized_conversion_cast")
                .operand(raw_fn)
                .result(fn_ty),
        );
        let fn_val = *rw.results(cast_op).first()?;

        let mut call_spec = OpSpec::new("func.call_indirect")
            .operand(fn_val)
            .operand(data_ptr)
            .operands(extra_args);
        for &rt in &res_tys {
            call_spec = call_spec.result(rt);
        }
        rw.replace_with(op, call_spec)
    });
}

/// Standalone pass (`lower-dyn`): lowers all remaining `dyn.call` and `dyn.slot_word` ops
/// into `llvm.getelementptr` + `llvm.load` + `func.call_indirect` / `arith.index_cast`.
#[derive(Clone, Copy, Default)]
pub struct LowerDynPass;

impl Pass for LowerDynPass {
    fn name(&self) -> &'static str {
        "lower-dyn"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let mut set = PatternSet::new();
        patterns(&mut set);
        let applied = apply_patterns_once(cx, target, set)?;
        cx.stat("lowered", applied as u64);
        Ok(())
    }
}
