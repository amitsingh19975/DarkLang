//! Loop Raising (`loop-raise`): raises canonical counted `scf.while` loops into `scf.for`.
//!
//! Recognizes `scf.while` loops whose `before` region compares an `index` induction variable
//! against a loop-invariant upper bound (`slt`/`ult`) and whose `after` region increments that
//! induction variable by a loop-invariant positive constant step (`> 0`), lifting them to
//! `scf.for %iv = %lb to %ub step %step iter_args(...)` so `vrp`, `licm`, `niche-simd`, and
//! `shaped-schedule` can optimize and vectorize them.

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        module::Module,
        types::Type,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult},
    rewrite::Matchers,
};

#[derive(Debug, Default)]
pub struct LoopRaisePass;

impl Pass for LoopRaisePass {
    fn name(&self) -> &'static str {
        "loop-raise"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let while_name = cx.module().intern_string("scf.while");
        let whiles: Vec<OpId> = {
            let m = cx.module();
            if !m.ops.iter().any(|(_, op)| op.name == while_name) {
                cx.stat("raised", 0);
                return Ok(());
            }
            ops_under(m, target)
                .into_iter()
                .filter(|&op| m.op(op).name == while_name)
                .collect()
        };
        if whiles.is_empty() {
            cx.stat("raised", 0);
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut ed = cx.edit()?;
        let mut raised = 0u64;
        loop {
            let mut progress = false;
            for &op in &whiles {
                if !ed.module().ops.contains(op) || !ed.module().op(op).parent.is_valid() {
                    continue;
                }
                if let Some(plan) = match_counted_while(ed.module(), ctx, ed.uses(), op) {
                    apply_raise(&mut ed, ctx, plan);
                    raised += 1;
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        drop(ed);
        cx.stat("raised", raised);
        Ok(())
    }
}

struct RaisePlan {
    while_op: OpId,
    after_blk: BlockId,
    yield_op: OpId,
    iv_idx: usize,
    lb: ValueId,
    ub: ValueId,
    step: ValueId,
    iv_add_op: OpId,
}

fn is_inside(module: &Module, ancestor: OpId, mut blk: BlockId) -> bool {
    while blk.is_valid() {
        let reg = module.block(blk).parent;
        if !reg.is_valid() {
            return false;
        }
        let parent_op = module.region(reg).parent;
        if parent_op == ancestor {
            return true;
        }
        if !parent_op.is_valid() {
            return false;
        }
        blk = module.op(parent_op).parent;
    }
    false
}

fn is_loop_invariant(module: &Module, ctx: &Context, while_op: OpId, v: ValueId) -> bool {
    let m = Matchers::new(module, ctx);
    if let Some(def) = m.defining_op(v) {
        return !is_inside(module, while_op, module.op(def).parent);
    }
    // Block argument: check its owning block isn't inside `while_op`.
    if let crate::parser::ir::value::ValueDef::BlockArg { block, .. } = module.value(v).def {
        return !is_inside(module, while_op, block);
    }
    false
}

fn match_counted_while(
    module: &Module,
    ctx: &Context,
    uses: &crate::parser::pass::UseIndex,
    op: OpId,
) -> Option<RaisePlan> {
    if module.get_string(module.op(op).name) != "scf.while" {
        return None;
    }
    let data = module.op(op);
    if data.regions.len() != 2 || data.operands.is_empty() || data.results.len() != data.operands.len() {
        return None;
    }
    let before_r = data.regions[0];
    let after_r = data.regions[1];
    if module.region(before_r).blocks.len() != 1 || module.region(after_r).blocks.len() != 1 {
        return None;
    }
    let before_blk = module.region(before_r).blocks[0];
    let after_blk = module.region(after_r).blocks[0];
    let n = data.operands.len();
    if module.block(before_blk).args.len() != n || module.block(after_blk).args.len() != n {
        return None;
    }
    let before_ops: Vec<OpId> = module.block_ops(before_blk).collect();
    if before_ops.len() != 2 {
        return None;
    }
    let cmp_op = before_ops[0];
    let cond_op = before_ops[1];
    if module.get_string(module.op(cmp_op).name) != "arith.cmpi"
        || module.get_string(module.op(cond_op).name) != "scf.condition"
    {
        return None;
    }
    let m = Matchers::new(module, ctx);
    let pred = match m.attr(cmp_op, "predicate")? {
        AttrValue::Str(s, _) => module.get_string(*s),
        _ => return None,
    };
    if !matches!(pred, "slt" | "ult") {
        return None;
    }
    let cmp_lhs = module.op(cmp_op).operands.first()?.value;
    let cmp_rhs = module.op(cmp_op).operands.get(1)?.value;
    let cmp_res = module.op(cmp_op).results.first()?.0;

    // `scf.condition(%cmp_res) %b0, %b1, ...` must pass all `before_blk` args 1-to-1.
    let cond_operands = &module.op(cond_op).operands;
    if cond_operands.len() != 1 + n || cond_operands[0].value != cmp_res {
        return None;
    }
    let before_args = &module.block(before_blk).args;
    for i in 0..n {
        if cond_operands[1 + i].value != before_args[i] {
            return None;
        }
    }

    // Identify the induction variable index (`Type::Index` only, as `scf.for` requires `index`).
    let iv_idx = before_args.iter().position(|&a| a == cmp_lhs)?;
    if !matches!(ctx.get_type(module.value(cmp_lhs).ty.base()), Some(Type::Index)) {
        return None;
    }
    if !is_loop_invariant(module, ctx, op, cmp_rhs) {
        return None;
    }
    // Final IV result of `scf.while` must be unused outside the loop.
    if !uses.uses_of(data.results[iv_idx].0).is_empty() {
        return None;
    }

    // Check `after_blk` ends in `scf.yield` where slot `iv_idx` is `%after_iv + %step` (`step > 0`).
    let yield_op = module.block_tail(after_blk);
    if !yield_op.is_valid() || module.get_string(module.op(yield_op).name) != "scf.yield" {
        return None;
    }
    if module.op(yield_op).operands.len() != n {
        return None;
    }
    let after_iv = module.block(after_blk).args[iv_idx];
    let next_iv = module.op(yield_op).operands[iv_idx].value;
    let add_op = m.defining_op(next_iv)?;
    if module.get_string(module.op(add_op).name) != "arith.addi" || module.op(add_op).operands.len() != 2 {
        return None;
    }
    let a0 = module.op(add_op).operands[0].value;
    let a1 = module.op(add_op).operands[1].value;
    let step = if a0 == after_iv {
        a1
    } else if a1 == after_iv {
        a0
    } else {
        return None;
    };
    if !is_loop_invariant(module, ctx, op, step) {
        return None;
    }
    // Step must be a strictly positive constant so `scf.for` semantics match `while i < ub`.
    let step_c = m.const_value(step)?.to_i128()?;
    if step_c <= 0 {
        return None;
    }
    // Ensure `add_op` isn't used for anything else if we erase it (if it is, `simplify` will keep it!).
    Some(RaisePlan {
        while_op: op,
        after_blk,
        yield_op,
        iv_idx,
        lb: data.operands[iv_idx].value,
        ub: cmp_rhs,
        step,
        iv_add_op: add_op,
    })
}

fn apply_raise(ed: &mut Editor<'_>, ctx: &Context, plan: RaisePlan) {
    let RaisePlan {
        while_op,
        after_blk,
        yield_op,
        iv_idx,
        lb,
        ub,
        step,
        iv_add_op,
    } = plan;

    let old_operands: Vec<ValueId> = ed.module().op(while_op).operands.iter().map(|u| u.value).collect();
    let old_results: Vec<ValueId> = ed.module().op(while_op).results.iter().map(|&(v, _)| v).collect();
    let old_bargs: Vec<ValueId> = ed.module().block(after_blk).args.to_vec();

    // Build `scf.for %iv = %lb to %ub step %step iter_args(...) -> (...)`.
    let mut for_operands = vec![lb, ub, step];
    let mut for_res_tys: Vec<TypeId> = Vec::with_capacity(old_results.len() - 1);
    for (i, &opv) in old_operands.iter().enumerate() {
        if i != iv_idx {
            for_operands.push(opv);
            for_res_tys.push(ed.module().value(old_results[i]).ty);
        }
    }

    let for_op = ed.create_op_before(ctx, while_op, "scf.for", &for_operands, &for_res_tys, &[]);
    ed.copy_loc(for_op, while_op);
    ed.adopt_region(for_op, while_op, 1);

    // Update `scf.yield` to drop slot `iv_idx`.
    let new_yield_ops: Vec<ValueId> = ed
        .module()
        .op(yield_op)
        .operands
        .iter()
        .enumerate()
        .filter_map(|(i, u)| (i != iv_idx).then_some(u.value))
        .collect();
    ed.set_operands(yield_op, &new_yield_ops);

    // Erase the dead IV increment if it has no remaining uses.
    if ed.uses().uses_of(ed.module().op(iv_add_op).results[0].0).is_empty() {
        ed.erase_op(iv_add_op);
    }

    // Reorder `after_blk` args if `iv_idx != 0` so `%iv` is block arg 0.
    if iv_idx != 0 {
        let mut reordered_tys = vec![ed.module().value(old_bargs[iv_idx]).ty];
        for (i, &ba) in old_bargs.iter().enumerate() {
            if i != iv_idx {
                reordered_tys.push(ed.module().value(ba).ty);
            }
        }
        let new_bargs: Vec<ValueId> = reordered_tys
            .iter()
            .map(|&ty| ed.add_block_arg(after_blk, ty))
            .collect();
        ed.replace_all_uses(old_bargs[iv_idx], new_bargs[0]);
        let mut slot = 1;
        for (i, &ba) in old_bargs.iter().enumerate() {
            if i != iv_idx {
                ed.replace_all_uses(ba, new_bargs[slot]);
                slot += 1;
            }
        }
        for i in (0..old_bargs.len()).rev() {
            ed.remove_block_arg(after_blk, i, &[]);
        }
    }

    // Replace uses of `while_op` results with `for_op` results.
    let for_results: Vec<ValueId> = ed.module().op(for_op).results.iter().map(|&(v, _)| v).collect();
    let mut rslot = 0;
    for (i, &old_r) in old_results.iter().enumerate() {
        if i != iv_idx {
            ed.replace_all_uses(old_r, for_results[rslot]);
            rslot += 1;
        }
    }
    ed.erase_op(while_op);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            ir::dumper::Writer,
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run as parse_ir,
        vm::{Value, Vm},
    };

    #[test]
    fn raises_counted_while_to_scf_for_and_preserves_semantics() {
        let src = r#"
func.func @sum_while(%n: index) -> i64 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z = arith.constant 0 : i64
    %r0, %r1 = scf.while (%i = %c0, %acc = %z) : (index, i64) -> (index, i64) {
        %cond = arith.cmpi ult, %i, %n : index
        scf.condition(%cond) %i, %acc : index, i64
    } do {
    ^bb0(%i2: index, %acc2: i64):
        %iv64 = arith.index_cast %i2 : index to i64
        %nacc = arith.addi %acc2, %iv64 : i64
        %ni = arith.addi %i2, %c1 : index
        scf.yield %ni, %nacc : index, i64
    }
    func.return %r1 : i64
}
"#;
        let mut c = parse_ir(src);
        assert!(!c.has_error, "parse error:\n{}", c.diagnostics);
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipeline = Pipeline::parse("loop-raise, verify-structure, verify-types", &reg).expect("pipeline");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        pm.run(&c.ctx, &mut c.module, &consumer, &codes)
            .unwrap_or_else(|_| panic!("failed:\n{}", capture.take()));
        let mut text = String::new();
        Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(text.contains("scf.for"), "expected raised scf.for:\n{text}");
        assert!(!text.contains("scf.while"), "scf.while must be gone:\n{text}");

        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(&text).expect("vm load");
        assert_eq!(vm.call("sum_while", &[Value::Int(10)]), Ok(Value::Int(45)));
    }
}
