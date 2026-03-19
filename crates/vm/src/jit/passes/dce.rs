use crate::jit::{
    func_id::FuncId,
    hir::{HirFunc, HirId, HirOp},
    value::ConstVal,
};

use super::pass::FuncPass;

pub struct DcePass;

impl FuncPass for DcePass {
    fn name(&self) -> &'static str {
        "dce"
    }

    fn run(
        &mut self,
        fid: FuncId,
        analysis: &mut crate::jit::func_analysis::FuncAnalysis,
        ctx: &super::pass::PassContext,
    ) -> super::pass::PassResult {
        let mut m = ctx.module.borrow_mut();
        let func = m.func_info_mut(fid);

        let mut changed = true;
        let mut any_changed = false;

        while changed {
            changed = false;

            for bid in func.rpo() {
                let insts: Vec<HirId> = func.block(bid).insts.clone();

                for nid in insts {
                    if is_trivially_dead(func, nid) {
                        func.block_mut(bid).insts.retain(|&id| id != nid);
                        changed = true;
                        any_changed = true;
                    }
                }
            }
        }

        if any_changed {
            analysis.on_node_changed();
        }

        super::pass::PassResult {
            changed: any_changed,
            errors: vec![],
        }
    }
}

fn is_trivially_dead(func: &HirFunc, nid: HirId) -> bool {
    let node = func.node(nid);

    // Has uses
    if func.use_count(nid) > 0 {
        return false;
    }

    // Must have no side effects.
    match &node.op {
        // Undef tombstones left by InstCombine.
        HirOp::Const(ConstVal::Undef) => true,
        // Pure value-producing nodes with no uses.
        HirOp::Const(_)
        | HirOp::BinOp(_)
        | HirOp::UnaryOp(_)
        | HirOp::Cmp(_)
        | HirOp::Cast(_)
        | HirOp::Select
        | HirOp::GetElemPtr
        | HirOp::Param(_)
        | HirOp::FuncAddr(_)
        | HirOp::StaticAddr(_)
        | HirOp::DataAddr(_) => true,
        // Everything else has side effects or is structural.
        _ => false,
    }
}
