//! Checking the bodies of the parallel loops (`scf.parallel`, `scf.forall`) before anything runs: the iterations run at the same time, so a store whose address is
//! the same for all of them is a race. Only what is certain is reported: an address that depends on no induction variable of the loop, on nothing a body
//! reads from memory and on no value a nested op or loop gives. A store marked `{unchecked}` is trusted.

use dark_lang_diagnostics::errors::diganostic_error::ParallelWritesOnePlace;

use crate::parser::{
    ir::{
        context::Context,
        flags::OpFlags,
        ids::{BlockId, OpId, ValueId},
        module::Module,
        value::ValueDef,
        walk::ops_under,
    },
    rewrite::Matchers,
    verify::{DialectVerify, Severity, VerifyCx, report_diag},
};

use super::ScfDialect;

impl DialectVerify for ScfDialect {
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        let module = cx.module();
        for &op in ops {
            let name = module.get_string(module.op(op).name);
            if name != "scf.parallel" && name != "scf.forall" {
                continue;
            }
            for store in ops_under(module, op) {
                if let Some((written, text)) = shared_write(cx.ctx(), module, op, store) {
                    let _ = written;
                    report_diag(cx, store, Severity::Error, ParallelWritesOnePlace::diag(text));
                }
            }
        }
    }
}

/// Whether `inner` is `outer` or is under it.
fn is_under(module: &Module, mut inner: OpId, outer: OpId) -> bool {
    while inner.is_valid() {
        if inner == outer {
            return true;
        }
        let block = module.op(inner).parent;
        if !block.is_valid() {
            return false;
        }
        inner = module.region(module.block(block).parent).parent;
    }
    false
}

fn block_is_under(module: &Module, block: BlockId, outer: OpId) -> bool {
    block.is_valid() && is_under(module, module.region(module.block(block).parent).parent, outer)
}

/// Whether `value` may be different in different iterations of `loop_op`: it is an induction variable (or an argument of a block inside the body, which a
/// nested loop or region sets), or comes from an op in the body that is not pure (it reads memory, allocates, calls), has a body of its own or takes such a value. A value from outside the
/// loop, or made of those, is the same in every iteration.
fn varies(module: &Module, loop_op: OpId, value: ValueId, depth: u32) -> bool {
    if depth > 32 {
        return true;
    }
    match module.value(value).def {
        ValueDef::BlockArg { block, .. } => block_is_under(module, block, loop_op),
        ValueDef::OpResult { op } => {
            if !is_under(module, op, loop_op) || op == loop_op {
                return false;
            }
            let data = module.op(op);
            // (an op that is not pure reads memory, allocates or calls: each iteration can get something of its own)
            !data.flags.contains(OpFlags::PURE)
                || !data.regions.is_empty()
                || data
                    .operands
                    .iter()
                    .any(|u| varies(module, loop_op, u.value, depth + 1))
        }
        _ => false,
    }
}

/// The place a store in a parallel body writes, when it is the same for every iteration: the operands that make the address, and the op's name.
fn shared_write<'m>(ctx: &Context, module: &'m Module, loop_op: OpId, store: OpId) -> Option<(Vec<ValueId>, &'m str)> {
    let data = module.op(store);
    let name = module.get_string(data.name);
    let address: Vec<ValueId> = match name {
        "ptr.store" => data.operands.get(1).map(|u| vec![u.value])?,
        // the memref, then the indices
        "memref.store" => data.operands.iter().skip(1).map(|u| u.value).collect(),
        // the destination
        "memref.copy" => data.operands.get(1).map(|u| vec![u.value])?,
        _ => return None,
    };
    if address.is_empty() || unchecked(ctx, module, store) {
        return None;
    }
    if address.iter().any(|&v| varies(module, loop_op, v, 0)) {
        return None;
    }
    Some((address, name))
}

fn unchecked(ctx: &Context, module: &Module, op: OpId) -> bool {
    Matchers::new(module, ctx).attr(op, "unchecked").is_some()
}
