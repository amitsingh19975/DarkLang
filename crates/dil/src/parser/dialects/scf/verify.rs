//! Checking the bodies of the parallel loops (`scf.parallel`, `scf.forall`) before anything runs: the iterations run at the same time, so a store whose address is
//! the same for all of them is a race. Only what is certain is reported: an address that depends on no induction variable of the loop, on nothing a body
//! reads from memory and on no value a nested op or loop gives. A store marked `{unchecked}` is trusted.

use dark_lang_diagnostics::errors::diganostic_error::{ParallelWritesOnePlace, ParallelWritesOverlap};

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
            let mut seen: Vec<Offset> = Vec::new();
            for store in ops_under(module, op) {
                if let Some((written, text)) = shared_write(cx.ctx(), module, op, store) {
                    let _ = written;
                    report_diag(cx, store, Severity::Error, ParallelWritesOnePlace::diag(text));
                    continue;
                }
                if let Some(why) = overlapping_write(cx.ctx(), module, op, store, &mut seen) {
                    let text = module.get_string(module.op(store).name);
                    report_diag(cx, store, Severity::Error, ParallelWritesOverlap::diag(text, &why));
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
        "llvm.store" => data.operands.get(1).map(|u| vec![u.value])?,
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

/// A store whose address is `base[iv + shift]`: what `overlapping_write` compares.
struct Offset {
    /// What is indexed (the pointer or the memref) and how (the op that scales: its attributes name the type).
    base: ValueId,
    scale: crate::parser::ir::ids::AttrId,
    iv: ValueId,
    shift: i64,
}

/// `value` is an induction variable of `loop_op` plus a number: `(the variable, the number)`.
fn iv_plus(ctx: &Context, module: &Module, loop_op: OpId, value: ValueId, depth: u32) -> Option<(ValueId, i64)> {
    if depth > 8 {
        return None;
    }
    let matchers = Matchers::new(module, ctx);
    match module.value(value).def {
        ValueDef::BlockArg { block, .. } => {
            let entry = *module
                .region(*module.op(loop_op).regions.first()?)
                .blocks
                .first()?;
            (block == entry).then_some((value, 0))
        }
        ValueDef::OpResult { op } => {
            let data = module.op(op);
            let [a, b] = &data.operands[..] else { return None };
            let constant = |v: ValueId| matchers.const_int(v).and_then(|n| i64::try_from(n).ok());
            match module.get_string(data.name) {
                "arith.addi" => iv_plus(ctx, module, loop_op, a.value, depth + 1)
                    .zip(constant(b.value))
                    .map(|((iv, c), n)| (iv, c + n))
                    .or_else(|| {
                        iv_plus(ctx, module, loop_op, b.value, depth + 1)
                            .zip(constant(a.value))
                            .map(|((iv, c), n)| (iv, c + n))
                    }),
                "arith.subi" => iv_plus(ctx, module, loop_op, a.value, depth + 1)
                    .zip(constant(b.value))
                    .map(|((iv, c), n)| (iv, c - n)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// A store to `base[iv + shift]` that races with another store in the body, or that leaves out an induction variable of the loop: the reason, when it is
/// one. `seen` holds the stores of this loop that were looked at.
fn overlapping_write(
    ctx: &Context,
    module: &Module,
    loop_op: OpId,
    store: OpId,
    seen: &mut Vec<Offset>,
) -> Option<String> {
    let data = module.op(store);
    if unchecked(ctx, module, store) {
        return None;
    }
    let (base, scale, index) = match module.get_string(data.name) {
        "memref.store" if data.operands.len() == 3 => {
            (data.operands[1].value, data.attrs, data.operands[2].value)
        }
        "llvm.store" => {
            // `llvm.getelementptr %base[%index] : (!llvm.ptr, index) -> !llvm.ptr, T`
            let ValueDef::OpResult { op } = module.value(data.operands.get(1)?.value).def else {
                return None;
            };
            let at = module.op(op);
            if module.get_string(at.name) != "llvm.getelementptr" || at.operands.len() != 2 {
                return None;
            }
            (at.operands[0].value, at.attrs, at.operands[1].value)
        }
        _ => return None,
    };
    let (iv, shift) = iv_plus(ctx, module, loop_op, index, 0)?;
    // an index that uses one induction variable of a loop that has several: the iterations that differ in the others write the same cell
    let entry = *module
        .region(*module.op(loop_op).regions.first()?)
        .blocks
        .first()?;
    if module.block(entry).args.len() > 1 {
        return Some("writes the same cell for every value of the other induction variables of the loop".into());
    }
    for earlier in seen.iter() {
        if earlier.base == base && earlier.scale == scale && earlier.iv == iv && earlier.shift != shift {
            let apart = (earlier.shift - shift).abs();
            return Some(format!(
                "writes a cell that another store of the body writes {apart} iteration(s) away"
            ));
        }
    }
    seen.push(Offset { base, scale, iv, shift });
    None
}
