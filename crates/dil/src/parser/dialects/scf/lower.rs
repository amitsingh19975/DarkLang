//! `scf` to `cf`: a loop becomes blocks and branches.
//!
//! ```text
//! scf.for %i = %lb to %ub step %s iter_args(%a = %x) -> (T) { …  scf.yield %n }
//!
//!  init:  …  cf.br ^cond(%lb, %x)
//!  cond(%i, %a):  %c = arith.cmpi slt, %i, %ub
//!                 cf.cond_br %c, ^body(%i, %a), ^end(%a)
//!  body(%i, %a):  …  %next = arith.addi %i, %s   cf.br ^cond(%next, %n)
//!  end(%r):  the ops that followed the loop, reading %r where they read its result
//! ```
//!
//! The values the loop carries travel as block arguments, so the result is already SSA with no
//! memory involved. The bound is compared signed (`slt`), as MLIR does.

use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::Type,
    },
    rewrite::{OpSpec, Outcome, PatternSet, Rewriter},
};

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("scf.for").named("scf-for-to-cf").run(lower_for);
    set.on("scf.while")
        .named("scf-while-to-cf")
        .run(lower_while);
}

fn is_named(rw: &Rewriter<'_, '_>, op: OpId, name: &str) -> bool {
    let m = rw.module();
    m.get_string(m.op(op).name) == name
}

fn operands_of(rw: &Rewriter<'_, '_>, op: OpId) -> SmallVec<[ValueId; 6]> {
    rw.module()
        .op(op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect()
}

fn result_types(rw: &Rewriter<'_, '_>, op: OpId) -> SmallVec<[TypeId; 2]> {
    let m = rw.module();
    m.op(op)
        .results
        .iter()
        .map(|&(v, _)| m.value(v).ty)
        .collect()
}

/// Where the loop sits and what comes after it. `None` when the op is not where a lowering can
/// cut: no op follows it, so the block has no terminator (broken IR; leave it to the verifier).
struct Site {
    block: BlockId,
    region: crate::parser::ir::ids::RegionId,
    next: OpId,
}

fn site(rw: &Rewriter<'_, '_>, op: OpId) -> Option<Site> {
    let m = rw.module();
    let (block, next) = (m.op(op).parent, m.op(op).next);
    (block.is_valid() && next.is_valid()).then(|| Site {
        block,
        region: m.block(block).parent,
        next,
    })
}

/// Cuts the block after the loop: the ops that follow it move to a block that takes the loop's
/// results as arguments.
fn cut_after(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    site: &Site,
) -> (BlockId, SmallVec<[ValueId; 2]>) {
    let end = rw.split_block(site.next);
    let args = result_types(rw, op)
        .into_iter()
        .map(|ty| rw.add_block_arg(end, ty))
        .collect();
    (end, args)
}

fn lower_for(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let operands = operands_of(rw, op);
    let body = *rw.module().op(op).regions.first()?;
    let entry = *rw.module().region(body).blocks.first()?;
    let site = site(rw, op)?;
    if operands.len() < 3 {
        return None;
    }
    let (lb, ub, step) = (operands[0], operands[1], operands[2]);
    let inits = &operands[3..];
    let iv_ty = rw.module().value(lb).ty;
    let carried = result_types(rw, op);
    let body_blocks = rw.blocks_of(body);

    let (end, results) = cut_after(rw, op, &site);
    let mut cond_tys: SmallVec<[TypeId; 3]> = SmallVec::new();
    cond_tys.push(iv_ty);
    cond_tys.extend(carried.iter().copied());
    let cond = rw.create_block(site.region, Some(site.block), &cond_tys);
    let cond_args = rw.block_args(cond);
    rw.inline_region_after(body, cond);

    // every `scf.yield` of the body steps the counter and goes round again
    let iv = rw.block_args(entry)[0];
    for block in body_blocks {
        let Some(term) = rw
            .terminator(block)
            .filter(|&t| is_named(rw, t, "scf.yield"))
        else {
            continue;
        };
        let yielded = operands_of(rw, term);
        let next = rw.create_before(
            term,
            OpSpec::new("arith.addi")
                .operands(&[iv, step])
                .result(iv_ty),
        );
        let mut args: SmallVec<[ValueId; 4]> = SmallVec::new();
        args.push(rw.results(next)[0]);
        args.extend(yielded);
        rw.create_before(term, OpSpec::new("cf.br").successor(cond, &args));
        rw.erase(term);
    }

    // the test: stay in the loop while the counter is below the bound
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let slt = rw.module().intern_string("slt");
    let predicate = rw
        .ctx()
        .intern_attr(AttrValue::Str(slt, TokenSpanIndex::INVALID));
    let test = rw.create_at_end(
        cond,
        OpSpec::new("arith.cmpi")
            .operands(&[cond_args[0], ub])
            .result(i1)
            .attr("predicate", predicate),
    );
    let go = rw.results(test)[0];
    rw.create_at_end(
        cond,
        OpSpec::new("cf.cond_br")
            .operand(go)
            .successor(entry, &cond_args)
            .successor(end, &cond_args[1..]),
    );

    let mut first: SmallVec<[ValueId; 4]> = SmallVec::new();
    first.push(lb);
    first.extend_from_slice(inits);
    rw.create_at_end(site.block, OpSpec::new("cf.br").successor(cond, &first));
    rw.replace(op, &results)
}

fn lower_while(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let inits = operands_of(rw, op);
    let (before, after) = match rw.module().op(op).regions.as_slice() {
        [before, after] => (*before, *after),
        _ => return None,
    };
    let before_entry = *rw.module().region(before).blocks.first()?;
    let after_entry = *rw.module().region(after).blocks.first()?;
    let site = site(rw, op)?;
    let (before_blocks, after_blocks) = (rw.blocks_of(before), rw.blocks_of(after));
    let last_before = *before_blocks.last()?;

    let (end, results) = cut_after(rw, op, &site);
    rw.inline_region_after(before, site.block);
    rw.inline_region_after(after, last_before);

    // `scf.condition(%c) args` either enters the loop body or leaves with the values
    for block in before_blocks {
        let Some(term) = rw
            .terminator(block)
            .filter(|&t| is_named(rw, t, "scf.condition"))
        else {
            continue;
        };
        let operands = operands_of(rw, term);
        let Some((&test, forwarded)) = operands.split_first() else {
            continue;
        };
        rw.create_before(
            term,
            OpSpec::new("cf.cond_br")
                .operand(test)
                .successor(after_entry, forwarded)
                .successor(end, forwarded),
        );
        rw.erase(term);
    }
    // `scf.yield` of the body goes back to the test
    for block in after_blocks {
        let Some(term) = rw
            .terminator(block)
            .filter(|&t| is_named(rw, t, "scf.yield"))
        else {
            continue;
        };
        let yielded = operands_of(rw, term);
        rw.create_before(term, OpSpec::new("cf.br").successor(before_entry, &yielded));
        rw.erase(term);
    }

    rw.create_at_end(
        site.block,
        OpSpec::new("cf.br").successor(before_entry, &inits),
    );
    rw.replace(op, &results)
}
