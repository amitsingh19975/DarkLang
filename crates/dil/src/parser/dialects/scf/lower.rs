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
    set.on("scf.parallel")
        .named("scf-parallel-to-cf")
        .run(lower_parallel);
    set.on("scf.forall")
        .named("scf-forall-to-cf")
        .run(lower_forall);
    set.on("scf.execute_region")
        .named("scf-execute-region-to-cf")
        .run(lower_execute_region);
    set.on("scf.index_switch")
        .named("scf-index-switch-to-cf")
        .run(lower_index_switch);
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

/// Every `scf.yield` of `blocks` becomes a branch to `end` carrying what it yielded.
fn yields_to(rw: &mut Rewriter<'_, '_>, blocks: &[BlockId], end: BlockId) {
    for &block in blocks {
        let Some(term) = rw
            .terminator(block)
            .filter(|&t| is_named(rw, t, "scf.yield"))
        else {
            continue;
        };
        let yielded = operands_of(rw, term);
        rw.create_before(term, OpSpec::new("cf.br").successor(end, &yielded));
        rw.erase(term);
    }
}

/// `scf.execute_region`: its blocks go where it is, the yields branch to what follows.
fn lower_execute_region(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let region = *rw.module().op(op).regions.first()?;
    let entry = *rw.module().region(region).blocks.first()?;
    let site = site(rw, op)?;
    let blocks = rw.blocks_of(region);
    let (end, results) = cut_after(rw, op, &site);
    rw.inline_region_after(region, site.block);
    yields_to(rw, &blocks, end);
    rw.create_at_end(site.block, OpSpec::new("cf.br").successor(entry, &[]));
    rw.replace(op, &results)
}

/// `scf.index_switch`: a `cf.switch` on the selector, one block set for each case.
fn lower_index_switch(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let selector = *operands_of(rw, op).first()?;
    let regions: Vec<_> = rw.module().op(op).regions.to_vec();
    let cases = crate::parser::dialects::shaped::list_attr(
        rw.ctx(),
        rw.module(),
        rw.module().op(op),
        "cases",
    )?;
    if regions.len() != cases.len() + 1 {
        return None;
    }
    let site = site(rw, op)?;
    let index = rw.ctx().intern_type(Type::Index);
    let entries: Vec<BlockId> = regions
        .iter()
        .map(|r| rw.module().region(*r).blocks.first().copied())
        .collect::<Option<_>>()?;
    let blocks: Vec<Vec<BlockId>> = regions.iter().map(|r| rw.blocks_of(*r).to_vec()).collect();
    let (end, results) = cut_after(rw, op, &site);
    // the regions follow the switch, each after the last block of the one before
    let mut after = site.block;
    for (r, region) in regions.iter().enumerate() {
        rw.inline_region_after(*region, after);
        after = *blocks[r].last()?;
        yields_to(rw, &blocks[r], end);
    }
    let mut spec = OpSpec::new("cf.switch")
        .operand(selector)
        .successor(*entries.last()?, &[]);
    let mut values = Vec::new();
    for (case, entry) in cases.iter().zip(&entries) {
        spec = spec.successor(*entry, &[]);
        if let AttrValue::Int(..) = case {
            let inner = rw.ctx().intern_attr(case.clone());
            values.push(AttrValue::Typed {
                value: inner,
                ty: index,
                span: TokenSpanIndex::INVALID,
            });
        }
    }
    let list = rw
        .ctx()
        .intern_attr(AttrValue::List(values, TokenSpanIndex::INVALID));
    rw.create_at_end(site.block, spec.attr("case_values", list));
    rw.replace(op, &results)
}

fn index_constant(rw: &mut Rewriter<'_, '_>, before: OpId, n: i64) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(i128::from(n));
    let inner = rw
        .ctx()
        .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed {
        value: inner,
        ty: index,
        span: TokenSpanIndex::INVALID,
    });
    rw.constant(before, typed, index)
}

fn index_binary(
    rw: &mut Rewriter<'_, '_>,
    before: OpId,
    name: &'static str,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    let made = rw.create_before(before, OpSpec::new(name).operands(&[a, b]).result(index));
    rw.results(made)[0]
}

fn index_binary_at_end(
    rw: &mut Rewriter<'_, '_>,
    block: BlockId,
    name: &'static str,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    let made = rw.create_at_end(block, OpSpec::new(name).operands(&[a, b]).result(index));
    rw.results(made)[0]
}

/// `scf.parallel`: the iterations run one after the other as one loop over `0 .. count₀·count₁·…`, the induction
/// variables worked out from the counter. The values it combines travel as block arguments, and each `scf.reduce`
/// region is entered with the accumulator and the new value and left with the next accumulator.
fn lower_parallel(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let operands = operands_of(rw, op);
    let n = rw
        .module()
        .op(op)
        .regions
        .first()
        .and_then(|r| rw.module().region(*r).blocks.first().copied())
        .map(|b| rw.module().block(b).args.len())?;
    if n == 0 || operands.len() < 3 * n {
        return None;
    }
    let (lbs, rest) = operands.split_at(n);
    let (ubs, rest) = rest.split_at(n);
    let (steps, inits) = rest.split_at(n);
    lower_nest(rw, op, lbs, ubs, steps, inits)
}

/// `scf.forall`: a `parallel` with nothing to combine, from `0` by `1` when only the bounds are given.
fn lower_forall(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let operands = operands_of(rw, op);
    let n = rw
        .module()
        .op(op)
        .regions
        .first()
        .and_then(|r| rw.module().region(*r).blocks.first().copied())
        .map(|b| rw.module().block(b).args.len())?;
    if n == 0 {
        return None;
    }
    if operands.len() == 3 * n {
        let (lbs, rest) = operands.split_at(n);
        let (ubs, steps) = rest.split_at(n);
        return lower_nest(rw, op, lbs, ubs, steps, &[]);
    }
    if operands.len() != n {
        return None;
    }
    let zero = index_constant(rw, op, 0);
    let one = index_constant(rw, op, 1);
    let (lbs, steps): (Vec<ValueId>, Vec<ValueId>) = (vec![zero; n], vec![one; n]);
    lower_nest(rw, op, &lbs, &operands, &steps, &[])
}

fn lower_nest(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    lbs: &[ValueId],
    ubs: &[ValueId],
    steps: &[ValueId],
    inits: &[ValueId],
) -> Outcome {
    let n = lbs.len();
    let body = *rw.module().op(op).regions.first()?;
    let entry = *rw.module().region(body).blocks.first()?;
    let site = site(rw, op)?;
    let index = rw.ctx().intern_type(Type::Index);
    let carried = result_types(rw, op);
    let body_blocks = rw.blocks_of(body);

    // how many iterations each dimension has, and in all
    let zero = index_constant(rw, op, 0);
    let mut counts = Vec::new();
    for k in 0..n {
        let span = index_binary(rw, op, "arith.subi", ubs[k], lbs[k]);
        let steps_in = index_binary(rw, op, "arith.ceildivsi", span, steps[k]);
        counts.push(index_binary(rw, op, "arith.maxsi", steps_in, zero));
    }
    let mut total = index_constant(rw, op, 1);
    for &c in &counts {
        total = index_binary(rw, op, "arith.muli", total, c);
    }

    let (end, results) = cut_after(rw, op, &site);
    let mut cond_tys: SmallVec<[TypeId; 3]> = SmallVec::new();
    cond_tys.push(index);
    cond_tys.extend(carried.iter().copied());
    let cond = rw.create_block(site.region, Some(site.block), &cond_tys);
    let cond_args = rw.block_args(cond);
    let (counter, accs) = (cond_args[0], cond_args[1..].to_vec());
    let head = rw.create_block(site.region, Some(cond), &[]);
    let inc = rw.create_block(site.region, Some(head), &carried);
    let inc_args = rw.block_args(inc);
    rw.inline_region_after(body, head);

    // the test, then the induction variables from the counter, the last dimension changing fastest
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let slt = rw.module().intern_string("slt");
    let predicate = rw
        .ctx()
        .intern_attr(AttrValue::Str(slt, TokenSpanIndex::INVALID));
    let test = rw.create_at_end(
        cond,
        OpSpec::new("arith.cmpi")
            .operands(&[counter, total])
            .result(i1)
            .attr("predicate", predicate),
    );
    let go = rw.results(test)[0];
    rw.create_at_end(
        cond,
        OpSpec::new("cf.cond_br")
            .operand(go)
            .successor(head, &[])
            .successor(end, &accs),
    );
    let mut remaining = counter;
    let mut ivs = vec![counter; n];
    for k in (0..n).rev() {
        let offset = index_binary_at_end(rw, head, "arith.remsi", remaining, counts[k]);
        remaining = index_binary_at_end(rw, head, "arith.divsi", remaining, counts[k]);
        let scaled = index_binary_at_end(rw, head, "arith.muli", offset, steps[k]);
        ivs[k] = index_binary_at_end(rw, head, "arith.addi", lbs[k], scaled);
    }
    rw.create_at_end(head, OpSpec::new("cf.br").successor(entry, &ivs));

    // the next iteration
    let one = rw.create_at_end(
        inc,
        OpSpec::new("arith.constant").result(index).attr("value", {
            let id = rw.module().intern_int(1);
            let inner = rw
                .ctx()
                .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            rw.ctx().intern_attr(AttrValue::Typed {
                value: inner,
                ty: index,
                span: TokenSpanIndex::INVALID,
            })
        }),
    );
    let one = rw.results(one)[0];
    let next = index_binary_at_end(rw, inc, "arith.addi", counter, one);
    let mut again: SmallVec<[ValueId; 4]> = SmallVec::new();
    again.push(next);
    again.extend_from_slice(&inc_args);
    rw.create_at_end(inc, OpSpec::new("cf.br").successor(cond, &again));

    // the end of the body: nothing to combine, or each value folded into its accumulator by its region
    for block in body_blocks {
        let Some(term) = rw.terminator(block) else {
            continue;
        };
        let name = if is_named(rw, term, "scf.reduce") {
            "scf.reduce"
        } else if is_named(rw, term, "scf.forall.in_parallel") {
            // the end of a forall that gives nothing
            "scf.forall.in_parallel"
        } else {
            "scf.yield"
        };
        if !is_named(rw, term, name) {
            continue;
        }
        let values = operands_of(rw, term);
        let reductions: Vec<_> = rw.module().op(term).regions.to_vec();
        if name != "scf.reduce" || reductions.is_empty() {
            rw.create_before(term, OpSpec::new("cf.br").successor(inc, &accs));
            rw.erase(term);
            continue;
        }
        let mut previous: Vec<ValueId> = Vec::new();
        let mut from: Option<BlockId> = None;
        let mut last_block = block;
        for (j, region) in reductions.iter().enumerate() {
            let region_entry = *rw.module().region(*region).blocks.first()?;
            let region_blocks = rw.blocks_of(*region);
            let mut cont_tys: SmallVec<[TypeId; 3]> = SmallVec::new();
            cont_tys.extend(carried.iter().take(j + 1).copied());
            let cont = rw.create_block(site.region, Some(last_block), &cont_tys);
            rw.inline_region_after(*region, last_block);
            let cont_args = rw.block_args(cont);
            // into the region with the accumulator and the new value
            let enter = [accs[j], values[j]];
            match from {
                None => {
                    rw.create_before(term, OpSpec::new("cf.br").successor(region_entry, &enter));
                }
                Some(prev) => {
                    rw.create_at_end(prev, OpSpec::new("cf.br").successor(region_entry, &enter));
                }
            }
            // out of it with the combined value, after the ones before it
            for rb in region_blocks {
                let Some(ret) = rw
                    .terminator(rb)
                    .filter(|&t| is_named(rw, t, "scf.reduce.return"))
                else {
                    continue;
                };
                let mut out: SmallVec<[ValueId; 4]> = SmallVec::new();
                out.extend(previous.iter().copied());
                out.extend(operands_of(rw, ret));
                rw.create_before(ret, OpSpec::new("cf.br").successor(cont, &out));
                rw.erase(ret);
            }
            previous = cont_args.to_vec();
            from = Some(cont);
            last_block = cont;
        }
        if let Some(last) = from {
            rw.create_at_end(last, OpSpec::new("cf.br").successor(inc, &previous));
        }
        rw.erase(term);
    }

    rw.create_at_end(
        site.block,
        OpSpec::new("cf.br").successor(cond, &{
            let mut first: SmallVec<[ValueId; 4]> = SmallVec::new();
            first.push(zero);
            first.extend_from_slice(inits);
            first
        }),
    );
    rw.replace(op, &results)
}
