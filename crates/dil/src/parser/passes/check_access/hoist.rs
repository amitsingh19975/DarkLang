//! Loop predication: a counted loop asks once before it about all the bytes of its trips.

use super::*;

/// Loop predication: a counted loop whose body is one block and whose only way out is the test at its head, with an access `base[i]` for the counter `i`
/// (and `base` and the bound the same on every trip), asks the runtime **once, before the loop**, about all the bytes it will touch, instead of at each trip:
///
/// ```text
/// pre:   …                              pre:   …
///        cf.br ^head(%a)         =>            %n = bound - a
/// head(%i): %c = cmpi slt %i, %n               cf.cond_br (n > 0), ^ask, ^head(%a)
///        cf.cond_br %c, ^body, ^out     ask:   func.call @check(base + a*k, (n-1)*k + bytes, …)   cf.br ^head(%a)
/// body:  llvm.store %v, base[%i] …       body:  llvm.store …           (no question)
/// ```
///
/// It is the same answer as asking at each trip when the loop runs to its test every time, which this form guarantees (no other exit, no call in the loop
/// that could free the block). Two differences are in what is reported: it is reported before the loop runs, and the bytes of a loop that writes count
/// as written from the start, so a read of one of them that the loop has not written yet is not found by the questions that stay.
pub(super) fn hoist_loop_check(
    rw: &mut Rw<'_, '_>,
    op: OpId,
    address: ValueId,
    bytes: i128,
    write: bool,
) -> Option<()> {
    let body = rw.module().op(op).parent;
    let back = rw.terminator(body)?;
    if rw.m().name(back) != "cf.br" {
        return None;
    }
    let head = rw.module().op(back).successors.first()?.block;
    let back_args: Vec<ValueId> = rw.module().op(back).successors[0]
        .args
        .iter()
        .map(|u| u.value)
        .collect();
    if head == body {
        return None;
    }
    let entries = incoming(rw, head);
    if entries.len() != 2 || !entries.iter().any(|e| e.0 == body) {
        return None;
    }
    let (pre, pre_term, _, pre_args) = entries.iter().find(|e| e.0 != body)?.clone();
    if rw.m().name(pre_term) != "cf.br" {
        return None;
    }
    // the head tests the counter and goes on to the body, or out
    let head_term = rw.terminator(head)?;
    if rw.m().name(head_term) != "cf.cond_br" {
        return None;
    }
    {
        let succ = &rw.module().op(head_term).successors;
        if succ.len() != 2
            || succ[0].block != body
            || !succ[0].args.is_empty()
            || succ[1].block == body
            || succ[1].block == head
        {
            return None;
        }
    }
    let cmp = def_op(rw, rw.module().op(head_term).operands.first()?.value)
        .filter(|&c| rw.module().op(c).parent == head && rw.m().name(c) == "arith.cmpi")?;
    if !matches!(predicate(rw, cmp)?, "slt" | "ult") {
        return None;
    }
    let (iv, bound) = (
        rw.module().op(cmp).operands[0].value,
        rw.module().op(cmp).operands[1].value,
    );
    let k = rw.module().block(head).args.iter().position(|&a| a == iv)?;
    let outside = |rw: &Rw<'_, '_>, v: ValueId| match rw.module().value(v).def {
        ValueDef::OpResult { op } => ![head, body].contains(&rw.module().op(op).parent),
        ValueDef::BlockArg { block, .. } => ![head, body].contains(&block),
        ValueDef::FuncParam { .. } => true,
        ValueDef::Undefined => false,
    };
    if !outside(rw, bound) {
        return None;
    }
    // the counter goes up by one on each trip
    let step = def_op(rw, *back_args.get(k)?).filter(|&n| rw.m().name(n) == "arith.addi")?;
    let (x, y) = (
        rw.module().op(step).operands[0].value,
        rw.module().op(step).operands[1].value,
    );
    if !((x == iv && constant(rw, y) == Some(1)) || (y == iv && constant(rw, x) == Some(1))) {
        return None;
    }
    let init = *pre_args.get(k)?;
    let ty = rw.module().value(iv).ty;
    let index_ty = rw.ctx().intern_type(Type::Index);
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    if ty != index_ty && ty != i64t {
        return None;
    }
    // nothing in the loop can end the block (a call), and a loop that reads is not also a loop that writes: the bytes are asked about as written
    for b in [head, body] {
        for o in rw.module().block_ops(b).collect::<Vec<_>>() {
            let name = rw.m().name(o);
            let is_call = name == "func.call" && !is_check_call(rw, o);
            let writes = matches!(
                name,
                "llvm.store" | "memref.store" | "memref.copy" | "memref.dealloc" | "memref.realloc"
            );
            if is_call || (writes && !write) {
                return None;
            }
        }
    }
    // the address: `base[i]`, with the base the same on every trip
    let offset = def_op(rw, address).filter(|&o| rw.m().name(o) == "llvm.getelementptr" && rw.module().op(o).operands.len() == 2)?;
    let (base, mut index) = (
        rw.module().op(offset).operands[0].value,
        rw.module().op(offset).operands[1].value,
    );
    while let Some(cast) = def_op(rw, index).filter(|&c| {
        matches!(
            rw.m().name(c),
            "arith.index_cast" | "arith.extsi" | "arith.extui"
        )
    }) {
        index = rw.module().op(cast).operands[0].value;
    }
    if index != iv || !outside(rw, base) {
        return None;
    }
    let AttrValue::Type(elem, _) = rw.m().attr(offset, "elem_type")?.clone() else {
        return None;
    };
    let scale = crate::vm::memory::size_of(rw.module(), rw.ctx(), elem).ok()? as i128;

    // before the loop: the number of trips, the bytes they touch, and one question if there are any
    let a = |rw: &mut Rw<'_, '_>, v: ValueId, to: crate::parser::ir::ids::TypeId| -> ValueId {
        if rw.module().value(v).ty == to {
            return v;
        }
        let cast = rw.create_before(
            pre_term,
            OpSpec::new("arith.index_cast").operand(v).result(to),
        );
        rw.results(cast)[0]
    };
    let (bound64, init64, init_index) =
        (a(rw, bound, i64t), a(rw, init, i64t), a(rw, init, index_ty));
    let count = rw.create_before(
        pre_term,
        OpSpec::new("arith.subi")
            .operands(&[bound64, init64])
            .result(i64t),
    );
    let count = rw.results(count)[0];
    let zero = constant_before(rw, pre_term, 0, i64t);
    let some = compare(rw, pre_term, "sgt", count, zero);
    let one = constant_before(rw, pre_term, 1, i64t);
    let last = rw.create_before(
        pre_term,
        OpSpec::new("arith.subi")
            .operands(&[count, one])
            .result(i64t),
    );
    let k_const = constant_before(rw, pre_term, scale, i64t);
    let span = rw.create_before(
        pre_term,
        OpSpec::new("arith.muli")
            .operands(&[rw.results(last)[0], k_const])
            .result(i64t),
    );
    let bytes_const = constant_before(rw, pre_term, bytes, i64t);
    let total = rw.create_before(
        pre_term,
        OpSpec::new("arith.addi")
            .operands(&[rw.results(span)[0], bytes_const])
            .result(i64t),
    );
    let ptr = rw.ctx().intern_type(Type::Ptr);
    let elem_attr = rw
        .ctx()
        .intern_attr(AttrValue::Type(elem, TokenSpanIndex::INVALID));
    let start = rw.create_before(
        pre_term,
        OpSpec::new("llvm.getelementptr")
            .operands(&[base, init_index])
            .result(ptr)
            .attr("elem_type", elem_attr)
            .attr("rawConstantIndices", crate::parser::dialects::llvm::build::dynamic_index(rw.ctx(), rw.module())),
    );
    let flag = constant_before(rw, pre_term, i128::from(write), i64t);
    let site = site_for(rw, pre_term, op);
    let sym = symbol(rw, CHECK);
    let region = rw.module().block(pre).parent;
    let ask = rw.create_block(region, Some(pre), &[]);
    let call = rw.create_at_end(
        ask,
        OpSpec::new("func.call")
            .operands(&[rw.results(start)[0], rw.results(total)[0], flag, site])
            .attr("callee", sym),
    );
    rw.editor.copy_name_span(call, op);
    let go = rw.create_at_end(ask, OpSpec::new("cf.br").successor(head, &pre_args));
    rw.editor.copy_name_span(go, op);
    rw.erase(pre_term);
    let branch = rw.create_at_end(
        pre,
        OpSpec::new("cf.cond_br")
            .operand(some)
            .successor(ask, &[])
            .successor(head, &pre_args),
    );
    rw.editor.copy_name_span(branch, op);
    Some(())
}
