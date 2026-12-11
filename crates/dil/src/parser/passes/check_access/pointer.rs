//! The questions for `llvm.load` and `llvm.store`.

use super::*;

/// `llvm.load` and `llvm.store`: the address goes through `__internal_dark_check`, unless the access is proven.
pub(super) fn check_pointer(rw: &mut Rw<'_, '_>, op: OpId, write: bool, hoist: bool) -> Option<()> {
    if rw.m().attr(op, DONE).is_some() {
        return None;
    }
    let operands: Vec<ValueId> = rw
        .module()
        .op(op)
        .operands
        .iter()
        .map(|o| o.value)
        .collect();
    let (slot, value_ty) = if write {
        (1, rw.module().value(*operands.first()?).ty)
    } else {
        (0, rw.module().value(*rw.results(op).first()?).ty)
    };
    let address = *operands.get(slot)?;
    let bytes = crate::vm::memory::size_of(rw.module(), rw.ctx(), value_ty).ok()? as i128;
    if proven(rw, op, address, bytes) {
        // an access that is not asked about does not mark its bytes as written, so the block is not asked about unwritten bytes either
        if let Some((root, _)) = root_of(rw, address, rw.module().op(op).parent) {
            forget_writes(rw, root);
        }
        mark(rw, op);
        return Some(());
    }
    // a counted loop: asked once before it, about all the bytes of its trips
    if hoist && hoist_loop_check(rw, op, address, bytes, write).is_some() {
        mark(rw, op);
        return Some(());
    }
    // a block of a known size, still there: the size is compared in the code, and the question is asked only when the offset is too far
    let placed = place(rw, op, address, bytes);
    if let Place::Sized { root, terms, limit } = &placed {
        forget_writes(rw, *root);
        let index_ty = rw.ctx().intern_type(Type::Index);
        let offset = byte_offset(rw, op, terms, index_ty).expect("a sized place has a term");
        let bound = constant_before(rw, op, *limit, index_ty);
        // (unsigned: a negative offset is a huge one)
        let ok = compare(rw, op, "ult", offset, bound);
        bounds_trap(rw, op, ok, *root, address, bytes, write);
        mark(rw, op);
        return Some(());
    }
    // a block of a size the function computes, still there: the same comparisons, with the size as a value (`off + bytes <= size`, written so that it cannot wrap),
    // that LLVM folds when it can show them, and the question only when one fails
    if let Place::Dynamic { root, terms, size } = &placed {
        forget_writes(rw, *root);
        let index_ty = rw.ctx().intern_type(Type::Index);
        let wide = constant_before(rw, op, bytes, index_ty);
        let fits = compare(rw, op, "uge", *size, wide);
        let ok = match byte_offset(rw, op, terms, index_ty) {
            None => fits,
            Some(offset) => {
                let room = rw.create_before(
                    op,
                    OpSpec::new("arith.subi")
                        .operands(&[*size, wide])
                        .result(index_ty),
                );
                rw.editor.copy_name_span(room, op);
                let near = compare(rw, op, "ule", offset, rw.results(room)[0]);
                let both = rw.create_before(
                    op,
                    OpSpec::new("arith.andi")
                        .operands(&[fits, near])
                        .result(rw.module().value(fits).ty),
                );
                rw.editor.copy_name_span(both, op);
                rw.results(both)[0]
            }
        };
        bounds_trap(rw, op, ok, *root, address, bytes, write);
        mark(rw, op);
        return Some(());
    }
    // asked already, at least as much: nothing to add
    if already_asked(rw, op, CHECK, address, |rw, earlier| {
        let given: Vec<ValueId> = rw
            .module()
            .op(earlier)
            .operands
            .iter()
            .map(|u| u.value)
            .collect();
        let (len, flag) = (
            given.get(1).and_then(|&v| constant(rw, v)),
            given.get(2).and_then(|&v| constant(rw, v)),
        );
        matches!((len, flag), (Some(l), Some(f)) if l >= bytes && (f == 1 || !write))
    }) {
        mark(rw, op);
        return Some(());
    }
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let len = constant_before(rw, op, bytes, i64t);
    let flag = constant_before(rw, op, i128::from(write), i64t);
    let sym = symbol(rw, CHECK);
    let site = site_before(rw, op);
    let call = rw.create_before(
        op,
        OpSpec::new("func.call")
            .operands(&[address, len, flag, site])
            .attr("callee", sym),
    );
    // it stands where the access was written, so a report points at it
    rw.editor.copy_name_span(call, op);
    // questions asked later for the same address, that this one covers
    drop_later(rw, call, CHECK, address, |rw, later| {
        let given: Vec<ValueId> = rw
            .module()
            .op(later)
            .operands
            .iter()
            .map(|u| u.value)
            .collect();
        let (l, f) = (
            given.get(1).and_then(|&v| constant(rw, v)),
            given.get(2).and_then(|&v| constant(rw, v)),
        );
        matches!((l, f), (Some(l), Some(f)) if l <= bytes && (write || f == 0))
    });
    mark(rw, op);
    Some(())
}

/// `llvm.intr.memset`, `memcpy` and `memmove` write as many bytes as they are told at their first operand: asked about as a
/// store is, which also marks the bytes written. What a copy reads is not asked about, as for the `memcpy` function:
/// copying bytes nothing wrote (padding) is no error.
pub(super) fn check_bulk(rw: &mut Rw<'_, '_>, op: OpId) -> Option<()> {
    if rw.m().attr(op, DONE).is_some() {
        return None;
    }
    let [dst, _, len] = rw.operands::<3>(op)?;
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let ty = rw.module().value(len).ty;
    let len = if ty == i64t {
        len
    } else {
        let wide = rw.create_before(op, OpSpec::new("arith.extui").operand(len).result(i64t));
        rw.editor.copy_name_span(wide, op);
        rw.results(wide)[0]
    };
    let flag = constant_before(rw, op, 1, i64t);
    let sym = symbol(rw, CHECK);
    let site = site_before(rw, op);
    let call = rw.create_before(op, OpSpec::new("func.call").operands(&[dst, len, flag, site]).attr("callee", sym));
    rw.editor.copy_name_span(call, op);
    mark(rw, op);
    Some(())
}
