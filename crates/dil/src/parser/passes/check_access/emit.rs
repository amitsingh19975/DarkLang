//! Building the code of a check: the comparison, the block that fails, the call that ends the program, the number that names the place.

use super::*;

pub(super) fn symbol(rw: &mut Rw<'_, '_>, name: &str) -> crate::parser::ir::ids::AttrId {
    let callee = rw.module().intern_ident(name);
    rw.ctx().intern_attr(AttrValue::SymbolRef(
        smallvec![callee],
        TokenSpanIndex::INVALID,
    ))
}

/// The number the runtime knows the place of `op` by (the function it is in, and where its name is written in the IR text), as the last operand of a check:
/// when the check refuses, the runtime says where.
pub(super) fn site_before(rw: &mut Rw<'_, '_>, op: OpId) -> ValueId {
    site_for(rw, op, op)
}

/// [`site_before`] for the place of `op`, with the constant made before `anchor` (a check that is not where its access is, as a hoisted one).
pub(super) fn site_for(rw: &mut Rw<'_, '_>, anchor: OpId, op: OpId) -> ValueId {
    let (function, line, col) = crate::parser::ir::source::op_place(rw.module(), op);
    // the parts of the source the access was written from, if the front end named them: a refusal marks them
    let table = check_table(rw, op);
    let id = crate::vm::heap::register_site(&function, line, col, table);
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    constant_before(rw, anchor, id as i128, i64t)
}

/// The places of the capture table `op` is tagged with, resolved now (the failing code carries only a number).
pub(super) fn check_table(rw: &Rw<'_, '_>, op: OpId) -> Option<crate::vm::heap::CheckTable> {
    let (module, ctx) = (rw.module(), rw.ctx());
    let loc = module.op(op).loc;
    let table = module.captures_of(loc)?;
    let mut parts = Vec::new();
    let mut primary = None;
    for (name, at) in &table.entries {
        let Some(place) = crate::parser::ir::source::position_of(ctx, module, *at) else {
            continue;
        };
        match module.get_ident(*name) {
            "whole" => primary = Some(place),
            other => parts.push((other.to_owned(), place)),
        }
    }
    primary
        .is_some()
        .then_some(())
        .or_else(|| (!parts.is_empty()).then_some(()))?;
    Some(crate::vm::heap::CheckTable { primary, parts })
}

pub(super) fn constant_before(
    rw: &mut Rw<'_, '_>,
    anchor: OpId,
    n: i128,
    ty: crate::parser::ir::ids::TypeId,
) -> ValueId {
    let id = rw.module().intern_int(n);
    let inner = rw
        .ctx()
        .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let attr = rw.ctx().intern_attr(AttrValue::Typed {
        value: inner,
        ty,
        span: TokenSpanIndex::INVALID,
    });
    rw.constant(anchor, attr, ty)
}

pub(super) fn mark(rw: &mut Rw<'_, '_>, op: OpId) {
    let unit = rw
        .ctx()
        .intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    rw.modify(op, |m| m.set_attr(DONE, unit));
}

/// The offset in bytes of the pieces `(index, bytes each)` added up, as a value made before `op`; `None` for no pieces.
pub(super) fn byte_offset(
    rw: &mut Rw<'_, '_>,
    op: OpId,
    terms: &[(ValueId, i128)],
    index_ty: crate::parser::ir::ids::TypeId,
) -> Option<ValueId> {
    let mut offset: Option<ValueId> = None;
    for (index, size) in terms {
        let scale = constant_before(rw, op, *size, index_ty);
        let scaled = rw.create_before(
            op,
            OpSpec::new("arith.muli")
                .operands(&[*index, scale])
                .result(index_ty),
        );
        rw.editor.copy_name_span(scaled, op);
        let piece = rw.results(scaled)[0];
        offset = Some(match offset {
            None => piece,
            Some(sum) => {
                let added = rw.create_before(
                    op,
                    OpSpec::new("arith.addi")
                        .operands(&[sum, piece])
                        .result(index_ty),
                );
                rw.editor.copy_name_span(added, op);
                rw.results(added)[0]
            }
        });
    }
    offset
}

/// The comparison `ok` is false: the access is outside the block, and the runtime says by how much, and ends the program.
pub(super) fn bounds_trap(
    rw: &mut Rw<'_, '_>,
    op: OpId,
    ok: ValueId,
    root: ValueId,
    address: ValueId,
    bytes: i128,
    write: bool,
) {
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let (len, flag) = (
        constant_before(rw, op, bytes, i64t),
        constant_before(rw, op, i128::from(write), i64t),
    );
    let sym = symbol(rw, BOUNDS);
    let site = site_before(rw, op);
    trap_unless(rw, op, ok, |rw, bad| {
        let call = rw.create_at_end(
            bad,
            OpSpec::new("func.call")
                .operands(&[root, address, len, flag, site])
                .attr("callee", sym),
        );
        rw.editor.copy_name_span(call, op);
    });
}

/// Cuts the block at `op` so that the code goes on when `ok`, and ends (in `trap`, which makes the call that does not return) when not:
///
/// ```text
/// entry:  …  cf.cond_br %ok, ^go, ^bad
/// bad:    func.call @…(…)            llvm.unreachable
/// go:     op …
/// ```
///
/// `ok` is a plain comparison, so LLVM folds it away (and the block that cannot be reached with it) when it can show it is true.
/// The body of a structured op (a loop) is one block and cannot be cut: there the branch is in an `scf.execute_region` before `op`.
pub(super) fn trap_unless(
    rw: &mut Rw<'_, '_>,
    op: OpId,
    ok: ValueId,
    trap: impl FnOnce(&mut Rw<'_, '_>, crate::parser::ir::ids::BlockId),
) {
    let mut entry = rw.module().op(op).parent;
    let mut region = rw.module().block(entry).parent;
    let owner = rw.module().region(region).parent;
    let name = rw.module().get_string(rw.module().op(owner).name);
    let one_block = (name.starts_with("scf.") && name != "scf.execute_region") || name.starts_with("affine.");
    let go = if one_block {
        let wrap = rw.create_before(op, OpSpec::new("scf.execute_region"));
        rw.editor.copy_name_span(wrap, op);
        (region, entry) = rw.create_region(wrap, &[]);
        let go = rw.create_block(region, Some(entry), &[]);
        let done = rw.create_at_end(go, OpSpec::new("scf.yield"));
        rw.editor.copy_name_span(done, op);
        go
    } else {
        rw.split_block(op)
    };
    let bad = rw.create_block(region, Some(entry), &[]);
    trap(rw, bad);
    let end = rw.create_at_end(bad, OpSpec::new("llvm.unreachable"));
    rw.editor.copy_name_span(end, op);
    let branch = rw.create_at_end(
        entry,
        OpSpec::new("cf.cond_br")
            .operand(ok)
            .successor(go, &[])
            .successor(bad, &[]),
    );
    rw.editor.copy_name_span(branch, op);
}

pub(super) fn compare(
    rw: &mut Rw<'_, '_>,
    before: OpId,
    predicate: &str,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let id = rw.module().intern_string(predicate);
    let attr = rw
        .ctx()
        .intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
    let made = rw.create_before(
        before,
        OpSpec::new("arith.cmpi")
            .operands(&[a, b])
            .result(i1)
            .attr("predicate", attr),
    );
    rw.editor.copy_name_span(made, before);
    rw.results(made)[0]
}
