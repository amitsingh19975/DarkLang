//! The questions for `memref.load` and `memref.store`, and `check-indices`, which is the index tests only (for a module about to be lowered).

use super::*;

/// `memref.load` and `memref.store`: each index through `__internal_dark_index` (unless the shape contains it), and the address of the element through `__internal_dark_check`
/// (for a buffer laid out plainly), so that a block that was freed is found and the bytes written count as written.
pub(super) fn check_buffer(
    rw: &mut Rw<'_, '_>,
    op: OpId,
    write: bool,
    indices_only: bool,
) -> Option<()> {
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
    let (buffer_at, first_index) = if write { (1, 2) } else { (0, 1) };
    let buffer = *operands.get(buffer_at)?;
    let ty = rw.module().value(buffer).ty;
    let Some(Type::Memref { elem, dims, attrs }) = rw.ctx().get_type(ty.base()).cloned() else {
        return None;
    };
    let indices: Vec<ValueId> = operands.get(first_index..)?.to_vec();
    if indices.len() != dims.len() {
        return None;
    }
    let at = rw.module().op(op).parent;
    let index_ty = rw.ctx().intern_type(Type::Index);
    let plain = match rw.ctx().get_attr(attrs) {
        None => true,
        Some(AttrValue::Dict(items, _)) => items.is_empty(),
        Some(_) => false,
    };
    // the sizes of the dimensions: constants, or read from the buffer
    let mut sizes: Vec<ValueId> = Vec::new();
    let mut inside = true;
    let sym = symbol(rw, INDEX);
    for (k, (&index, dim)) in indices.iter().zip(&dims).enumerate() {
        let size = match dim {
            Dim::Fixed(n) => constant_before(rw, op, *n as i128, index_ty),
            Dim::Dynamic => {
                let at_k = constant_before(rw, op, k as i128, index_ty);
                let made = rw.create_before(
                    op,
                    OpSpec::new("memref.dim")
                        .operands(&[buffer, at_k])
                        .result(index_ty),
                );
                rw.editor.copy_name_span(made, op);
                rw.results(made)[0]
            }
            Dim::Param(_) => return None,
        };
        sizes.push(size);
        // an index the shape contains needs no test
        let known = interval(rw, index, at, 0);
        if matches!(dim, Dim::Fixed(n) if known.within(0, *n as i128 - 1)) {
            continue;
        }
        inside = false;
        // a comparison with the size, that LLVM folds when it can show it true; the call, which ends the program, only when it is false
        let which = constant_before(rw, op, k as i128, index_ty);
        let site = site_before(rw, op);
        let ok = compare(rw, op, "ult", index, size);
        trap_unless(rw, op, ok, |rw, bad| {
            let call = rw.create_at_end(
                bad,
                OpSpec::new("func.call")
                    .operands(&[index, size, which, site])
                    .attr("callee", sym),
            );
            rw.editor.copy_name_span(call, op);
        });
    }
    // (the lowering that follows turns the access into a `ptr` one, which `check-accesses` asks about when the code is built)
    if indices_only {
        mark(rw, op);
        return Some(());
    }
    // a buffer of a shape the function knows, made here and still there, at an index the shape contains: nothing to ask
    if !indices_only
        && inside
        && plain
        && dims.iter().all(|d| matches!(d, Dim::Fixed(_)))
        && own_memref(rw, buffer, op)
    {
        mark(rw, op);
        return Some(());
    }
    // the element, as an address
    if plain {
        if let Ok(bytes) = crate::vm::memory::size_of(rw.module(), rw.ctx(), elem) {
            let ptr = rw.ctx().intern_type(Type::Ptr);
            let i64t = rw.ctx().intern_type(Type::Integer(64));
            // row-major: ((i0 * s1 + i1) * s2 + i2) …
            let mut linear: Option<ValueId> = None;
            for (k, &i) in indices.iter().enumerate() {
                linear = Some(match linear {
                    None => i,
                    Some(acc) => {
                        let scaled = rw.create_before(
                            op,
                            OpSpec::new("arith.muli")
                                .operands(&[acc, sizes[k]])
                                .result(index_ty),
                        );
                        let sum = rw.create_before(
                            op,
                            OpSpec::new("arith.addi")
                                .operands(&[rw.results(scaled)[0], i])
                                .result(index_ty),
                        );
                        rw.results(sum)[0]
                    }
                });
            }
            let base = crate::parser::dialects::memref::address_of(rw, op, buffer, ptr)?;
            let address = match linear {
                Some(n) => {
                    let elem_attr = rw
                        .ctx()
                        .intern_attr(AttrValue::Type(elem, TokenSpanIndex::INVALID));
                    let made = rw.create_before(
                        op,
                        OpSpec::new("llvm.getelementptr")
                            .operands(&[base, n])
                            .result(ptr)
                            .attr("elem_type", elem_attr)
                            .attr("rawConstantIndices", crate::parser::dialects::llvm::build::dynamic_index(rw.ctx(), rw.module())),
                    );
                    rw.results(made)[0]
                }
                None => base,
            };
            let len = constant_before(rw, op, bytes as i128, i64t);
            let flag = constant_before(rw, op, i128::from(write), i64t);
            // asked already for this address, at least as much (a read of what was just written)
            let asked = already_asked(rw, op, CHECK, address, |rw, earlier| {
                let given: Vec<ValueId> = rw
                    .module()
                    .op(earlier)
                    .operands
                    .iter()
                    .map(|u| u.value)
                    .collect();
                let (l, f) = (
                    given.get(1).and_then(|&v| constant(rw, v)),
                    given.get(2).and_then(|&v| constant(rw, v)),
                );
                matches!((l, f), (Some(l), Some(f)) if l >= bytes as i128 && (f == 1 || !write))
            });
            if !asked {
                let check = symbol(rw, CHECK);
                let site = site_before(rw, op);
                let call = rw.create_before(
                    op,
                    OpSpec::new("func.call")
                        .operands(&[address, len, flag, site])
                        .attr("callee", check),
                );
                rw.editor.copy_name_span(call, op);
            }
        }
    }
    mark(rw, op);
    Some(())
}

/// `check-indices`: only the test of each `memref` index against the shape (what `check-accesses` does first for a `memref` access), for a module that is
/// about to be lowered for the VM: the lowering turns the access into a `ptr` one, where the index and the shape are no longer known, so the test is put in
/// first and goes through the lowering as code. The module must have `__internal_dark_index` (declared, or exported by the host: the VM and the JIT do); without it nothing is
/// done.
pub fn check_indices() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("memref.load")
        .named("check-index-load")
        .run(|rw, op| {
            declared(rw, INDEX)
                .then(|| check_buffer(rw, op, false, true))
                .flatten()
        });
    set.on("memref.store")
        .named("check-index-store")
        .run(|rw, op| {
            declared(rw, INDEX)
                .then(|| check_buffer(rw, op, true, true))
                .flatten()
        });
    PatternPass::new("check-indices", set).with_config(GreedyConfig {
        reseed: false,
        erase_trivially_dead: false,
        ..GreedyConfig::default()
    })
}

/// Whether the module declares (or defines) a function called `name`, or the host provides one (`Module::externs`).
pub(super) fn declared(rw: &Rw<'_, '_>, name: &str) -> bool {
    let module = rw.module();
    module.block_ops(module.module_block()).any(|o| {
        module.op(o).sym_name.is_valid() && module.get_ident(module.op(o).sym_name) == name
    }) || module.externs.keys().any(|&id| module.get_ident(id) == name)
}
