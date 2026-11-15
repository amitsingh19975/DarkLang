//! What the passes that make `llvm` memory ops (the lowering of `memref`, closures, unions, the access checks) need to write them.

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::Type,
    },
    rewrite::OpSpec,
};

/// The attributes of an `llvm.getelementptr` of `elem` with one index, which is an operand.
pub fn gep_attrs(ctx: &Context, module: &Module, elem: TypeId) -> [(&'static str, AttrId); 2] {
    gep_constant_attrs(ctx, module, elem, &[i32::MIN])
}

/// The attributes of an `llvm.getelementptr` of `elem` with these indices (`i32::MIN` is one that is an operand).
pub fn gep_constant_attrs(
    ctx: &Context,
    module: &Module,
    elem: TypeId,
    indices: &[i32],
) -> [(&'static str, AttrId); 2] {
    let i32t = ctx.intern_type(Type::Integer(32));
    let values = indices
        .iter()
        .map(|&n| AttrValue::Int(module.intern_int(i128::from(n)), TokenSpanIndex::INVALID))
        .collect();
    let raw = ctx.intern_attr(AttrValue::DenseArray {
        elem: i32t,
        values,
        span: TokenSpanIndex::INVALID,
    });
    let elem = ctx.intern_attr(AttrValue::Type(elem, TokenSpanIndex::INVALID));
    [("elem_type", elem), ("rawConstantIndices", raw)]
}

/// `llvm.getelementptr %base[%count] : elem`: the address `count` values of `elem` further on (`count` may be an `index`).
pub fn gep(
    ctx: &Context,
    module: &Module,
    base: ValueId,
    count: ValueId,
    elem: TypeId,
    ptr: TypeId,
) -> OpSpec {
    let [(k0, v0), (k1, v1)] = gep_attrs(ctx, module, elem);
    OpSpec::new("llvm.getelementptr")
        .operands(&[base, count])
        .result(ptr)
        .attr(k0, v0)
        .attr(k1, v1)
}

/// `llvm.getelementptr %base[0, k…] : aggregate`: the address of a part of what `base` points at.
pub fn gep_part(
    ctx: &Context,
    module: &Module,
    base: ValueId,
    aggregate: TypeId,
    path: &[i32],
    ptr: TypeId,
) -> OpSpec {
    let mut indices = vec![0];
    indices.extend_from_slice(path);
    let [(k0, v0), (k1, v1)] = gep_constant_attrs(ctx, module, aggregate, &indices);
    OpSpec::new("llvm.getelementptr")
        .operand(base)
        .result(ptr)
        .attr(k0, v0)
        .attr(k1, v1)
}

/// `llvm.alloca %bytes x i8`: room of that many bytes in the frame.
pub fn alloca_bytes(ctx: &Context, bytes: ValueId, ptr: TypeId) -> OpSpec {
    let byte = ctx.intern_type(Type::Integer(8));
    let elem = ctx.intern_attr(AttrValue::Type(byte, TokenSpanIndex::INVALID));
    OpSpec::new("llvm.alloca")
        .operand(bytes)
        .result(ptr)
        .attr("elem_type", elem)
}

/// An integer attribute `n : i64`.
pub fn i64_attr(ctx: &Context, module: &Module, n: i64) -> AttrId {
    let i64t = ctx.intern_type(Type::Integer(64));
    let inner = ctx.intern_attr(AttrValue::Int(
        module.intern_int(i128::from(n)),
        TokenSpanIndex::INVALID,
    ));
    ctx.intern_attr(AttrValue::Typed {
        value: inner,
        ty: i64t,
        span: TokenSpanIndex::INVALID,
    })
}

/// LLVM's `AtomicBinOp` of the kind a `memref.atomic_rmw` names, and `None` for one LLVM has no operation for (`mulf`, `muli`).
pub fn atomic_bin_op(kind: &str) -> Option<i64> {
    Some(match kind {
        "assign" => 0,
        "addi" => 1,
        "andi" => 3,
        "ori" => 5,
        "xori" => 6,
        "maxs" => 7,
        "mins" => 8,
        "maxu" => 9,
        "minu" => 10,
        "addf" => 11,
        "maxnumf" => 13,
        "minnumf" => 14,
        "maximumf" => 19,
        "minimumf" => 20,
        _ => return None,
    })
}

/// `llvm.atomicrmw`'s attributes: the operation and the order (`seq_cst`).
pub fn atomic_attrs(ctx: &Context, module: &Module, bin_op: i64) -> [(&'static str, AttrId); 2] {
    [
        ("bin_op", i64_attr(ctx, module, bin_op)),
        ("ordering", i64_attr(ctx, module, 7)),
    ]
}

/// `array<i32: -2147483648>`: the one index of a GEP is an operand.
pub fn dynamic_index(ctx: &Context, module: &Module) -> AttrId {
    let i32t = ctx.intern_type(Type::Integer(32));
    let marker = AttrValue::Int(module.intern_int(i128::from(i32::MIN)), TokenSpanIndex::INVALID);
    ctx.intern_attr(AttrValue::DenseArray {
        elem: i32t,
        values: vec![marker],
        span: TokenSpanIndex::INVALID,
    })
}
