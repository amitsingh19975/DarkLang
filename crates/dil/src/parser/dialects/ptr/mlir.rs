//! `ptr` for MLIR: the `llvm` dialect's memory ops, and `!llvm.ptr`.
//!
//! ```text
//! %v = ptr.load %p : i64                 %v = llvm.load %p {alignment = 8 : i64} : !llvm.ptr -> i64
//! %q = ptr.offset %p, %n : i32           %q = llvm.getelementptr %p[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i32
//! ```
//!
//! A GEP index is an integer, not an `index`, so `ptr.offset` casts its count to one as wide as an address. An op with no form here
//! (`ptr.field`) is lowered the normal way first (`ptr.field` is a `ptr.offset` of the layout's byte offset), and that is converted;
//! `ptr.global` is a declaration of a symbol whose bytes the shared runtime holds, and `ptr.global_address` the address of it.

use crate::parser::ir::mlir::MlirValue;
use crate::parser::{
    dialects::llvm::LlvmTypes,
    ir::{
        context::Context,
        ids::{OpId, TypeId},
        mlir::{MlirAttr, MlirEmit, ir_attr, operands_of, result_type},
        module::Module,
        types::Type,
    },
};

/// The `llvm` ops an op of `ptr` becomes; `Ok(false)` for one with no form here.
pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut MlirEmit,
) -> Result<bool, String> {
    let operands = operands_of(module, op);
    let ty = result_type(module, op, 0);
    let aligned = |emit: &mut MlirEmit,
                   name: &'static str,
                   operands: &[crate::parser::ir::mlir::MlirValue],
                   results: &[TypeId]| {
        let attrs = ir_attr(ctx, module, op, "align")
            .map(|a| vec![("alignment", a)])
            .unwrap_or_default();
        emit.op(name, operands, results, attrs)
    };
    let made = match module.get_string(module.op(op).name) {
        "ptr.null" => emit.op("llvm.mlir.zero", &[], &[ty.ok_or("no result")?], vec![]),
        "ptr.load" => aligned(emit, "llvm.load", &operands, &[ty.ok_or("no result")?]),
        "ptr.store" => aligned(emit, "llvm.store", &operands, &[]),
        "ptr.offset" => {
            // a GEP index is an integer, not an `index`: as wide as an address on the target
            let wide = ctx.intern_type(Type::Integer(module.target.pointer_width()));
            let count = emit.op("arith.index_cast", &operands[1..2], &[wide], vec![]);
            let elem = ir_attr(ctx, module, op, "elem").ok_or("no element type")?;
            emit.op(
                "llvm.getelementptr",
                &[operands[0], count[0]],
                &[ty.ok_or("no result")?],
                vec![
                    ("elem_type", elem),
                    ("rawConstantIndices", MlirAttr::DenseI32(vec![i32::MIN])),
                ],
            )
        }
        "ptr.from_memref" => {
            let source = module.value(module.op(op).operands[0].value).ty;
            memref_address(ctx, module, emit, operands[0], source, ty.ok_or("no result")?)?
        }
        "ptr.to_int" => emit.op(
            "llvm.ptrtoint",
            &operands,
            &[ty.ok_or("no result")?],
            vec![],
        ),
        "ptr.from_int" => emit.op(
            "llvm.inttoptr",
            &operands,
            &[ty.ok_or("no result")?],
            vec![],
        ),
        "ptr.alloca" => {
            let byte = ctx.intern_type(Type::Integer(8));
            // the size is a signless integer for LLVM; an `index` is cast to the width of an address
            let size_ty = module.value(module.op(op).operands[0].value).ty;
            let size = if matches!(ctx.get_type(size_ty.base()), Some(Type::Index)) {
                let wide = ctx.intern_type(Type::Integer(module.target.pointer_width()));
                emit.op("arith.index_cast", &operands[0..1], &[wide], vec![])[0]
            } else {
                operands[0]
            };
            emit.op(
                "llvm.alloca",
                &[size],
                &[ty.ok_or("no result")?],
                vec![("elem_type", MlirAttr::Type(byte))],
            )
        }
        super::static_data::GLOBAL => {
            // the bytes live in the shared runtime; the module only declares the symbol
            let data = super::static_data::global_data(ctx, module, op)?;
            let byte = ctx.intern_type(Type::Integer(8));
            let mut attrs = vec![
                ("sym_name", MlirAttr::Str(data.name.clone())),
                ("global_type", MlirAttr::Type(byte)),
                ("linkage", MlirAttr::ExternalLinkage),
            ];
            if data.constant {
                attrs.push(("constant", MlirAttr::Unit));
            }
            emit.data.push(data);
            emit.declare("llvm.mlir.global", &[], attrs, 1)
        }
        super::static_data::ADDRESS => {
            let name = ir_attr(ctx, module, op, "name").ok_or("no symbol")?;
            emit.op(
                "llvm.mlir.addressof",
                &[],
                &[ty.ok_or("no result")?],
                vec![("global_name", name)],
            )
        }
        "ptr.atomic_rmw" => {
            // LLVM's `atomicrmw`: the operation is an integer of the enum (`xchg` 0, `add` 1, `and` 3, `or` 5, `xor` 6, `max` 7, `min` 8, `umax` 9, `umin` 10,
            // `fadd` 11) and the order is `seq_cst` (7), as the VM's is
            let kind = kind_of(ctx, module, op).ok_or("an atomic update with no kind")?;
            let code = match kind.as_str() {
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
                other => return Err(format!("LLVM has no atomic update `{other}`")),
            };
            let i64t = ctx.intern_type(Type::Integer(64));
            emit.op(
                "llvm.atomicrmw",
                &[operands[1], operands[0]],
                &[ty.ok_or("no result")?],
                vec![
                    ("bin_op", MlirAttr::Int(code, Some(i64t))),
                    ("ordering", MlirAttr::Int(7, Some(i64t))),
                ],
            )
        }
        "ptr.atomic_cas" => {
            // LLVM's `cmpxchg` gives `{old, swapped}`; the comparison is of integers or pointers, so a float is compared by its bits
            let (old_ty, ok_ty) = (
                result_type(module, op, 0).ok_or("no result")?,
                result_type(module, op, 1).ok_or("no second result")?,
            );
            let i64t = ctx.intern_type(Type::Integer(64));
            let pair = ctx
                .extension::<crate::parser::dialects::llvm::LlvmTypes>()
                .struct_of(ctx, module, &[old_ty, ok_ty]);
            let got = emit.op(
                "llvm.cmpxchg",
                &[operands[0], operands[1], operands[2]],
                &[pair],
                vec![
                    ("success_ordering", MlirAttr::Int(7, Some(i64t))),
                    ("failure_ordering", MlirAttr::Int(7, Some(i64t))),
                ],
            );
            let old = emit.op(
                "llvm.extractvalue",
                &[got[0]],
                &[old_ty],
                vec![("position", MlirAttr::DenseI64(vec![0]))],
            );
            let swapped = emit.op(
                "llvm.extractvalue",
                &[got[0]],
                &[ok_ty],
                vec![("position", MlirAttr::DenseI64(vec![1]))],
            );
            emit.replace_with(&[old[0], swapped[0]]);
            return Ok(true);
        }
        _ => return Ok(false),
    };
    emit.replace_with(&made);
    Ok(true)
}

/// The `kind` of an atomic update.
fn kind_of(ctx: &Context, module: &Module, op: OpId) -> Option<String> {
    use crate::parser::ir::attr::AttrValue;
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let key = module.attr_key("kind");
    let (_, value) = items.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*value)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s).to_owned()),
        AttrValue::Id(id, _) => Some(module.get_ident(*id).to_owned()),
        _ => None,
    }
}

/// `ptr` is `!llvm.ptr`.
pub(super) fn convert_type(ctx: &Context, module: &Module, ty: TypeId) -> Option<TypeId> {
    matches!(ctx.get_type(ty.base()), Some(Type::Ptr)).then(|| LlvmTypes::ptr(ctx, module))
}

/// The address of the first element of the memref `value` (of type `source`): the aligned pointer of the buffer, moved on by the offset (what
/// `memref.extract_strided_metadata` gives with `memref.extract_aligned_pointer_as_index`). The metadata is the buffer, then the offset, then a size and a
/// stride for each dimension. `pointer` is the type of the result.
pub(crate) fn memref_address(
    ctx: &Context,
    module: &Module,
    emit: &mut MlirEmit,
    value: MlirValue,
    source: TypeId,
    pointer: TypeId,
) -> Result<Vec<MlirValue>, String> {
    let Some(Type::Memref { elem, dims, .. }) = ctx.get_type(source.base()).cloned() else {
        return Err("the operand is not a memref".into());
    };
    let index = ctx.intern_type(Type::Index);
    let wide = ctx.intern_type(Type::Integer(module.target.pointer_width()));
    let buffer = ctx.intern_type(Type::Memref {
        elem,
        dims: Default::default(),
        attrs: crate::parser::ir::ids::AttrId::INVALID,
    });
    let mut types = vec![buffer, index];
    types.extend(std::iter::repeat_n(index, 2 * dims.len()));
    let metadata = emit.op("memref.extract_strided_metadata", &[value], &types, vec![]);
    let address = emit.op(
        "memref.extract_aligned_pointer_as_index",
        &metadata[..1],
        &[index],
        vec![],
    );
    let integer = emit.op("arith.index_cast", &address, &[wide], vec![]);
    let base = emit.op("llvm.inttoptr", &integer, &[pointer], vec![]);
    let offset = emit.op("arith.index_cast", &metadata[1..2], &[wide], vec![]);
    Ok(emit.op(
        "llvm.getelementptr",
        &[base[0], offset[0]],
        &[pointer],
        vec![
            ("elem_type", MlirAttr::Type(elem)),
            ("rawConstantIndices", MlirAttr::DenseI32(vec![i32::MIN])),
        ],
    ))
}
