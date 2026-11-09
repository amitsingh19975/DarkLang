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
            // the address of the first element of the buffer: MLIR has an op for it (an `index`), cast to an integer as wide as an address
            let index = ctx.intern_type(Type::Index);
            let wide = ctx.intern_type(Type::Integer(module.target.pointer_width()));
            let address = emit.op(
                "memref.extract_aligned_pointer_as_index",
                &operands[..1],
                &[index],
                vec![],
            );
            let integer = emit.op("arith.index_cast", &address, &[wide], vec![]);
            emit.op("llvm.inttoptr", &integer, &[ty.ok_or("no result")?], vec![])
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
        _ => return Ok(false),
    };
    emit.replace_with(&made);
    Ok(true)
}

/// `ptr` is `!llvm.ptr`.
pub(super) fn convert_type(ctx: &Context, module: &Module, ty: TypeId) -> Option<TypeId> {
    matches!(ctx.get_type(ty.base()), Some(Type::Ptr)).then(|| LlvmTypes::ptr(ctx, module))
}
