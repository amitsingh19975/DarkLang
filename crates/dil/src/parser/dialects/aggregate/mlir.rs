//! `struct` for MLIR: `llvm.mlir.undef`, `insertvalue` and `extractvalue`, and `!llvm.struct<(…)>`.
//!
//! ```text
//! %s = struct.make %a, %b : struct<x: i64, y: f32>     %u = llvm.mlir.undef : !llvm.struct<(i64, f32)>
//!                                                       %s = llvm.insertvalue %a, %u[0] …     %t = llvm.insertvalue %b, %s[1] …
//! %x = struct.extract %s, y : …                         %x = llvm.extractvalue %s[1] : !llvm.struct<(i64, f32)>
//! ```
//!
//! A struct of the `reorder` repr lists its fields in the order the layout puts them (`ir::layout`), so the layout LLVM
//! computes for the struct is the one `ptr.field` uses. A packed struct is an integer by now (`lower-packed`), and a `union`
//! has no form here: it is an integer (`lower-unions`) or it is reported.

use crate::parser::{
    dialects::llvm::LlvmTypes,
    ir::{
        context::Context,
        ids::{OpId, TypeId},
        layout,
        mlir::{MlirAttr, MlirEmit, MlirValue, operands_of, result_type},
        module::Module,
        types::{AggKind, Field, Repr, Type},
    },
};

/// The order a struct's fields are laid out in: as declared, or (`reorder`) the most aligned first.
fn physical_order(module: &Module, ctx: &Context, fields: &[Field], repr: Repr) -> Vec<usize> {
    let mut order: Vec<usize> = (0..fields.len()).collect();
    if repr == Repr::Reorder {
        if let Some(aligns) = fields
            .iter()
            .map(|f| layout::layout_of(module, ctx, f.ty).map(|l| l.align))
            .collect::<Option<Vec<_>>>()
        {
            order.sort_by(|&a, &b| aligns[b].cmp(&aligns[a]));
        }
    }
    order
}

/// Where the field called `name` is in the struct `ty`, as LLVM counts.
pub(crate) fn position(
    module: &Module,
    ctx: &Context,
    ty: TypeId,
    name: dark_lang_common::value_store::StringLiteralId,
) -> Option<usize> {
    let found = ctx.get_type(ty.base()).cloned();
    // an array's elements are named by position, and are in order
    if let Some(Type::Array { .. }) = found {
        return module.get_string(name).parse().ok();
    }
    let Some(Type::Aggregate {
        kind: AggKind::Struct,
        fields,
        repr,
    }) = found
    else {
        return None;
    };
    let declared = fields.iter().position(|f| f.name == name)?;
    physical_order(module, ctx, &fields, repr)
        .iter()
        .position(|&i| i == declared)
}

fn field_of(
    ctx: &Context,
    module: &Module,
    op: OpId,
) -> Option<dark_lang_common::value_store::StringLiteralId> {
    let key = module.attr_key("field");
    match ctx.get_attr(module.op(op).attrs)? {
        crate::parser::ir::attr::AttrValue::Dict(items, _) => {
            match ctx.get_attr(items.iter().find(|(k, _)| *k == key)?.1)? {
                crate::parser::ir::attr::AttrValue::Str(s, _) => Some(*s),
                _ => None,
            }
        }
        _ => None,
    }
}

fn position_attr(at: usize) -> MlirAttr {
    MlirAttr::DenseI64(vec![at as i64])
}

/// The `llvm` ops an op of `struct` becomes; `Ok(false)` for one with no form here.
pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut MlirEmit,
) -> Result<bool, String> {
    let operands = operands_of(module, op);
    match module.get_string(module.op(op).name) {
        "array.make" => {
            let ty = result_type(module, op, 0).ok_or("no result")?;
            let mut acc = emit.op("llvm.mlir.undef", &[], &[ty], vec![])[0];
            for (at, &part) in operands.iter().enumerate() {
                acc = emit.op(
                    "llvm.insertvalue",
                    &[acc, part],
                    &[ty],
                    vec![("position", position_attr(at))],
                )[0];
            }
            emit.replace_with(&[acc]);
        }
        "struct.make" => {
            let ty = result_type(module, op, 0).ok_or("no result")?;
            let Some(Type::Aggregate {
                kind: AggKind::Struct,
                fields,
                repr,
            }) = ctx.get_type(ty.base()).cloned()
            else {
                return Ok(false);
            };
            if repr == Repr::Packed {
                return Ok(false);
            }
            let order = physical_order(module, ctx, &fields, repr);
            let mut acc = emit.op("llvm.mlir.undef", &[], &[ty], vec![])[0];
            for (at, &declared) in order.iter().enumerate() {
                let part = *operands.get(declared).ok_or("a field without a value")?;
                acc = emit.op(
                    "llvm.insertvalue",
                    &[acc, part],
                    &[ty],
                    vec![("position", position_attr(at))],
                )[0];
            }
            emit.replace_with(&[acc]);
        }
        "struct.extract" | "array.extract" => {
            let [s] = operands[..] else { return Ok(false) };
            let MlirValue::Ir(value) = s else {
                return Ok(false);
            };
            let at = position(
                module,
                ctx,
                module.value(value).ty,
                field_of(ctx, module, op).ok_or("no field")?,
            )
            .ok_or("no such field")?;
            let result = emit.op(
                "llvm.extractvalue",
                &[s],
                &[result_type(module, op, 0).ok_or("no result")?],
                vec![("position", position_attr(at))],
            );
            emit.replace_with(&result);
        }
        "struct.insert" | "array.insert" => {
            let [v, s] = operands[..] else {
                return Ok(false);
            };
            let MlirValue::Ir(value) = s else {
                return Ok(false);
            };
            let ty = module.value(value).ty;
            let at = position(
                module,
                ctx,
                ty,
                field_of(ctx, module, op).ok_or("no field")?,
            )
            .ok_or("no such field")?;
            // `llvm.insertvalue` takes the container first, then the value
            let result = emit.op(
                "llvm.insertvalue",
                &[s, v],
                &[ty],
                vec![("position", position_attr(at))],
            );
            emit.replace_with(&result);
        }
        "struct.unpack" => {
            let [s] = operands[..] else { return Ok(false) };
            let MlirValue::Ir(value) = s else {
                return Ok(false);
            };
            let ty = module.value(value).ty;
            let Some(Type::Aggregate {
                kind: AggKind::Struct,
                fields,
                repr,
            }) = ctx.get_type(ty.base()).cloned()
            else {
                return Ok(false);
            };
            let order = physical_order(module, ctx, &fields, repr);
            let mut values = Vec::new();
            for declared in 0..module.op(op).results.len() {
                let at = order
                    .iter()
                    .position(|&i| i == declared)
                    .ok_or("a field out of range")?;
                values.push(
                    emit.op(
                        "llvm.extractvalue",
                        &[s],
                        &[result_type(module, op, declared).ok_or("no result")?],
                        vec![("position", position_attr(at))],
                    )[0],
                );
            }
            emit.replace_with(&values);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// A struct is `!llvm.struct<(…)>`, its fields in layout order; an array `!llvm.array<N x T>`.
pub(super) fn convert_type(
    ctx: &Context,
    module: &Module,
    ty: TypeId,
    convert: &dyn Fn(TypeId) -> TypeId,
) -> Option<TypeId> {
    if let Some(Type::Array { elem, len }) = ctx.get_type(ty.base()).cloned() {
        return Some(ctx.extension::<LlvmTypes>().array_of(
            ctx,
            module,
            convert(elem),
            u32::try_from(len.value()?).ok()?,
        ));
    }
    let Some(Type::Aggregate {
        kind: AggKind::Struct,
        fields,
        repr,
    }) = ctx.get_type(ty.base()).cloned()
    else {
        return None;
    };
    if repr == Repr::Packed {
        return None;
    }
    let order = physical_order(module, ctx, &fields, repr);
    // a function value is the address of the function (`func.constant`), which is what a field holds
    let ptr = ctx.intern_type(Type::Ptr);
    let converted: Vec<TypeId> = order
        .iter()
        .map(|&i| {
            let ty = fields[i].ty;
            if matches!(ctx.get_type(ty.base()), Some(Type::Func(_))) {
                convert(ptr)
            } else {
                convert(ty)
            }
        })
        .collect();
    Some(
        ctx.extension::<LlvmTypes>()
            .struct_of(ctx, module, &converted),
    )
}
