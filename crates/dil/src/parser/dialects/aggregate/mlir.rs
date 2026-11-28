//! `struct` for MLIR: `llvm.mlir.undef`, `insertvalue` and `extractvalue`, and `!llvm.struct<(…)>`.
//!
//! ```text
//! %s = struct.make %a, %b : struct<x: i64, y: f32>     %u = llvm.mlir.undef : !llvm.struct<(i64, f32)>
//!                                                       %s = llvm.insertvalue %a, %u[0] …     %t = llvm.insertvalue %b, %s[1] …
//! %x = struct.extract %s, y : …                         %x = llvm.extractvalue %s[1] : !llvm.struct<(i64, f32)>
//! ```
//!
//! A struct of the `reorder` repr lists its fields in the order the layout puts them (`ir::layout`), so the layout LLVM
//! computes for the struct is the one `llvm.getelementptr` uses. A packed struct is an integer by now (`lower-packed`), and a `union`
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

fn is_index(ctx: &Context, ty: TypeId) -> bool {
    matches!(ctx.get_type(ty.base()), Some(Type::Index))
}

/// An `index` is a 64 bit integer inside an `!llvm.struct` or `!llvm.array` (the `llvm` dialect has no `index` type): `value`, of type `ty`, as a field holds it.
fn to_field(ctx: &Context, emit: &mut MlirEmit, value: MlirValue, ty: TypeId) -> MlirValue {
    if is_index(ctx, ty) {
        let i64t = ctx.intern_type(Type::Integer(64));
        emit.op("arith.index_cast", &[value], &[i64t], vec![])[0]
    } else {
        value
    }
}

/// A field of type `ty` read as `extractvalue` gives it, as the IR's type says.
fn from_field(ctx: &Context, emit: &mut MlirEmit, extracted: MlirValue, ty: TypeId) -> MlirValue {
    if is_index(ctx, ty) {
        emit.op("arith.index_cast", &[extracted], &[ty], vec![])[0]
    } else {
        extracted
    }
}

/// The type `extractvalue` returns for a field of type `ty`.
fn in_field(ctx: &Context, ty: TypeId) -> TypeId {
    if is_index(ctx, ty) {
        ctx.intern_type(Type::Integer(64))
    } else {
        ty
    }
}

fn position_attr(at: usize) -> MlirAttr {
    MlirAttr::DenseI64(vec![at as i64])
}

/// The `gen` ops an op on a struct or array with a parameter in it becomes (`crates/mlir/shim/gen`): `gen.undef`, `gen.insertvalue` and
/// `gen.extractvalue` at the place a field is *declared*, since where it is laid out depends on the types; `gen-specialize` makes them the
/// `llvm` ops once they are known. `Ok(false)` when the op's aggregate has no parameter.
fn convert_generic(ctx: &Context, module: &Module, op: OpId, emit: &mut MlirEmit) -> Result<bool, String> {
    let data = module.op(op);
    let name = module.get_string(data.name);
    let aggregate = match name {
        "struct.make" | "array.make" | "union.make" => result_type(module, op, 0),
        _ => data.operands.last().map(|u| module.value(u.value).ty),
    };
    let Some(aggregate) = aggregate.filter(|&t| crate::parser::ir::types::is_generic(ctx, t)) else {
        return Ok(false);
    };
    // where a field is declared: a struct's by its name, an array's element by its number
    let declared = |field: dark_lang_common::value_store::StringLiteralId| -> Option<usize> {
        match ctx.get_type(aggregate.base())? {
            Type::Aggregate { fields, .. } => fields.iter().position(|f| f.name == field),
            Type::Array { .. } => module.get_string(field).parse().ok(),
            _ => None,
        }
    };
    let operands = operands_of(module, op);
    match name {
        "struct.make" | "array.make" => {
            let mut acc = emit.op("gen.undef", &[], &[aggregate], vec![])[0];
            for (at, &part) in operands.iter().enumerate() {
                acc = emit.op("gen.insertvalue", &[acc, part], &[aggregate], vec![("position", MlirAttr::Int(at as i64, None))])[0];
            }
            emit.replace_with(&[acc]);
        }
        "struct.extract" | "array.extract" => {
            let [s] = operands[..] else { return Ok(false) };
            let at = declared(field_of(ctx, module, op).ok_or("no field")?).ok_or("no such field")?;
            let wanted = result_type(module, op, 0).ok_or("no result")?;
            let got = emit.op("gen.extractvalue", &[s], &[wanted], vec![("position", MlirAttr::Int(at as i64, None))]);
            emit.replace_with(&got);
        }
        "struct.insert" | "array.insert" => {
            let [v, s] = operands[..] else { return Ok(false) };
            let at = declared(field_of(ctx, module, op).ok_or("no field")?).ok_or("no such field")?;
            let made = emit.op("gen.insertvalue", &[s, v], &[aggregate], vec![("position", MlirAttr::Int(at as i64, None))]);
            emit.replace_with(&made);
        }
        // a union with a parameter in it: its field by the place it is declared at; `gen-specialize` gives it a slot of the instance's size
        "union.make" => {
            let [x] = operands[..] else { return Ok(false) };
            let at = declared(field_of(ctx, module, op).ok_or("no field")?).ok_or("no such field")?;
            let made = emit.op("gen.union_make", &[x], &[aggregate], vec![("position", MlirAttr::Int(at as i64, None))]);
            emit.replace_with(&made);
        }
        "union.extract" => {
            let [u] = operands[..] else { return Ok(false) };
            let at = declared(field_of(ctx, module, op).ok_or("no field")?).ok_or("no such field")?;
            let wanted = result_type(module, op, 0).ok_or("no result")?;
            let got = emit.op("gen.union_extract", &[u], &[wanted], vec![("position", MlirAttr::Int(at as i64, None))]);
            emit.replace_with(&got);
        }
        "struct.unpack" => {
            let [s] = operands[..] else { return Ok(false) };
            let mut values = Vec::new();
            for at in 0..data.results.len() {
                let wanted = result_type(module, op, at).ok_or("no result")?;
                values.push(emit.op("gen.extractvalue", &[s], &[wanted], vec![("position", MlirAttr::Int(at as i64, None))])[0]);
            }
            emit.replace_with(&values);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// The `llvm` ops an op of `struct` becomes; `Ok(false)` for one with no form here.
pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut MlirEmit,
) -> Result<bool, String> {
    if convert_generic(ctx, module, op, emit)? {
        return Ok(true);
    }
    let operands = operands_of(module, op);
    match module.get_string(module.op(op).name) {
        "array.make" => {
            let ty = result_type(module, op, 0).ok_or("no result")?;
            let elem = match ctx.get_type(ty.base()) {
                Some(Type::Array { elem, .. }) => *elem,
                _ => return Ok(false),
            };
            let mut acc = emit.op("llvm.mlir.undef", &[], &[ty], vec![])[0];
            for (at, &part) in operands.iter().enumerate() {
                let part = to_field(ctx, emit, part, elem);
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
                let part = to_field(ctx, emit, part, fields[declared].ty);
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
            let wanted = result_type(module, op, 0).ok_or("no result")?;
            let result = emit.op(
                "llvm.extractvalue",
                &[s],
                &[in_field(ctx, wanted)],
                vec![("position", position_attr(at))],
            );
            let result = from_field(ctx, emit, result[0], wanted);
            emit.replace_with(&[result]);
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
            let stored = module.value(module.op(op).operands[0].value).ty;
            let v = to_field(ctx, emit, v, stored);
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
                let wanted = result_type(module, op, declared).ok_or("no result")?;
                let extracted = emit.op(
                    "llvm.extractvalue",
                    &[s],
                    &[in_field(ctx, wanted)],
                    vec![("position", position_attr(at))],
                )[0];
                values.push(from_field(ctx, emit, extracted, wanted));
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
    // one with a parameter in it is the `gen` dialect's, laid out when it is specialized (`crates/mlir/shim/gen`)
    if crate::parser::ir::types::is_generic(ctx, ty) {
        return None;
    }
    if let Some(Type::Array { elem, len }) = ctx.get_type(ty.base()).cloned() {
        return Some(ctx.extension::<LlvmTypes>().array_of(
            ctx,
            module,
            convert(in_field(ctx, elem)),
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
                convert(in_field(ctx, ty))
            }
        })
        .collect();
    Some(
        ctx.extension::<LlvmTypes>()
            .struct_of(ctx, module, &converted),
    )
}
