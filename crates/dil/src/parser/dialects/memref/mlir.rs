//! `memref` for MLIR: an allocation has two operand groups (the dynamic sizes, and the symbols of its layout map), whose sizes it wants as an attribute.

use dark_lang_common::index::Index as _;
use crate::parser::ir::{
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

pub(super) fn attrs(
    ctx: &Context,
    module: &Module,
    op: OpId,
    attrs: &mut MlirAttrs,
) -> Result<(), String> {
    use crate::parser::ir::{attr::AttrValue, types::Type};
    let data = module.op(op);
    // an attribute of the op, as the IR keeps it
    let own = |key: &str| -> Option<&AttrValue> {
        let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else {
            return None;
        };
        let key = module.attr_key(key);
        items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v))
    };
    let int = |v: &AttrValue| match v {
        AttrValue::Int(id, _) => module.get_int(*id).map(|n| n as i64),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
            Some(AttrValue::Int(id, _)) => module.get_int(*id).map(|n| n as i64),
            _ => None,
        },
        _ => None,
    };
    // a list of integers where an entry that is an operand is a placeholder: the numbers (MLIR's dynamic marker for an operand) and how many are operands
    let entries = |key: &str| -> Option<(Vec<i64>, i32)> {
        let AttrValue::List(items, _) = own(key)? else {
            return None;
        };
        let mut dynamic = 0;
        let numbers = items
            .iter()
            .map(|v| {
                int(v).unwrap_or_else(|| {
                    dynamic += 1;
                    i64::MIN
                })
            })
            .collect();
        Some((numbers, dynamic))
    };
    let i32t = ctx.intern_type(Type::Integer(32));
    let i64t = ctx.intern_type(Type::Integer(64));
    match module.get_string(data.name) {
        // `subview` and `reinterpret_cast`: the static part of the offsets, sizes and strides, and how many of each are operands
        "memref.subview" | "memref.reinterpret_cast" => {
            let (offsets, sizes, strides) = (
                entries("static_offsets").ok_or("no offsets")?,
                entries("static_sizes").ok_or("no sizes")?,
                entries("static_strides").ok_or("no strides")?,
            );
            attrs.set(
                "operandSegmentSizes",
                MlirAttr::DenseI32(vec![1, offsets.1, sizes.1, strides.1]),
            );
            attrs.set("static_offsets", MlirAttr::DenseI64(offsets.0));
            attrs.set("static_sizes", MlirAttr::DenseI64(sizes.0));
            attrs.set("static_strides", MlirAttr::DenseI64(strides.0));
        }
        "memref.expand_shape" => {
            if let Some((shape, _)) = entries("static_output_shape") {
                attrs.set("static_output_shape", MlirAttr::DenseI64(shape));
            }
        }
        "memref.prefetch" => {
            for (ours, theirs) in [("is_write", "isWrite"), ("is_data_cache", "isDataCache")] {
                if let Some(v) = own(ours) {
                    attrs.set(theirs, MlirAttr::Ir(v.clone()));
                }
            }
            if let Some(n) = own("locality_hint").and_then(int) {
                attrs.set("localityHint", MlirAttr::Int(n, Some(i32t)));
            }
        }
        "memref.assume_alignment" => {
            if let Some(n) = own("alignment").and_then(int) {
                attrs.set("alignment", MlirAttr::Int(n, Some(i32t)));
            }
        }
        "memref.transpose" => {
            if let Some(AttrValue::List(order, _)) = own("permutation") {
                let order: Option<Vec<u32>> = order.iter().map(|v| int(v).map(|n| n as u32)).collect();
                attrs.set("permutation", MlirAttr::Permutation(order.ok_or("a permutation that is not numbers")?));
            }
        }
        // the kind is a number of MLIR's enum (`AtomicRMWKind`), in the order MLIR has them: by name
        "memref.atomic_rmw" => {
            let kind = match own("kind") {
                Some(AttrValue::Str(s, _)) => module.get_string(*s).to_owned(),
                Some(AttrValue::Id(id, _)) => module.get_ident(*id).to_owned(),
                _ => return Err("an atomic update with no kind".into()),
            };
            let code = [
                "addf", "addi", "andi", "assign", "maximumf", "maxnumf", "maxs", "maxu", "minimumf",
                "minnumf", "mins", "minu", "mulf", "muli", "ori", "xori",
            ]
            .iter()
            .position(|k| *k == kind)
            .ok_or_else(|| format!("MLIR has no atomic update `{kind}`"))?;
            attrs.set("kind", MlirAttr::Int(code as i64, Some(i64t)));
        }
        "memref.load" | "memref.store" => {
            if let Some(v) = attrs.take("nontemporal") {
                if let Some(b) = v.as_flag_bool() {
                    attrs.set("nontemporal", MlirAttr::Bool(b));
                }
            }
            // `readonly` is a DIL-internal hint consumed by `memref/lower.rs`; MLIR's
            // `memref.load` has no `readonly` attribute.
            attrs.take("readonly");
        }
        _ => {}
    }
    if matches!(
        module.get_string(data.name),
        "memref.alloca" | "memref.alloc"
    ) {
        if let Some(n) = own("alignment").and_then(int) {
            attrs.set("alignment", MlirAttr::Int(n, Some(i64t)));
        }
        attrs.set(
            "operandSegmentSizes",
            MlirAttr::DenseI32(vec![data.operands.len() as i32, 0]),
        );
    }
    Ok(())
}

/// `memref.leak` is the ownership dialect's way of giving a buffer up: MLIR has nothing like it (the buffer is simply never freed), so the op is
/// nothing and its result, a view, is the buffer.
pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
) -> Result<bool, String> {
    use crate::parser::ir::{attr::AttrValue, types::Type};
    if module.get_string(module.op(op).name) == "memref.global" && module.op(op).sym_name.is_valid() {
        // the bytes live in the shared runtime, and every module the JIT makes only declares the symbol (a `memref.global` with no initial value
        // is an external declaration for MLIR): defined once, shared by every function
        let data = module.op(op);
        let own = |key: &str| -> Option<&AttrValue> {
            let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else { return None };
            let key = module.attr_key(key);
            items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v))
        };
        let Some(AttrValue::Type(ty, _)) = own("type") else { return Err("a global needs a type".into()) };
        let Some(Type::Memref { elem, dims, .. }) = ctx.get_type(ty.base()) else { return Err("a global of a memref type".into()) };
        let mut count = 1u64;
        for d in dims.iter() {
            count = count.checked_mul(d.value().ok_or("a global of a size that is not known")? as u64).ok_or("a global too large")?;
        }
        let held = ctx.intern_type(Type::Array { elem: *elem, len: crate::parser::ir::types::Dim::Fixed(count) });
        let size = crate::vm::memory::size_of(module, ctx, held)?;
        let name = module.get_ident(data.sym_name).to_owned();
        let constant = own("constant").is_some();
        let bytes = super::super::llvm::memory::data_of(module, ctx, name.clone(), size, own("initial_value"), constant)?;
        let mut attrs = vec![("sym_name", MlirAttr::Str(name)), ("type", MlirAttr::Type(*ty))];
        if constant {
            attrs.push(("constant", MlirAttr::Unit));
        }
        emit.data.push(bytes);
        emit.declare("memref.global", &[], attrs, 0);
        return Ok(true);
    }
    // an allocation of a size that is a value parameter (`memref.alloca() : memref<#gen.v<1>xf32>`): MLIR writes the size `?`, so it is an
    // operand, `gen.value 1`, which `gen-specialize` makes the number (or the size of the argument the parameter came from)
    if matches!(module.get_string(module.op(op).name), "memref.alloc" | "memref.alloca") {
        let data = module.op(op);
        let result = data.results.first().map(|(v, _)| module.value(*v).ty);
        if let Some(Type::Memref { dims, .. }) = result.and_then(|t| ctx.get_type(t.base())) {
            if dims.iter().any(|d| matches!(d, crate::parser::ir::types::Dim::Param(_))) {
                let index = ctx.intern_type(Type::Index);
                let mut given = crate::parser::ir::mlir::operands_of(module, op).into_iter();
                let mut sizes = Vec::new();
                for d in dims.iter() {
                    match d {
                        crate::parser::ir::types::Dim::Dynamic => sizes.extend(given.next()),
                        crate::parser::ir::types::Dim::Param(var) => {
                            sizes.extend(emit.op("gen.value", &[], &[index], vec![("index", MlirAttr::Int(i64::from(var.index), None))]));
                        }
                        crate::parser::ir::types::Dim::Fixed(_) => {}
                    }
                }
                let own = |key: &str| -> Option<&AttrValue> {
                    let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else { return None };
                    let key = module.attr_key(key);
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v))
                };
                let mut attrs = vec![("operandSegmentSizes", MlirAttr::DenseI32(vec![sizes.len() as i32, 0]))];
                if let Some(AttrValue::Int(id, _)) = own("alignment") {
                    if let Some(n) = module.integer(*id).and_then(|n| n.to_i64()) {
                        attrs.push(("alignment", MlirAttr::Int(n, Some(ctx.intern_type(Type::Integer(64))))));
                    }
                }
                let name = if module.get_string(data.name) == "memref.alloc" { "memref.alloc" } else { "memref.alloca" };
                let made = emit.op(name, &sizes, &[result.unwrap_or(index)], attrs);
                emit.replace_with(&made);
                return Ok(true);
            }
        }
    }
    if module.get_string(module.op(op).name) != "memref.leak" {
        return Ok(false);
    }
    let operands = crate::parser::ir::mlir::operands_of(module, op);
    let results = module.op(op).results.len();
    emit.replace_with(&operands[..results.min(operands.len())]);
    Ok(true)
}
