//! Printing `tensor` ops in their custom syntax.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    ids::TypeId,
    module::Module,
};

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    item: DumpItem<'_>,
) -> Option<fmt::Result> {
    let DumpItem::Operation(op) = item else {
        return None;
    };
    let ty_of = |i: usize| module.value(op.operands[i].value).ty;
    let result_ty = || {
        op.results
            .first()
            .map(|(v, _)| module.value(*v).ty)
            .unwrap_or(TypeId::POISON)
    };
    let n = op.operands.len();
    let one_result = op.results.len() == 1;
    let name = module.get_string(op.name);
    if super::regions::OPS.contains(&name) {
        return super::regions::dump(w, ctx, module, op);
    }
    if super::more::OPS.contains(&name) {
        return super::more::dump(w, ctx, module, op);
    }
    Some(match name {
        "tensor.empty" if one_result => (|| {
            w.write_str("tensor.empty(")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(")")?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "tensor.extract" if n >= 1 && one_result => (|| {
            w.write_str("tensor.extract ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..])?;
            w.write_str("]")?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        "tensor.insert" if n >= 2 && one_result => (|| {
            w.write_str("tensor.insert ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(" into ")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[2..])?;
            w.write_str("]")?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(1))
        })(),
        "tensor.splat" if n >= 1 && one_result => (|| {
            w.write_str("tensor.splat ")?;
            w.write_uses(module, &op.operands[0..1])?;
            if n > 1 {
                w.write_str("[")?;
                w.write_uses(module, &op.operands[1..])?;
                w.write_str("]")?;
            }
            w.write_str(" : ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "tensor.from_elements" if one_result => (|| {
            w.write_str("tensor.from_elements")?;
            if n > 0 {
                w.write_str(" ")?;
                w.write_uses(module, &op.operands)?;
            }
            w.write_str(" : ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "tensor.dim" if n == 2 && one_result => (|| {
            w.write_str("tensor.dim ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        "tensor.cast" if n == 1 && one_result => (|| {
            w.write_str("tensor.cast ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "tensor.rank" if n == 1 && one_result => (|| {
            w.write_str("tensor.rank ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        "tensor.extract_slice" if n >= 1 && one_result => (|| {
            w.write_str("tensor.extract_slice ")?;
            w.write_uses(module, &op.operands[0..1])?;
            crate::parser::dialects::shaped::write_slice(w, ctx, module, op, 1)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "tensor.insert_slice" | "tensor.parallel_insert_slice"
            if n >= 2 && (one_result || op.results.is_empty()) =>
        {
            (|| {
                w.write_str(name)?;
                w.write_str(" ")?;
                w.write_uses(module, &op.operands[0..1])?;
                w.write_str(" into ")?;
                w.write_uses(module, &op.operands[1..2])?;
                crate::parser::dialects::shaped::write_slice(w, ctx, module, op, 2)?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, ty_of(0))?;
                w.write_str(" into ")?;
                w.write_type(ctx, module, ty_of(1))
            })()
        }
        "tensor.concat" if n >= 1 && one_result => (|| {
            use crate::parser::ir::attr::AttrValue;
            let dim = match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key("dim");
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| {
                        match ctx.get_attr(*v) {
                            Some(AttrValue::Int(id, _)) => {
                                module.get_int(*id).map(|n| n.to_string())
                            }
                            _ => None,
                        }
                    })
                }
                _ => None,
            };
            write!(w, "tensor.concat dim({}) ", dim.as_deref().unwrap_or("?"))?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : (")?;
            for i in 0..n {
                if i != 0 {
                    w.write_str(", ")?;
                }
                w.write_type(ctx, module, ty_of(i))?;
            }
            w.write_str(") -> ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "tensor.reshape" if n == 2 && op.results.len() == 1 => (|| {
            w.write_str("tensor.reshape ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("(")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str(") : (")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(", ")?;
            w.write_type(ctx, module, ty_of(1))?;
            w.write_str(") -> ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "tensor.collapse_shape" | "tensor.expand_shape" if n >= 1 && op.results.len() == 1 => {
            (|| {
                let groups =
                    crate::parser::dialects::shaped::list_attr(ctx, module, op, "reassociation")
                        .unwrap_or_default();
                w.write_str(name)?;
                w.write_str(" ")?;
                w.write_uses(module, &op.operands[0..1])?;
                w.write_str(" [")?;
                for (i, g) in groups.iter().enumerate() {
                    if i != 0 {
                        w.write_str(", ")?;
                    }
                    w.write_str("[")?;
                    if let AttrValue::List(items, _) = g {
                        for (k, item) in items.iter().enumerate() {
                            if k != 0 {
                                w.write_str(", ")?;
                            }
                            if let AttrValue::Int(id, _) = item {
                                w.write_str(
                                    &module
                                        .get_int(*id)
                                        .map_or("?".to_owned(), |v| v.to_string()),
                                )?;
                            }
                        }
                    }
                    w.write_str("]")?;
                }
                w.write_str("]")?;
                if name == "tensor.expand_shape" {
                    if let Some(shape) = crate::parser::dialects::shaped::list_attr(
                        ctx,
                        module,
                        op,
                        "static_output_shape",
                    ) {
                        w.write_str(" output_shape ")?;
                        crate::parser::dialects::shaped::write_entries(w, module, op, &shape, 1)?;
                    }
                }
                w.write_str(" : ")?;
                w.write_type(ctx, module, ty_of(0))?;
                w.write_str(" into ")?;
                w.write_type(ctx, module, result_ty())
            })()
        }
        "memref.reshape" if n == 2 && op.results.len() == 1 => (|| {
            w.write_str("memref.reshape ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("(")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str(") : (")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(", ")?;
            w.write_type(ctx, module, ty_of(1))?;
            w.write_str(") -> ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "memref.reinterpret_cast" if n >= 1 && op.results.len() == 1 => (|| {
            use crate::parser::dialects::shaped::{list_attr, write_entries};
            w.write_str("memref.reinterpret_cast ")?;
            w.write_uses(module, &op.operands[0..1])?;
            let mut next = 1;
            for (key, word) in [
                ("static_offsets", " to offset: "),
                ("static_sizes", ", sizes: "),
                ("static_strides", ", strides: "),
            ] {
                w.write_str(word)?;
                next = write_entries(
                    w,
                    module,
                    op,
                    &list_attr(ctx, module, op, key).unwrap_or_default(),
                    next,
                )?;
            }
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "memref.view" if n >= 1 && op.results.len() == 1 => (|| {
            use crate::parser::dialects::shaped::{list_attr, write_entries};
            w.write_str("memref.view ")?;
            w.write_uses(module, &op.operands[0..1])?;
            let mut next = 1;
            for key in ["static_byte_shift", "static_sizes"] {
                next = write_entries(
                    w,
                    module,
                    op,
                    &list_attr(ctx, module, op, key).unwrap_or_default(),
                    next,
                )?;
            }
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "memref.assume_alignment" if n == 1 && op.results.len() == 1 => (|| {
            let alignment = match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key("alignment");
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| {
                        match ctx.get_attr(*v) {
                            Some(AttrValue::Int(id, _)) => {
                                module.get_int(*id).map(|n| n.to_string())
                            }
                            _ => None,
                        }
                    })
                }
                _ => None,
            };
            w.write_str("memref.assume_alignment ")?;
            w.write_uses(module, &op.operands)?;
            write!(w, ", {} : ", alignment.as_deref().unwrap_or("?"))?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        "memref.prefetch" if n >= 1 && op.results.is_empty() => (|| {
            let get = |key: &str| match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key(key);
                    items
                        .iter()
                        .find(|(k, _)| *k == key)
                        .and_then(|(_, v)| ctx.get_attr(*v))
                }
                _ => None,
            };
            let write = matches!(get("is_write"), Some(AttrValue::Bool(true, _)));
            let data = !matches!(get("is_data_cache"), Some(AttrValue::Bool(false, _)));
            let locality = match get("locality_hint") {
                Some(AttrValue::Int(id, _)) => module.get_int(*id).map_or(3, |n| n as i64),
                _ => 3,
            };
            w.write_str("memref.prefetch ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..])?;
            write!(
                w,
                "], {}, locality<{locality}>, {} : ",
                if write { "write" } else { "read" },
                if data { "data" } else { "instr" }
            )?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        _ => return None,
    })
}
