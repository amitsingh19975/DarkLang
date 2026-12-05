//! Printing `memref` ops in their custom syntax.

use dark_lang_common::index::Index;
use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    ids::TypeId,
    module::Module,
    op::Op,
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
    let result_ty = || op.results.first().map(|(v, _)| module.value(*v).ty);
    let n = op.operands.len();
    let name = module.get_string(op.name);
    if super::extras::OPS.contains(&name) {
        return super::extras::dump(w, ctx, module, op);
    }
    Some(match name {
        "memref.alloc" | "memref.alloca" if op.results.len() == 1 => (|| {
            w.write_str(name)?;
            w.write_str("(")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(")")?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.dealloc" if n == 1 && op.results.is_empty() => (|| {
            w.write_str("memref.dealloc ")?;
            w.write_uses(module, &op.operands)?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        "memref.load" if n >= 1 && op.results.len() == 1 => (|| {
            w.write_str("memref.load ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..])?;
            w.write_str("]")?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        "memref.store" if n >= 2 && op.results.is_empty() => (|| {
            w.write_str("memref.store ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[2..])?;
            w.write_str("]")?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(1))
        })(),
        "memref.dim" if n == 2 && op.results.len() == 1 => (|| {
            w.write_str("memref.dim ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        "memref.subview" if n >= 1 && op.results.len() == 1 => (|| {
            w.write_str("memref.subview ")?;
            w.write_uses(module, &op.operands[0..1])?;
            crate::parser::dialects::shaped::write_slice(w, ctx, module, op, 1)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.atomic_rmw" if n >= 2 && op.results.len() == 1 => (|| {
            let kind = match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key("kind");
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| {
                        match ctx.get_attr(*v) {
                            Some(AttrValue::Str(s, _)) => Some(module.get_string(*s).to_owned()),
                            _ => None,
                        }
                    })
                }
                _ => None,
            };
            write!(w, "memref.atomic_rmw {} ", kind.as_deref().unwrap_or("?"))?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[2..])?;
            w.write_str("]")?;
            w.write_extra_attrs(ctx, module, op.attrs, &["kind"], " ")?;
            w.write_str(" : (")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(", ")?;
            w.write_type(ctx, module, ty_of(1))?;
            w.write_str(") -> ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.realloc" if n >= 1 && op.results.len() == 1 => (|| {
            w.write_str("memref.realloc ")?;
            w.write_uses(module, &op.operands[0..1])?;
            if n > 1 {
                w.write_str("(")?;
                w.write_uses(module, &op.operands[1..])?;
                w.write_str(")")?;
            }
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.global" if op.sym_name.is_valid() => (|| {
            w.write_str("memref.global ")?;
            w.write_symbol_ref(module, &[op.sym_name])?;
            w.write_extra_attrs(
                ctx,
                module,
                op.attrs,
                &["sym_name", "type", "initial_value"],
                " ",
            )?;
            let entry = |key: &str| match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key(key);
                    items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
                }
                _ => None,
            };
            w.write_str(" : ")?;
            if let Some(AttrValue::Type(ty, _)) = entry("type").and_then(|a| ctx.get_attr(a)) {
                w.write_type(ctx, module, *ty)?;
            }
            if let Some(value) = entry("initial_value").and_then(|a| ctx.get_attr(a)) {
                w.write_str(" = ")?;
                w.write_attr_value(ctx, module, value, false)?;
            }
            Ok(())
        })(),
        "memref.get_global" if op.results.len() == 1 => (|| {
            let name = match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key("name");
                    items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
                }
                _ => None,
            };
            w.write_str("memref.get_global ")?;
            if let Some(value) = name.and_then(|a| ctx.get_attr(a)) {
                w.write_attr_value(ctx, module, value, false)?;
            }
            w.write_str(" : ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.collapse_shape" | "memref.expand_shape" if n >= 1 && op.results.len() == 1 => {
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
                if name == "memref.expand_shape" {
                    if let Some(shape) = crate::parser::dialects::shaped::list_attr(
                        ctx,
                        module,
                        op,
                        "static_output_shape",
                    ) {
                        w.write_str(" ")?;
                        crate::parser::dialects::shaped::write_entries(w, module, op, &shape, 1)?;
                    }
                }
                w.write_str(" : ")?;
                w.write_type(ctx, module, ty_of(0))?;
                w.write_str(" into ")?;
                w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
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
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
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
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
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
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.from_ptr" if n == 2 && op.results.len() == 1 => (|| {
            w.write_str("memref.from_ptr ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.as_ptr" if n == 1 && op.results.len() == 1 => (|| {
            w.write_str("memref.as_ptr ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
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
        "memref.transpose" if n == 1 && op.results.len() == 1 => (|| {
            let perm = crate::parser::dialects::shaped::list_attr(ctx, module, op, "permutation")
                .unwrap_or_default();
            w.write_str("memref.transpose ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(" [")?;
            for (k, item) in perm.iter().enumerate() {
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
            w.write_str("] : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.field" if n == 1 && op.results.len() == 1 => (|| {
            let field = match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key("field");
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| {
                        match ctx.get_attr(*v) {
                            Some(AttrValue::Str(s, _)) => Some(module.get_string(*s).to_owned()),
                            _ => None,
                        }
                    })
                }
                _ => None,
            };
            w.write_str("memref.field ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            w.write_str(field.as_deref().unwrap_or("?"))?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.leak" if n == 1 && op.results.len() <= 1 => (|| {
            w.write_str("memref.leak ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        "memref.cast" if n == 1 && op.results.len() == 1 => (|| {
            w.write_str("memref.cast ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.copy" if n == 2 && op.results.is_empty() => (|| {
            w.write_str("memref.copy ")?;
            w.write_uses(module, &op.operands)?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, ty_of(1))
        })(),
        _ => return None,
    })
}

fn _unused(_: &Op, _: &AttrValue) {}
