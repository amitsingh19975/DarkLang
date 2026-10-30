//! Printing `memref` ops in their custom syntax.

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
            let list = |key: &str| match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key(key);
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| match ctx.get_attr(*v) {
                        Some(AttrValue::List(entries, _)) => Some(entries.clone()),
                        _ => None,
                    })
                }
                _ => None,
            };
            w.write_str("memref.subview ")?;
            w.write_uses(module, &op.operands[0..1])?;
            let mut next = 1;
            for key in ["static_offsets", "static_sizes", "static_strides"] {
                w.write_str("[")?;
                for (i, entry) in list(key).unwrap_or_default().iter().enumerate() {
                    if i != 0 {
                        w.write_str(", ")?;
                    }
                    match entry {
                        AttrValue::Int(id, _) => w.write_str(&module.get_int(*id).map_or("?".to_owned(), |n| n.to_string()))?,
                        _ => {
                            if let Some(used) = op.operands.get(next..next + 1) {
                                w.write_uses(module, used)?;
                            }
                            next += 1;
                        }
                    }
                }
                w.write_str("]")?;
            }
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result_ty().unwrap_or(TypeId::POISON))
        })(),
        "memref.field" if n == 1 && op.results.len() == 1 => (|| {
            let field = match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key("field");
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| match ctx.get_attr(*v) {
                        Some(AttrValue::Str(s, _)) => Some(module.get_string(*s).to_owned()),
                        _ => None,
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

#[allow(dead_code)]
fn _unused(_: &Op, _: &AttrValue) {}
