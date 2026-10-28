//! Printing the `ptr` ops.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    ids::TypeId,
    module::Module,
    op::Op,
};

/// The accessed type of an op that names one in an attribute (`ptr.offset`, `ptr.alloca`).
fn elem(ctx: &Context, module: &Module, op: &Op) -> Option<TypeId> {
    let key = module.keys.elem;
    let AttrValue::Dict(items, _) = ctx.get_attr(op.attrs)? else { return None };
    let (_, value) = items.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*value)? {
        AttrValue::Type(ty, _) => Some(*ty),
        _ => None,
    }
}

pub(super) fn dump(w: &mut Writer<'_>, ctx: &Context, module: &Module, item: DumpItem<'_>) -> Option<fmt::Result> {
    let DumpItem::Operation(op) = item else { return None };
    let name = module.get_string(op.name);
    let ty_of = |i: usize| module.value(op.operands[i].value).ty;
    let (n, results) = (op.operands.len(), op.results.len());
    let accessed = elem(ctx, module, op);
    let attrs = |w: &mut Writer<'_>| w.write_extra_attrs(ctx, module, op.attrs, &["elem"], " ");
    Some(match name {
        "ptr.null" if n == 0 && results == 1 => w.write_str(name),
        "ptr.free" if n == 1 && results == 0 => (|| {
            w.write_str("ptr.free ")?;
            w.write_uses(module, &op.operands)
        })(),
        "ptr.load" if n == 1 && results == 1 => (|| {
            w.write_str("ptr.load ")?;
            w.write_uses(module, &op.operands)?;
            attrs(w)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, module.value(op.results[0].0).ty)
        })(),
        "ptr.store" if n == 2 && results == 0 => (|| {
            w.write_str("ptr.store ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[1..2])?;
            attrs(w)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        })(),
        "ptr.offset" if n == 2 && results == 1 && accessed.is_some() => (|| {
            w.write_str("ptr.offset ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[1..2])?;
            attrs(w)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, accessed.unwrap_or(TypeId::POISON))
        })(),
        "ptr.alloca" | "ptr.alloc" if n <= 1 && results == 1 && accessed.is_some() => (|| {
            w.write_str(name)?;
            if n == 1 {
                w.write_str(" ")?;
                w.write_uses(module, &op.operands)?;
            }
            attrs(w)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, accessed.unwrap_or(TypeId::POISON))
        })(),
        "ptr.to_int" | "ptr.from_int" | "ptr.from_memref" | "ptr.to_memref" if n >= 1 && results == 1 => (|| {
            w.write_str(name)?;
            w.write_str(" ")?;
            w.write_uses(module, &op.operands)?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, module.value(op.results[0].0).ty)
        })(),
        _ => return None,
    })
}
