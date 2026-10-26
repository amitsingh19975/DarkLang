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
