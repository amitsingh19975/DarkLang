//! Printing `tensor` ops in their custom syntax.

use std::fmt;

use crate::parser::ir::{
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
        "tensor.splat" if n == 1 && one_result => (|| {
            w.write_str("tensor.splat ")?;
            w.write_uses(module, &op.operands)?;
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
        "tensor.insert_slice" if n >= 2 && one_result => (|| {
            w.write_str("tensor.insert_slice ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(" into ")?;
            w.write_uses(module, &op.operands[1..2])?;
            crate::parser::dialects::shaped::write_slice(w, ctx, module, op, 2)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" into ")?;
            w.write_type(ctx, module, ty_of(1))
        })(),
        "tensor.concat" if n >= 1 && one_result => (|| {
            use crate::parser::ir::attr::AttrValue;
            let dim = match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key("dim");
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| match ctx.get_attr(*v) {
                        Some(AttrValue::Int(id, _)) => module.get_int(*id).map(|n| n.to_string()),
                        _ => None,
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
        _ => return None,
    })
}
