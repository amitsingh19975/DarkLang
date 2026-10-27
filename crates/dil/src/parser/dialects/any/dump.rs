//! Printing the `any` ops: `any.box %x : i32 to any`.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    module::Module,
};

pub(super) fn dump(w: &mut Writer<'_>, ctx: &Context, module: &Module, item: DumpItem<'_>) -> Option<fmt::Result> {
    let DumpItem::Operation(op) = item else { return None };
    let name = module.get_string(op.name);
    if !matches!(name, "any.box" | "any.is" | "any.unbox") || op.operands.len() != 1 || op.results.len() != 1 {
        return None;
    }
    let operand_ty = module.value(op.operands[0].value).ty;
    // the type written after `to`: the result of a box or an unbox, the attribute of an `is`
    let target = match name {
        "any.is" => {
            let key = module.intern_string("type");
            let AttrValue::Dict(items, _) = ctx.get_attr(op.attrs)? else { return None };
            let (_, value) = items.iter().find(|(k, _)| *k == key)?;
            match ctx.get_attr(*value)? {
                AttrValue::Type(ty, _) => *ty,
                _ => return None,
            }
        }
        _ => module.value(op.results[0].0).ty,
    };
    Some((|| {
        w.write_str(name)?;
        w.write_str(" ")?;
        w.write_uses(module, &op.operands)?;
        w.write_extra_attrs(ctx, module, op.attrs, &["type"], " ")?;
        w.write_str(" : ")?;
        w.write_type(ctx, module, operand_ty)?;
        w.write_str(" to ")?;
        w.write_type(ctx, module, target)
    })())
}
