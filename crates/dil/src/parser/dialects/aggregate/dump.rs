//! Printing `struct` / `union` ops in their custom syntax.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    ids::TypeId,
    module::Module,
    op::Op,
};

fn field<'m>(ctx: &Context, module: &'m Module, op: &Op) -> Option<&'m str> {
    let key = module.keys.field;
    let AttrValue::Dict(items, _) = ctx.get_attr(op.attrs)? else {
        return None;
    };
    let (_, value) = items.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*value)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s)),
        _ => None,
    }
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    item: DumpItem<'_>,
) -> Option<fmt::Result> {
    let DumpItem::Operation(op) = item else {
        return None;
    };
    if let Some(done) = super::extra::dump(w, ctx, module, op) {
        return Some(done);
    }
    let name = module.get_string(op.name);
    let n = op.operands.len();
    let one_result = op.results.len() == 1;
    let result_ty = || {
        op.results
            .first()
            .map(|(v, _)| module.value(*v).ty)
            .unwrap_or(TypeId::POISON)
    };
    // the aggregate type is the first operand's, or the result's when the op builds one
    let agg_ty = |i: usize| module.value(op.operands[i].value).ty;
    Some(match name {
        "struct.make" | "array.make" if one_result => (|| {
            w.write_str(name)?;
            if n > 0 {
                w.write_str(" ")?;
                w.write_uses(module, &op.operands)?;
            }
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, result_ty())
        })(),
        "struct.extract" | "union.extract" | "array.extract" if n == 1 && one_result => {
            let f = field(ctx, module, op)?;
            (|| {
                write!(w, "{name} ")?;
                w.write_uses(module, &op.operands)?;
                w.write_str(", ")?;
                w.write_name(f)?;
                w.write_extra_attrs(ctx, module, op.attrs, &["field"], " ")?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, agg_ty(0))
            })()
        }
        "struct.insert" | "array.insert" if n == 2 && one_result => {
            let f = field(ctx, module, op)?;
            (|| {
                write!(w, "{name} ")?;
                w.write_uses(module, &op.operands[0..1])?;
                w.write_str(" into ")?;
                w.write_uses(module, &op.operands[1..2])?;
                w.write_str(", ")?;
                w.write_name(f)?;
                w.write_extra_attrs(ctx, module, op.attrs, &["field"], " ")?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, agg_ty(1))
            })()
        }
        "union.make" if n == 1 && one_result => {
            let f = field(ctx, module, op)?;
            (|| {
                w.write_str("union.make ")?;
                w.write_uses(module, &op.operands)?;
                w.write_str(", ")?;
                w.write_name(f)?;
                w.write_extra_attrs(ctx, module, op.attrs, &["field"], " ")?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, result_ty())
            })()
        }
        _ => return None,
    })
}
