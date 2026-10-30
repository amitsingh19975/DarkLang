//! Printing `arith` ops in their custom syntax. An op that does not have the shape its syntax
//! needs (built by hand, wrong operand count) falls back to the generic form.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    module::Module,
    op::Op,
};

use super::ops::{OpClass, classify};

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    item: DumpItem<'_>,
) -> Option<fmt::Result> {
    let DumpItem::Operation(op) = item else {
        return None;
    };
    let name = module.get_string(op.name);
    if let Some(spec) = super::specs::find(name) {
        return crate::parser::declarative::dump(w, ctx, module, op, spec);
    }
    let class = classify(name)?;
    let operands = op.operands.len();
    let results = op.results.len();

    // validate before writing anything: `None` means "print me generically"
    let shaped = match class {
        OpClass::Constant => {
            operands == 0 && results == 1 && attr(ctx, module, op, "value").is_some()
        }
        // printed by the declarative engine above
        OpClass::IntBinary | OpClass::FloatBinary | OpClass::FloatUnary => false,
        OpClass::CmpI | OpClass::CmpF => {
            operands == 2 && results == 1 && predicate(ctx, module, op).is_some()
        }
        OpClass::Select => operands == 3 && results == 1,
        OpClass::Cast(_) => operands == 1 && results == 1,
    };
    if !shaped {
        return None;
    }
    Some(print(w, ctx, module, op, name, class))
}

fn attr<'c>(ctx: &'c Context, module: &Module, op: &Op, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, value) = items.iter().find(|(k, _)| *k == key)?;
            ctx.get_attr(*value)
        }
        _ => None,
    }
}

fn predicate(ctx: &Context, module: &Module, op: &Op) -> Option<&'static str> {
    match attr(ctx, module, op, "predicate")? {
        AttrValue::Str(s, _) => Some(module.get_string(*s)),
        _ => None,
    }
}

fn print(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
    name: &str,
    class: OpClass,
) -> fmt::Result {
    let ty_of = |i: usize| module.value(op.operands[i].value).ty;
    w.write_str(name)?;
    match class {
        OpClass::Constant => {
            w.write_extra_attrs(ctx, module, op.attrs, &["value"], " ")?;
            w.write_str(" ")?;
            if let Some(value) = attr(ctx, module, op, "value") {
                w.write_attr_value(ctx, module, value, true)?;
            }
            Ok(())
        }
        OpClass::IntBinary | OpClass::FloatBinary | OpClass::FloatUnary => Ok(()),
        OpClass::Select => {
            w.write_str(" ")?;
            w.write_uses(module, &op.operands)?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            // the result type is the operand type (the select's too: its first operand is `i1`)
            w.write_type(ctx, module, module.value(op.results[0].0).ty)
        }
        OpClass::CmpI | OpClass::CmpF => {
            w.write_str(" ")?;
            w.write_str(predicate(ctx, module, op).unwrap_or(""))?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands)?;
            w.write_extra_attrs(ctx, module, op.attrs, &["predicate"], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))
        }
        OpClass::Cast(_) => {
            w.write_str(" ")?;
            w.write_uses(module, &op.operands)?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty_of(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, module.value(op.results[0].0).ty)
        }
    }
}
