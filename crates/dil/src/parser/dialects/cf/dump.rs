//! Printing `cf` ops in their custom syntax.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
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
    if !op.results.is_empty() {
        return None;
    }
    match module.get_string(op.name) {
        "cf.assert" if op.operands.len() == 1 => Some((|| {
            let message = match ctx.get_attr(op.attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = module.attr_key("msg");
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| {
                        match ctx.get_attr(*v) {
                            Some(AttrValue::Str(s, _)) => Some(module.get_string(*s).to_owned()),
                            _ => None,
                        }
                    })
                }
                _ => None,
            };
            w.write_str("cf.assert ")?;
            w.write_uses(module, &op.operands)?;
            write!(w, ", \"{}\"", message.as_deref().unwrap_or(""))
        })()),
        "cf.br" if op.operands.is_empty() && op.successors.len() == 1 => Some((|| {
            w.write_str("cf.br ")?;
            w.write_successor(ctx, module, &op.successors[0])
        })()),
        "cf.cond_br" if op.operands.len() == 1 && op.successors.len() == 2 => Some((|| {
            w.write_str("cf.cond_br ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(", ")?;
            w.write_successor(ctx, module, &op.successors[0])?;
            w.write_str(", ")?;
            w.write_successor(ctx, module, &op.successors[1])
        })()),
        "cf.switch" if op.operands.len() == 1 => switch(w, ctx, module, op),
        _ => None,
    }
}

fn switch(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let key = module.keys.case_values;
    let values = match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            match ctx.get_attr(*v)? {
                AttrValue::List(values, _) => values.clone(),
                _ => return None,
            }
        }
        _ => return None,
    };
    if op.successors.len() != values.len() + 1 {
        return None;
    }
    Some((|| {
        w.write_str("cf.switch ")?;
        w.write_uses(module, &op.operands)?;
        w.write_str(" : ")?;
        w.write_type(ctx, module, module.value(op.operands[0].value).ty)?;
        w.write_str(", [default: ")?;
        w.write_successor(ctx, module, &op.successors[0])?;
        for (value, successor) in values.iter().zip(&op.successors[1..]) {
            w.write_str(", ")?;
            // the case value is written without its type: the flag has it
            match value {
                AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
                    Some(v) => w.write_attr_value(ctx, module, v, true)?,
                    None => {}
                },
                other => w.write_attr_value(ctx, module, other, true)?,
            }
            w.write_str(": ")?;
            w.write_successor(ctx, module, successor)?;
        }
        w.write_str("]")
    })())
}
