//! Printing `dyn` ops in their custom syntax.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    module::Module,
    op::Op,
};

fn trait_str<'m>(ctx: &Context, module: &'m Module, op: &Op) -> Option<&'m str> {
    let key = module.attr_key("trait");
    let AttrValue::Dict(items, _) = ctx.get_attr(op.attrs)? else {
        return None;
    };
    let (_, val) = items.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*val)? {
        AttrValue::Str(s, _) => Some(module.get_string(*s)),
        _ => None,
    }
}

fn slot_num(ctx: &Context, module: &Module, op: &Op) -> Option<i128> {
    let key = module.attr_key("slot");
    let AttrValue::Dict(items, _) = ctx.get_attr(op.attrs)? else {
        return None;
    };
    let (_, val) = items.iter().find(|(k, _)| *k == key)?;
    match ctx.get_attr(*val)? {
        AttrValue::Int(id, _) => module.get_int(*id),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id),
            _ => None,
        },
        _ => None,
    }
}

fn write_escaped_str(w: &mut Writer<'_>, s: &str) -> fmt::Result {
    w.write_str("\"")?;
    for c in s.chars() {
        match c {
            '\\' => w.write_str("\\\\")?,
            '"' => w.write_str("\\\"")?,
            '\n' => w.write_str("\\n")?,
            '\r' => w.write_str("\\r")?,
            '\t' => w.write_str("\\t")?,
            c => write!(w, "{c}")?,
        }
    }
    w.write_str("\"")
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
    let name = module.get_string(op.name);
    let tr = trait_str(ctx, module, op)?;
    let slot = slot_num(ctx, module, op)?;
    match name {
        "dyn.slot_word" if op.operands.len() == 1 && op.results.len() == 1 => Some((|| {
            w.write_str("dyn.slot_word ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            write_escaped_str(w, tr)?;
            write!(w, "[{slot}]")?;
            w.write_extra_attrs(ctx, module, op.attrs, &["trait", "slot"], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, module.value(op.results[0].0).ty)
        })()),
        "dyn.call" if op.operands.len() >= 2 => Some((|| {
            w.write_str("dyn.call ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str(", ")?;
            write_escaped_str(w, tr)?;
            write!(w, "[{slot}](")?;
            if op.operands.len() > 2 {
                w.write_uses(module, &op.operands[2..])?;
            }
            w.write_str(")")?;
            w.write_extra_attrs(ctx, module, op.attrs, &["trait", "slot"], " ")?;
            w.write_str(" : (")?;
            for (i, u) in op.operands[2..].iter().enumerate() {
                if i > 0 {
                    w.write_str(", ")?;
                }
                w.write_type(ctx, module, module.value(u.value).ty)?;
            }
            w.write_str(") -> ")?;
            match op.results.len() {
                0 => w.write_str("()"),
                1 => w.write_type(ctx, module, module.value(op.results[0].0).ty),
                _ => {
                    w.write_str("(")?;
                    for (i, (v, _)) in op.results.iter().enumerate() {
                        if i > 0 {
                            w.write_str(", ")?;
                        }
                        w.write_type(ctx, module, module.value(*v).ty)?;
                    }
                    w.write_str(")")
                }
            }
        })()),
        _ => None,
    }
}
