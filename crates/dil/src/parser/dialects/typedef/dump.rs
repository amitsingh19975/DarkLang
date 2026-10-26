//! Printing `type.def` in its custom syntax.

use std::fmt;

use dark_lang_common::index::Index;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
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
    if !op.sym_name.is_valid() {
        return None;
    }
    if module.get_string(op.name) == "type.trait" {
        let key = module.intern_string("members");
        let members = match ctx.get_attr(op.attrs)? {
            AttrValue::Dict(items, _) => {
                let (_, v) = items.iter().find(|(k, _)| *k == key)?;
                match ctx.get_attr(*v)? {
                    AttrValue::List(items, _) => items.clone(),
                    _ => return None,
                }
            }
            _ => return None,
        };
        return Some((|| {
            w.write_str("type.trait ")?;
            w.write_symbol_ref(module, &[op.sym_name])?;
            w.write_str(" = ")?;
            for (i, m) in members.iter().enumerate() {
                if i != 0 {
                    w.write_str(", ")?;
                }
                if let AttrValue::Str(s, _) = m {
                    w.write_str(module.get_string(*s))?;
                }
            }
            Ok(())
        })());
    }
    if module.get_string(op.name) != "type.def" {
        return None;
    }
    let key = module.intern_string("type");
    let body = match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            match ctx.get_attr(*v)? {
                AttrValue::Type(ty, _) => *ty,
                _ => return None,
            }
        }
        _ => return None,
    };
    Some((|| {
        w.write_str("type.def ")?;
        w.write_symbol_ref(module, &[op.sym_name])?;
        w.write_generics_header(ctx, module, op.attrs)?;
        w.write_str(" = ")?;
        w.write_type(ctx, module, body)
    })())
}
