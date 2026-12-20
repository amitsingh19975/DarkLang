//! Printing `func` ops in their custom syntax; anything that does not have the shape the syntax
//! needs prints in the generic form.

use std::fmt;

use dark_lang_common::index::Index;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    module::Module,
    op::Op,
    types::{Type, TypeSig},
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
    match module.get_string(op.name) {
        "func.func" => function(w, ctx, module, op),
        "func.call" => call(w, ctx, module, op),
        "func.constant" if op.results.len() == 1 => Some((|| {
            w.write_str("func.constant ")?;
            if let Some(value) = attr(ctx, module, op, "value") {
                w.write_attr_value(ctx, module, value, false)?;
            }
            w.write_str(" : ")?;
            w.write_type(ctx, module, module.value(op.results[0].0).ty)
        })()),
        "func.call_indirect" if !op.operands.is_empty() => Some((|| {
            w.write_str("func.call_indirect ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("(")?;
            w.write_uses(module, &op.operands[1..])?;
            w.write_str(")")?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, module.value(op.operands[0].value).ty)
        })()),
        "func.return" if op.results.is_empty() => Some(ret(w, ctx, module, op)),
        _ => None,
    }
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

fn types(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    tys: &[crate::parser::ir::ids::TypeId],
) -> fmt::Result {
    for (i, ty) in tys.iter().enumerate() {
        if i != 0 {
            w.write_str(", ")?;
        }
        w.write_type(ctx, module, *ty)?;
    }
    Ok(())
}

/// ` {own}` after parameter `i`, when it has attributes.
fn param_attrs(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    attrs: &Option<Vec<AttrValue>>,
    i: usize,
) -> fmt::Result {
    match attrs.as_ref().and_then(|a| a.get(i)) {
        Some(dict @ AttrValue::Dict(items, _)) if !items.is_empty() => {
            let id = ctx.intern_attr(dict.clone());
            w.write_extra_attrs(ctx, module, id, &[], " ")
        }
        _ => Ok(()),
    }
}

fn function(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    if !op.sym_name.is_valid() || !op.operands.is_empty() || !op.results.is_empty() {
        return None;
    }
    let sig: TypeSig = match attr(ctx, module, op, "function_type")? {
        AttrValue::Type(ty, _) => match ctx.get_type(ty.base())? {
            Type::Func(sig) => sig.clone(),
            _ => return None,
        },
        _ => return None,
    };

    // a body: the entry block's arguments are the parameters
    let blocks = match op.regions.as_slice() {
        [] => None,
        [region] => {
            let blocks = &module.region(*region).blocks;
            let entry = *blocks.first()?;
            let args = &module.block(entry).args;
            if args.len() != sig.inputs.len()
                || args
                    .iter()
                    .zip(&sig.inputs)
                    .any(|(a, t)| module.value(*a).ty != *t)
            {
                return None;
            }
            Some(blocks.clone())
        }
        _ => return None,
    };

    let visibility = match attr(ctx, module, op, "sym_visibility") {
        Some(AttrValue::Str(s, _)) => Some(module.get_string(*s)),
        _ => None,
    };

    // `arg_attrs` is printed beside the parameters when it has one dictionary for each
    let inline_attrs = match attr(ctx, module, op, "arg_attrs") {
        Some(AttrValue::List(items, _))
            if items.len() == sig.inputs.len()
                && items.iter().all(|i| matches!(i, AttrValue::Dict(..))) =>
        {
            Some(items.clone())
        }
        _ => None,
    };

    Some((|| {
        w.write_str("func.func ")?;
        if let Some(v) = visibility {
            w.write_str(v)?;
            w.write_str(" ")?;
        }
        w.write_symbol_ref(module, &[op.sym_name])?;
        w.write_str("(")?;
        match &blocks {
            Some(blocks) => {
                let entry = blocks[0];
                for (i, arg) in module.block(entry).args.iter().enumerate() {
                    if i != 0 {
                        w.write_str(", ")?;
                    }
                    w.write_value_ref(module, *arg)?;
                    w.write_str(": ")?;
                    w.write_type(ctx, module, module.value(*arg).ty)?;
                    param_attrs(w, ctx, module, &inline_attrs, i)?;
                }
            }
            None => {
                for (i, ty) in sig.inputs.iter().enumerate() {
                    if i != 0 {
                        w.write_str(", ")?;
                    }
                    w.write_type(ctx, module, *ty)?;
                    param_attrs(w, ctx, module, &inline_attrs, i)?;
                }
            }
        }
        w.write_str(")")?;

        match sig.outputs.as_slice() {
            [] => {}
            [one] if !matches!(ctx.get_type(one.base()), Some(Type::Func(_))) => {
                w.write_str(" -> ")?;
                w.write_type(ctx, module, *one)?;
            }
            many => {
                w.write_str(" -> (")?;
                types(w, ctx, module, many)?;
                w.write_str(")")?;
            }
        }

        // Hide `generics` when the signature already mentions every generic parameter (since
        // `convert` derives `generics` from `function_type`), but keep it printed for body-only
        // generic parameters (e.g. `func.func @size_of() -> index { gen.sizeof : !gen.t<0> }`).
        let hide_generics = {
            let gen_count = match attr(ctx, module, op, "generics") {
                Some(AttrValue::List(list, _)) => list.len(),
                _ => 0,
            };
            if gen_count == 0 {
                true
            } else {
                let mut sig_max: Option<u32> = None;
                let mut seen = std::collections::HashSet::new();
                for &t in sig.inputs.iter().chain(sig.outputs.iter()) {
                    crate::parser::ir::types::params_of(ctx, t, &mut seen, &mut |v| {
                        sig_max = Some(sig_max.map_or(v.index, |m| m.max(v.index)));
                    });
                }
                sig_max.is_some_and(|m| (m as usize) + 1 >= gen_count)
            }
        };

        let hidden: &[&str] = match (inline_attrs.is_some(), hide_generics) {
            (true, true) => &["sym_name", "function_type", "sym_visibility", "generics", "arg_attrs"],
            (true, false) => &["sym_name", "function_type", "sym_visibility", "arg_attrs"],
            (false, true) => &["sym_name", "function_type", "sym_visibility", "generics"],
            (false, false) => &["sym_name", "function_type", "sym_visibility"],
        };
        w.write_extra_attrs(ctx, module, op.attrs, hidden, " attributes ")?;

        if let Some(blocks) = &blocks {
            w.write_str(" {\n")?;
            w.indent();
            w.write_block_ops(ctx, module, blocks[0])?;
            for &block in &blocks[1..] {
                w.write_block(ctx, module, block)?;
            }
            w.dedent();
            w.pad()?;
            w.write_str("}")?;
        }
        Ok(())
    })())
}

fn call(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let path = match attr(ctx, module, op, "callee")? {
        AttrValue::SymbolRef(path, _) => path.clone(),
        _ => return None,
    };
    Some((|| {
        w.write_str("func.call ")?;
        w.write_symbol_ref(module, &path)?;
        if let Some(AttrValue::List(args, _)) = attr(ctx, module, op, "bindings") {
            w.write_str("<")?;
            for (i, a) in args.iter().enumerate() {
                if i != 0 {
                    w.write_str(", ")?;
                }
                w.write_attr_value(ctx, module, a, true)?;
            }
            w.write_str(">")?;
        }
        w.write_str("(")?;
        w.write_uses(module, &op.operands)?;
        w.write_str(")")?;
        w.write_extra_attrs(ctx, module, op.attrs, &["callee", "bindings"], " ")?;
        w.write_str(" : (")?;
        let ins: Vec<_> = op
            .operands
            .iter()
            .map(|u| module.value(u.value).ty)
            .collect();
        types(w, ctx, module, &ins)?;
        w.write_str(") -> (")?;
        let outs: Vec<_> = op
            .results
            .iter()
            .map(|(v, _)| module.value(*v).ty)
            .collect();
        types(w, ctx, module, &outs)?;
        w.write_str(")")
    })())
}

fn ret(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> fmt::Result {
    w.write_str("func.return")?;
    if !op.operands.is_empty() {
        w.write_str(" ")?;
        w.write_uses(module, &op.operands)?;
        w.write_str(" : ")?;
        let tys: Vec<_> = op
            .operands
            .iter()
            .map(|u| module.value(u.value).ty)
            .collect();
        types(w, ctx, module, &tys)?;
    }
    Ok(())
}
