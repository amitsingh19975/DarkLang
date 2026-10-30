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

    Some((|| {
        w.write_str("func.func ")?;
        if let Some(v) = visibility {
            w.write_str(v)?;
            w.write_str(" ")?;
        }
        w.write_symbol_ref(module, &[op.sym_name])?;
        w.write_generics_header(ctx, module, op.attrs)?;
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
                }
            }
            None => types(w, ctx, module, &sig.inputs)?,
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

        w.write_extra_attrs(
            ctx,
            module,
            op.attrs,
            &["sym_name", "function_type", "sym_visibility", "generics"],
            " attributes ",
        )?;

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
