//! Printing the affine attributes and the ops `affine.apply` and `affine.for`.

use std::fmt;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    dumper::{DumpItem, Writer},
    module::Module,
    op::Op,
};

use super::{
    AffineDialect, AffineMapId, AffineSetId, AffineStore,
    convert::{MAP, SET},
};

pub(super) fn dump(
    _dialect: &AffineDialect,
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    item: DumpItem<'_>,
) -> Option<fmt::Result> {
    match item {
        DumpItem::Attribute { payload, .. } => {
            if !payload.is_valid() {
                return None;
            }
            let (kind, id) = payload.to_u32s();
            let store = ctx.extension::<AffineStore>();
            let text = match kind {
                MAP => super::more::spell(
                    w.mlir(),
                    store.display_map(AffineMapId::new(id as i32)).to_string(),
                ),
                SET => super::more::spell(
                    w.mlir(),
                    store.display_set(AffineSetId::new(id as i32)).to_string(),
                ),
                _ => return None,
            };
            Some(w.write_str(&text))
        }
        DumpItem::Operation(op) => match module.get_string(op.name) {
            "affine.apply" => apply(w, ctx, module, op),
            "affine.for" => for_loop(w, ctx, module, op),
            "affine.yield" if op.results.is_empty() => Some((|| {
                w.write_str("affine.yield")?;
                if !op.operands.is_empty() {
                    w.write_str(" ")?;
                    w.write_uses(module, &op.operands)?;
                    w.write_str(" : ")?;
                    for (i, u) in op.operands.iter().enumerate() {
                        if i != 0 {
                            w.write_str(", ")?;
                        }
                        w.write_type(ctx, module, module.value(u.value).ty)?;
                    }
                }
                Ok(())
            })()),
            _ => super::more::dump(w, ctx, module, op),
        },
        _ => None,
    }
}

fn attr<'c>(ctx: &'c Context, module: &Module, op: &Op, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            ctx.get_attr(*v)
        }
        _ => None,
    }
}

fn apply(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let map_attr = attr(ctx, module, op, "map")?;
    let AttrValue::Dialect { payload, .. } = map_attr else {
        return None;
    };
    let (kind, id) = payload.to_u32s();
    if kind != MAP || op.results.len() != 1 {
        return None;
    }
    let store = ctx.extension::<AffineStore>();
    let map = store.map(AffineMapId::new(id as i32)).clone();
    let (dims, symbols) = (map.dims as usize, map.symbols as usize);
    if op.operands.len() != dims + symbols {
        return None;
    }
    Some((|| {
        w.write_str("affine.apply ")?;
        w.write_str(&super::more::spell(
            w.mlir(),
            store.display_map(AffineMapId::new(id as i32)).to_string(),
        ))?;
        w.write_str("(")?;
        w.write_uses(module, &op.operands[..dims])?;
        w.write_str(")")?;
        if symbols > 0 {
            w.write_str("[")?;
            w.write_uses(module, &op.operands[dims..])?;
            w.write_str("]")?;
        }
        Ok(())
    })())
}

/// The integer a `Typed { Int }` bound attribute holds.
fn literal(ctx: &Context, module: &Module, value: &AttrValue) -> Option<String> {
    let inner = match value {
        AttrValue::Typed { value, .. } => ctx.get_attr(*value)?,
        other => other,
    };
    match inner {
        AttrValue::Int(id, _) => module.integer(*id).map(|n| n.to_string()),
        _ => None,
    }
}

fn for_loop(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let region = *op.regions.first()?;
    let entry = *module.region(region).blocks.first()?;
    let iv = *module.block(entry).args.first()?;
    let lower = attr(ctx, module, op, "lower_bound").and_then(|v| literal(ctx, module, v));
    let upper = attr(ctx, module, op, "upper_bound").and_then(|v| literal(ctx, module, v));
    let step = attr(ctx, module, op, "step").and_then(|v| literal(ctx, module, v))?;
    let value_bounds = usize::from(lower.is_none()) + usize::from(upper.is_none());
    // after the bound operands come the initial values of the loop-carried ones
    let carried = op.operands.len().checked_sub(value_bounds)?;
    let args = module.block(entry).args.to_vec();
    if op.regions.len() != 1 || args.len() != 1 + carried || op.results.len() != carried {
        return None;
    }
    Some((|| {
        let mut operands = op.operands.iter();
        w.write_str("affine.for ")?;
        w.write_value_ref(module, iv)?;
        w.write_str(" = ")?;
        for (i, bound) in [&lower, &upper].into_iter().enumerate() {
            if i == 1 {
                w.write_str(" to ")?;
            }
            match bound {
                Some(text) => w.write_str(text)?,
                None => {
                    if let Some(u) = operands.next() {
                        w.write_uses(module, std::slice::from_ref(u))?;
                    }
                }
            }
        }
        if step != "1" {
            w.write_str(" step ")?;
            w.write_str(&step)?;
        }
        if carried > 0 {
            w.write_str(" iter_args(")?;
            for i in 0..carried {
                if i != 0 {
                    w.write_str(", ")?;
                }
                w.write_value_ref(module, args[1 + i])?;
                w.write_str(" = ")?;
                w.write_uses(module, &op.operands[value_bounds + i..value_bounds + i + 1])?;
            }
            w.write_str(") -> (")?;
            for (i, (v, _)) in op.results.iter().enumerate() {
                if i != 0 {
                    w.write_str(", ")?;
                }
                w.write_type(ctx, module, module.value(*v).ty)?;
            }
            w.write_str(")")?;
        }
        w.write_str(" ")?;
        w.write_region_body(ctx, module, region, false, Some("affine.yield"))
    })())
}
