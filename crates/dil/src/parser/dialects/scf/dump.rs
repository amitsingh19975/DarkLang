//! Printing `scf` ops in their custom syntax; a shape the syntax cannot express prints
//! generically.

use std::fmt;

use crate::parser::ir::{
    context::Context,
    dumper::{DumpItem, Writer},
    ids::TypeId,
    module::Module,
    op::Op,
    types::Type,
};

const YIELD: Option<&str> = Some("scf.yield");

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
        "scf.if" => if_op(w, ctx, module, op),
        "scf.for" => for_op(w, ctx, module, op),
        "scf.while" => while_op(w, ctx, module, op),
        "scf.yield" if op.results.is_empty() => Some(yield_op(w, ctx, module, op, "scf.yield", 0)),
        "scf.condition" if op.results.is_empty() && !op.operands.is_empty() => {
            Some(yield_op(w, ctx, module, op, "scf.condition", 1))
        }
        _ => None,
    }
}

fn types(w: &mut Writer<'_>, ctx: &Context, module: &Module, tys: &[TypeId]) -> fmt::Result {
    for (i, ty) in tys.iter().enumerate() {
        if i != 0 {
            w.write_str(", ")?;
        }
        w.write_type(ctx, module, *ty)?;
    }
    Ok(())
}

fn result_tys(module: &Module, op: &Op) -> Vec<TypeId> {
    op.results.iter().map(|(v, _)| module.value(*v).ty).collect()
}

fn entry_args(module: &Module, op: &Op, region: usize) -> Option<Vec<crate::parser::ir::ids::ValueId>> {
    let r = *op.regions.get(region)?;
    let entry = *module.region(r).blocks.first()?;
    Some(module.block(entry).args.to_vec())
}

fn arrow(w: &mut Writer<'_>, ctx: &Context, module: &Module, tys: &[TypeId]) -> fmt::Result {
    w.write_str(" -> (")?;
    types(w, ctx, module, tys)?;
    w.write_str(")")
}

fn if_op(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    if op.operands.len() != 1 || !(1..=2).contains(&op.regions.len()) {
        return None;
    }
    if op.regions.iter().any(|&r| module.region(r).blocks.len() != 1) {
        return None;
    }
    Some((|| {
        w.write_str("scf.if ")?;
        w.write_uses(module, &op.operands)?;
        let results = result_tys(module, op);
        if !results.is_empty() {
            arrow(w, ctx, module, &results)?;
        }
        w.write_str(" ")?;
        w.write_region_body(ctx, module, op.regions[0], false, YIELD)?;
        if let Some(&other) = op.regions.get(1) {
            w.write_str(" else ")?;
            w.write_region_body(ctx, module, other, false, YIELD)?;
        }
        w.write_extra_attrs(ctx, module, op.attrs, &[], " attributes ")
    })())
}

fn for_op(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let carried = op.operands.len().checked_sub(3)?;
    let args = entry_args(module, op, 0)?;
    if op.regions.len() != 1 || args.len() != 1 + carried || op.results.len() != carried {
        return None;
    }
    let iv_ty = module.value(args[0]).ty;
    Some((|| {
        w.write_str("scf.for ")?;
        w.write_value_ref(module, args[0])?;
        w.write_str(" = ")?;
        w.write_uses(module, &op.operands[0..1])?;
        w.write_str(" to ")?;
        w.write_uses(module, &op.operands[1..2])?;
        w.write_str(" step ")?;
        w.write_uses(module, &op.operands[2..3])?;
        if !matches!(ctx.get_type(iv_ty.base()), Some(Type::Index)) {
            w.write_str(" : ")?;
            w.write_type(ctx, module, iv_ty)?;
        }
        if carried > 0 {
            w.write_str(" iter_args(")?;
            for i in 0..carried {
                if i != 0 {
                    w.write_str(", ")?;
                }
                w.write_value_ref(module, args[1 + i])?;
                w.write_str(" = ")?;
                w.write_uses(module, &op.operands[3 + i..4 + i])?;
            }
            w.write_str(")")?;
            arrow(w, ctx, module, &result_tys(module, op))?;
        }
        w.write_str(" ")?;
        w.write_region_body(ctx, module, op.regions[0], false, YIELD)?;
        w.write_extra_attrs(ctx, module, op.attrs, &[], " attributes ")
    })())
}

fn while_op(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let before = entry_args(module, op, 0)?;
    let after = entry_args(module, op, 1)?;
    if op.regions.len() != 2 || before.len() != op.operands.len() {
        return None;
    }
    Some((|| {
        w.write_str("scf.while (")?;
        for (i, arg) in before.iter().enumerate() {
            if i != 0 {
                w.write_str(", ")?;
            }
            w.write_value_ref(module, *arg)?;
            w.write_str(" = ")?;
            w.write_uses(module, &op.operands[i..i + 1])?;
        }
        w.write_str(") : (")?;
        let ins: Vec<_> = op.operands.iter().map(|u| module.value(u.value).ty).collect();
        types(w, ctx, module, &ins)?;
        w.write_str(") -> (")?;
        types(w, ctx, module, &result_tys(module, op))?;
        w.write_str(") ")?;
        w.write_region_body(ctx, module, op.regions[0], false, None)?;
        w.write_str(" do ")?;
        w.write_region_body(ctx, module, op.regions[1], !after.is_empty(), YIELD)?;
        w.write_extra_attrs(ctx, module, op.attrs, &[], " attributes ")
    })())
}

/// `scf.yield %a, %b : T, U` / `scf.condition(%c) %a : T`; `lead` operands come before the list.
fn yield_op(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op, name: &str, lead: usize) -> fmt::Result {
    w.write_str(name)?;
    if lead == 1 {
        w.write_str("(")?;
        w.write_uses(module, &op.operands[0..1])?;
        w.write_str(")")?;
    }
    let rest = &op.operands[lead..];
    if !rest.is_empty() {
        w.write_str(" ")?;
        w.write_uses(module, rest)?;
        w.write_str(" : ")?;
        let tys: Vec<_> = rest.iter().map(|u| module.value(u.value).ty).collect();
        types(w, ctx, module, &tys)?;
    }
    Ok(())
}
