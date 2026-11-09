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
/// The end of the body of a forall that gives nothing: not written.
const IN_PARALLEL: Option<&str> = Some("scf.forall.in_parallel");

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
        "scf.for" => for_op(w, ctx, module, op),
        "scf.while" => while_op(w, ctx, module, op),
        "scf.execute_region" => execute_region(w, ctx, module, op),
        "scf.index_switch" => index_switch(w, ctx, module, op),
        "scf.parallel" => parallel(w, ctx, module, op),
        "scf.forall" => forall(w, ctx, module, op),
        "scf.reduce" => reduce(w, ctx, module, op),
        "scf.forall.in_parallel" => in_parallel(w, ctx, module, op),
        "scf.yield" | "scf.reduce.return" if op.results.is_empty() => {
            Some(yield_op(w, ctx, module, op, module.get_string(op.name), 0))
        }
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
    op.results
        .iter()
        .map(|(v, _)| module.value(*v).ty)
        .collect()
}

fn entry_args(
    module: &Module,
    op: &Op,
    region: usize,
) -> Option<Vec<crate::parser::ir::ids::ValueId>> {
    let r = *op.regions.get(region)?;
    let entry = *module.region(r).blocks.first()?;
    Some(module.block(entry).args.to_vec())
}

fn arrow(w: &mut Writer<'_>, ctx: &Context, module: &Module, tys: &[TypeId]) -> fmt::Result {
    w.write_str(" -> (")?;
    types(w, ctx, module, tys)?;
    w.write_str(")")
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
        let ins: Vec<_> = op
            .operands
            .iter()
            .map(|u| module.value(u.value).ty)
            .collect();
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
fn yield_op(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
    name: &str,
    lead: usize,
) -> fmt::Result {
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

fn execute_region(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<fmt::Result> {
    if op.regions.len() != 1 || !op.operands.is_empty() {
        return None;
    }
    Some((|| {
        w.write_str("scf.execute_region")?;
        if !op.results.is_empty() {
            arrow(w, ctx, module, &result_tys(module, op))?;
        }
        w.write_str(" ")?;
        w.write_region_body(ctx, module, op.regions[0], false, YIELD)?;
        w.write_extra_attrs(ctx, module, op.attrs, &[], " attributes ")
    })())
}

fn index_switch(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<fmt::Result> {
    use crate::parser::ir::attr::AttrValue;
    let cases = crate::parser::dialects::shaped::list_attr(ctx, module, op, "cases")?;
    if op.regions.len() != cases.len() + 1 || op.operands.len() != 1 {
        return None;
    }
    Some((|| {
        w.write_str("scf.index_switch ")?;
        w.write_uses(module, &op.operands)?;
        if !op.results.is_empty() {
            arrow(w, ctx, module, &result_tys(module, op))?;
        }
        for (case, region) in cases.iter().zip(&op.regions) {
            w.write_str(" case ")?;
            if let AttrValue::Int(id, _) = case {
                w.write_str(
                    &module
                        .get_int(*id)
                        .map_or("?".to_owned(), |n| n.to_string()),
                )?;
            }
            w.write_str(" ")?;
            w.write_region_body(ctx, module, *region, false, YIELD)?;
        }
        w.write_str(" default ")?;
        w.write_region_body(ctx, module, op.regions[op.regions.len() - 1], false, YIELD)?;
        w.write_extra_attrs(ctx, module, op.attrs, &["cases"], " attributes ")
    })())
}

/// `(%a, %b)`: values from operand `from`, `n` of them.
fn tuple(w: &mut Writer<'_>, module: &Module, op: &Op, from: usize, n: usize) -> fmt::Result {
    w.write_str("(")?;
    for i in 0..n {
        if i != 0 {
            w.write_str(", ")?;
        }
        w.write_uses(module, &op.operands[from + i..from + i + 1])?;
    }
    w.write_str(")")
}

fn induction_variables(
    w: &mut Writer<'_>,
    module: &Module,
    args: &[crate::parser::ir::ids::ValueId],
) -> fmt::Result {
    w.write_str("(")?;
    for (i, arg) in args.iter().enumerate() {
        if i != 0 {
            w.write_str(", ")?;
        }
        w.write_value_ref(module, *arg)?;
    }
    w.write_str(")")
}

fn parallel(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let args = entry_args(module, op, 0)?;
    let n = args.len();
    if op.regions.len() != 1 || op.operands.len() != 3 * n + op.results.len() {
        return None;
    }
    Some((|| {
        w.write_str("scf.parallel ")?;
        induction_variables(w, module, &args)?;
        w.write_str(" = ")?;
        tuple(w, module, op, 0, n)?;
        w.write_str(" to ")?;
        tuple(w, module, op, n, n)?;
        w.write_str(" step ")?;
        tuple(w, module, op, 2 * n, n)?;
        if !op.results.is_empty() {
            w.write_str(" init ")?;
            tuple(w, module, op, 3 * n, op.results.len())?;
            arrow(w, ctx, module, &result_tys(module, op))?;
        }
        w.write_str(" ")?;
        w.write_region_body(ctx, module, op.regions[0], false, Some("scf.reduce"))?;
        w.write_extra_attrs(ctx, module, op.attrs, &[], " attributes ")
    })())
}

fn forall(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let args = entry_args(module, op, 0)?;
    let shared = op.results.len();
    let n = args.len().checked_sub(shared)?;
    let bounds = op.operands.len().checked_sub(shared)?;
    if op.regions.len() != 1 || n == 0 || !(bounds == n || bounds == 3 * n) {
        return None;
    }
    Some((|| {
        w.write_str("scf.forall ")?;
        induction_variables(w, module, &args[..n])?;
        if bounds == n {
            w.write_str(" in ")?;
            tuple(w, module, op, 0, n)?;
        } else {
            w.write_str(" = ")?;
            tuple(w, module, op, 0, n)?;
            w.write_str(" to ")?;
            tuple(w, module, op, n, n)?;
            w.write_str(" step ")?;
            tuple(w, module, op, 2 * n, n)?;
        }
        if shared > 0 {
            w.write_str(" shared_outs(")?;
            for i in 0..shared {
                if i != 0 {
                    w.write_str(", ")?;
                }
                w.write_value_ref(module, args[n + i])?;
                w.write_str(" = ")?;
                w.write_uses(module, &op.operands[bounds + i..bounds + i + 1])?;
            }
            w.write_str(")")?;
            arrow(w, ctx, module, &result_tys(module, op))?;
        }
        w.write_str(" ")?;
        w.write_region_body(
            ctx,
            module,
            op.regions[0],
            false,
            if shared == 0 { IN_PARALLEL } else { None },
        )?;
        w.write_extra_attrs(ctx, module, op.attrs, &[], " attributes ")
    })())
}

fn in_parallel(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    if op.regions.len() != 1 || !op.operands.is_empty() {
        return None;
    }
    Some((|| {
        w.write_str("scf.forall.in_parallel ")?;
        w.write_region_body(ctx, module, op.regions[0], false, YIELD)
    })())
}

fn reduce(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    if op.regions.len() != op.operands.len() {
        return None;
    }
    Some((|| {
        w.write_str("scf.reduce(")?;
        for (i, u) in op.operands.iter().enumerate() {
            if i != 0 {
                w.write_str(", ")?;
            }
            w.write_uses(module, std::slice::from_ref(u))?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, module.value(u.value).ty)?;
        }
        w.write_str(")")?;
        for region in &op.regions {
            w.write_str(" ")?;
            w.write_region_body(ctx, module, *region, true, None)?;
        }
        Ok(())
    })())
}
