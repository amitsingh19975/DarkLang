//! `scf` for MLIR: `scf.parallel` and `scf.forall` group their operands (the bounds of each kind, the values to start from), and say how many belong to each group.

use crate::parser::ir::{
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

pub(super) fn attrs(
    ctx: &crate::parser::ir::context::Context,
    module: &Module,
    op: OpId,
    attrs: &mut MlirAttrs,
) -> Result<(), String> {
    use crate::parser::ir::attr::AttrValue;
    let data = module.op(op);
    let name = module.get_string(data.name);
    if name == "scf.index_switch" {
        // the values of the cases are an array of integers for MLIR (ours is a list of attributes)
        let key = module.attr_key("cases");
        let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs).ok_or("no attributes")? else {
            return Ok(());
        };
        let Some((_, list)) = items.iter().find(|(k, _)| *k == key) else {
            return Ok(());
        };
        let Some(AttrValue::List(values, _)) = ctx.get_attr(*list) else {
            return Ok(());
        };
        let numbers = values
            .iter()
            .map(|v| match v {
                AttrValue::Int(id, _) => module.get_int(*id).map(|n| n as i64),
                AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
                    Some(AttrValue::Int(id, _)) => module.get_int(*id).map(|n| n as i64),
                    _ => None,
                },
                _ => None,
            })
            .collect::<Option<Vec<i64>>>()
            .ok_or("a case value that is not an integer")?;
        attrs.set("cases", MlirAttr::DenseI64(numbers));
        return Ok(());
    }
    if name != "scf.parallel" && name != "scf.forall" {
        return Ok(());
    }
    // the induction variables are the arguments of the first block of the body
    let n = data
        .regions
        .first()
        .and_then(|&r| module.region(r).blocks.first().copied())
        .map_or(0, |b| module.block(b).args.len());
    let operands = data.operands.len();
    if name == "scf.forall" {
        // MLIR keeps a bound that is a number in `static…` and an operand as a placeholder there: every bound written as a value is one
        let dynamic = i64::MIN;
        if operands == 3 * n {
            attrs.set(
                "operandSegmentSizes",
                MlirAttr::DenseI32(vec![n as i32, n as i32, n as i32, 0]),
            );
            for key in ["staticLowerBound", "staticUpperBound", "staticStep"] {
                attrs.set(key, MlirAttr::DenseI64(vec![dynamic; n]));
            }
        } else if operands == n {
            // only the upper bounds are written: from 0 by 1
            attrs.set(
                "operandSegmentSizes",
                MlirAttr::DenseI32(vec![0, n as i32, 0, 0]),
            );
            attrs.set("staticLowerBound", MlirAttr::DenseI64(vec![0; n]));
            attrs.set("staticUpperBound", MlirAttr::DenseI64(vec![dynamic; n]));
            attrs.set("staticStep", MlirAttr::DenseI64(vec![1; n]));
        } else {
            return Err(format!(
                "a forall with {operands} operands and {n} induction variables"
            ));
        }
        return Ok(());
    }
    // lower bounds, upper bounds, steps, then the values to start the reductions from
    attrs.set(
        "operandSegmentSizes",
        MlirAttr::DenseI32(vec![
            n as i32,
            n as i32,
            n as i32,
            operands.saturating_sub(3 * n) as i32,
        ]),
    );
    Ok(())
}
