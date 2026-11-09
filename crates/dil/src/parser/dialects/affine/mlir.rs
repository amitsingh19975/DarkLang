//! `affine` for MLIR: a loop's bounds are maps with the operands they apply to. A constant bound is the map `() -> (N)`, and a bound that is
//! a value is the identity on one dimension, `(d0) -> (d0)` (a symbol is a valid dimension too, so it needs no telling apart).

use crate::parser::{
    dialects::affine::AffineStore,
    ir::{
        context::Context,
        ids::OpId,
        mlir::{MlirAttr, MlirAttrs},
        module::Module,
    },
};

pub(super) fn attrs(
    ctx: &Context,
    module: &Module,
    op: OpId,
    attrs: &mut MlirAttrs,
) -> Result<(), String> {
    if module.get_string(module.op(op).name) != "affine.for" {
        return Ok(());
    }
    let store = ctx.extension::<AffineStore>();
    let bound = |attrs: &mut MlirAttrs, key: &str| -> Result<(MlirAttr, i32), String> {
        Ok(match attrs.take(key) {
            Some(value) => {
                let n = value
                    .as_int(ctx, module)
                    .ok_or_else(|| format!("`{key}` is not an integer"))?;
                let map = store
                    .make_map(0, 0, [store.constant(n)])
                    .map_err(|e| format!("{e:?}"))?;
                (MlirAttr::AffineMap(map), 0)
            }
            None => (MlirAttr::AffineMap(store.identity_map(1)), 1),
        })
    };
    let (lower, lower_operands) = bound(attrs, "lower_bound")?;
    let (upper, upper_operands) = bound(attrs, "upper_bound")?;
    attrs.set("lowerBoundMap", lower);
    attrs.set("upperBoundMap", upper);
    attrs.set(
        "operandSegmentSizes",
        MlirAttr::DenseI32(vec![lower_operands, upper_operands, 0]),
    );
    Ok(())
}
