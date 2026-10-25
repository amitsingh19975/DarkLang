//! Shared helpers for verifying aggregate (struct/union) accessor ops.

use crate::old_parser::ir::{
    attr::{IrAttrKey, IrAttrValue},
    block::IrAggregateDef,
    context::Context,
    ids::{AttrId, TypeId},
    module::IrModule,
    types::IrType,
};

/// Resolve a `TypeId` to its nominal aggregate definition, if it is one.
pub fn aggregate_def<'m>(
    ctx: &Context,
    module: &'m IrModule,
    tid: TypeId,
) -> Option<&'m IrAggregateDef> {
    match ctx.get_type(tid)? {
        IrType::Aggregate(aid) => Some(module.aggregate_info(*aid)),
        _ => None,
    }
}

/// Read the `field = "name"` attribute off an op's attr dict (span-agnostic —
/// matches the `field` ident key, returns the string value).
pub fn field_attr_name(ctx: &Context, module: &IrModule, attrs: AttrId) -> Option<&'static str> {
    let field_key = module.intern_ident("field");
    let dict = ctx.get_attr(attrs)?;
    for (k, v) in dict.iter() {
        if let (IrAttrKey::Ident(id, _), IrAttrValue::Str(sid, _)) = (k, v) {
            if *id == field_key {
                return Some(module.get_string(*sid));
            }
        }
    }
    None
}
