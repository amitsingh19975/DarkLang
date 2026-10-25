use std::sync::Arc;

use reg::DialectRegistry;

use reg::ArcDialect;

use crate::parser::dialects::{
    affine::AffineDialect, asm::AsmDialect, builtin::BuiltinDialect,
};

use super::context::Context;

pub mod dialect;
pub mod ids;
pub mod match_rule;
pub mod reg;

pub fn builtins() -> Vec<ArcDialect> {
    vec![
        Arc::new(BuiltinDialect),
        Arc::new(AffineDialect),
        Arc::new(AsmDialect),
    ]
}

pub fn register_builtins(registery: &mut DialectRegistry, ctx: &Context) {
    let tmp = builtins();
    tmp.iter().for_each(|d| d.init_store(ctx));

    registery.register_all(tmp);
}
