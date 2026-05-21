use std::sync::Arc;

use super::ir::context::Context;

pub(crate) mod affine;
pub(crate) mod arith;
pub(crate) mod coro;
pub(crate) mod ctrl;
pub(crate) mod mem;
pub(crate) mod own;

pub fn register_all_dialects(context: &Arc<Context>) {
    context.register_dialects(vec![
        Arc::new(affine::AffineDialect::default()),
        Arc::new(arith::ArithDialect::default()),
        Arc::new(coro::CoroDialect::default()),
        Arc::new(ctrl::CtrlDialect::default()),
        Arc::new(mem::MemDialect::default()),
        Arc::new(own::OwnDialect::default()),
    ]);
}
