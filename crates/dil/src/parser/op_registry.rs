use std::sync::OnceLock;

use parking_lot::RwLock;

use super::op::{ArcDialect, DialectRegistry};

static GLOBAL_REGISTRY: OnceLock<RwLock<DialectRegistry>> = OnceLock::new();

pub fn global_registry() -> &'static RwLock<DialectRegistry> {
    GLOBAL_REGISTRY.get_or_init(|| RwLock::new(DialectRegistry::new()))
}

pub fn register_global(handler: ArcDialect) {
    global_registry().write().register(handler);
}

pub fn try_register_global(handler: ArcDialect) -> bool {
    if GLOBAL_REGISTRY.get().is_some() {
        return false;
    }
    global_registry().write().register(handler);
    true
}

#[macro_export]
macro_rules! register_dialect {
    ($dialect:ty) => {
        const _: () = {
            #[::ctor::ctor(unsafe)]
            fn __register_dialect() {
                $crate::parser::op_registry::register_global(::std::sync::Arc::new(
                    <$dialect>::default(),
                )
                    as $crate::parser::op::ArcDialect);
            }
        };
    };
}
