//! Built-in dialects — the op plugins.
//!
//! Each submodule is ONE dialect: a zero-sized struct implementing
//! [`IrDialect`](crate::parser::dialect::IrDialect) (metadata + dispatch rules)
//! and [`IrCstParser`](crate::parser::cst::dialect::IrCstParser) (the op-body
//! parse hook). A dialect owns a namespace of ops (`arith.*`) via its
//! `match_rules`, and parses each op by composing the shared Layer-1 grammar
//! vocabulary in [`crate::parser::cst::grammar`].
//!
//! ## Adding a dialect
//! 1. `dialects/<name>/mod.rs` — the `<Name>Dialect` struct + the two impls.
//! 2. `dialects/<name>/ops.rs` — the op enum (`<Name>Op`), `parse(name)`, per-op
//!    flags, and the `VALID_OPS` list for did-you-mean.
//! 3. list it here in [`builtins`].
//!
//! Built-ins register into the parser's registry at parse time (see
//! `parse_module`); source-declared `dialect @foo { … }` blocks register into the
//! same local registry, so both are found by `resolve_dialect`.

use std::sync::Arc;

use crate::parser::dialect_reg::{ArcDialect, DialectRegistry};

pub(crate) mod aggregate;
pub(crate) mod arith;
pub(crate) mod ctrl;
pub(crate) mod func;
pub(crate) mod mem;
pub(crate) mod scf;

/// Every built-in dialect, in registration order.
pub fn builtins() -> Vec<ArcDialect> {
    vec![
        Arc::new(arith::ArithDialect),
        Arc::new(func::FuncDialect),
        Arc::new(ctrl::CtrlDialect),
        Arc::new(mem::MemDialect),
        Arc::new(aggregate::AggregateDialect),
        Arc::new(scf::ScfDialect),
    ]
}

/// Register all built-in dialects into `registry`.
pub fn register_builtins(registry: &mut DialectRegistry) {
    registry.register_all(builtins());
}
