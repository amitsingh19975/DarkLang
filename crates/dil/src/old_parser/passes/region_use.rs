//! Shared check for SSA uses hiding inside nested regions.
//!
//! A function body's blocks are only its *own* control flow. An operation in
//! one of those blocks may own regions (`func.graph`, `func.closure`, a
//! structured-control op), and unless that region is `ISOLATED_FROM_ABOVE` the
//! operations inside it can freely reference values defined outside.
//!
//! [`Module::block_ops`] does not recurse, so a pass that reasons about "every
//! use of this value" by walking blocks alone will silently miss those. For a
//! memory-promotion pass that is not conservative, it is **unsound** — the pass
//! concludes a pointer is unused or non-escaping when it is neither.
//!
//! Promotion passes use this to reject such a value outright. Renaming a use
//! inside a nested region would need that region's own dominance story (a graph
//! region has none at all), so refusing is both correct and the only thing that
//! is cheap.

use crate::parser::{
    ir::{
        ids::{BlockId, OpId, ValueId},
        module::Module,
    },
    rewrite::use_def::for_each_ssa_use,
};

/// Whether `value` is used anywhere inside a region nested under `blocks`.
///
/// Uses in `blocks` themselves are not counted — those are the ones the caller
/// can see and handle.
pub(super) fn used_in_nested_region(
    module: &Module,
    blocks: &[BlockId],
    value: ValueId,
) -> bool {
    blocks
        .iter()
        .flat_map(|&block| module.block_ops(block))
        .any(|op| uses_value_within(module, op, value))
}

/// Whether any operation *inside* `op`'s regions uses `value`, at any depth.
fn uses_value_within(module: &Module, op: OpId, value: ValueId) -> bool {
    module.op(op).regions.iter().any(|&region| {
        module.region(region).blocks.iter().any(|&block| {
            module
                .block_ops(block)
                .any(|inner| uses_value(module, inner, value) || uses_value_within(module, inner, value))
        })
    })
}

fn uses_value(module: &Module, op: OpId, value: ValueId) -> bool {
    let mut found = false;
    for operand in &module.op(op).operands {
        for_each_ssa_use(operand, &mut |used| {
            if used == value {
                found = true;
            }
        });
    }
    found
}
