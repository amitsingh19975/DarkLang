//! Shared call-graph helpers over module symbols — used by both directions of
//! function reachability: dead-function elimination (backward from runtime
//! roots) and comptime marking (forward from `#const` seeds).
//!
//! "Edges" are `IrOperand::Global(@name)` references: a call's callee, or any
//! other `@`-reference. Granularity is the top-level function symbol.

use ahash::AHashSet;

use crate::old_parser::ir::{ids::OpId, module::IrModule, operand::IrOperand};
use crate::old_parser::op::OpFlags;
use dark_lang_common::index::Index;
use dark_lang_common::value_store::IdentifierId;

/// Collect every symbol name referenced by an operand subtree (`@name`).
pub(crate) fn collect_global_refs(operand: &IrOperand, out: &mut AHashSet<IdentifierId>) {
    match operand {
        IrOperand::Global(name) => {
            out.insert(*name);
        }
        IrOperand::BlockRef { args, .. } => {
            for a in args {
                collect_global_refs(a, out);
            }
        }
        _ => {}
    }
}

/// Top-level function symbols: module-body ops that are symbols (`@name`) but
/// not symbol *tables* (nested modules). Returns `(op, name)`.
pub fn top_level_functions(module: &IrModule) -> Vec<(OpId, IdentifierId)> {
    module
        .body_ops(module.root)
        .filter_map(|op| {
            let o = module.op(op);
            (o.flags.contains(OpFlags::IS_SYMBOL)
                && !o.flags.contains(OpFlags::IS_SYMBOL_TABLE)
                && o.sym_name.is_valid())
            .then_some((op, o.sym_name))
        })
        .collect()
}

/// All function names referenced anywhere inside `func_op`'s body subtree.
pub(crate) fn function_refs(module: &IrModule, func_op: OpId) -> AHashSet<IdentifierId> {
    let mut out = AHashSet::new();
    collect_op_refs(module, func_op, &mut out);
    out
}

/// Every op id in `func_op`'s body subtree (inclusive), in walk order.
pub(crate) fn function_ops(module: &IrModule, func_op: OpId) -> Vec<OpId> {
    let mut out = Vec::new();
    collect_subtree_ops(module, func_op, &mut out);
    out
}

fn collect_subtree_ops(module: &IrModule, op: OpId, out: &mut Vec<OpId>) {
    out.push(op);
    let regions: Vec<_> = module.op(op).regions.clone();
    for r in regions {
        let blocks: Vec<_> = module.region(r).blocks.clone();
        for b in blocks {
            let child_ops: Vec<OpId> = module.block_ops(b).collect();
            for child in child_ops {
                collect_subtree_ops(module, child, out);
            }
        }
    }
}

fn collect_op_refs(module: &IrModule, op: OpId, out: &mut AHashSet<IdentifierId>) {
    for operand in &module.op(op).operands {
        collect_global_refs(operand, out);
    }
    let regions: Vec<_> = module.op(op).regions.clone();
    for r in regions {
        let blocks: Vec<_> = module.region(r).blocks.clone();
        for b in blocks {
            let child_ops: Vec<OpId> = module.block_ops(b).collect();
            for child in child_ops {
                collect_op_refs(module, child, out);
            }
        }
    }
}
