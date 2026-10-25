//! Dead-function elimination — call-graph reachability over module symbols.
//!
//! Distinct from the op-level [`eliminate_dead_code`](super::dce): that sweeps
//! dead *values* inside a block; this sweeps whole *functions* nothing reaches.
//! It's what makes the comptime model's coexisting versions self-clean — when
//! `@add` is only ever called at comptime, its binary clone has no runtime caller
//! and is removed, leaving just `@add_comptime`.
//!
//! Algorithm: mark-and-sweep, iterated to fixpoint. A top-level function symbol
//! is *referenced* if some op mentions its name via `IrOperand::Global`. Any
//! non-root function with zero references is erased — which drops the `Global`s
//! in its body, so its now-unreferenced callees die on the next round.
//!
//! `roots` are the symbols to keep regardless (entry points / exports). Without
//! them every function looks dead.

use ahash::AHashSet;

use crate::old_parser::ir::{
    ids::{OpId, RegionId, ValueId},
    module::IrModule,
};
use dark_lang_common::value_store::IdentifierId;

use super::callgraph::{collect_global_refs, top_level_functions};

/// Gather every op / region / block / value id under `op` (inclusive), so the
/// whole function subtree can be freed in one sweep.
fn collect_subtree(
    module: &IrModule,
    op: OpId,
    ops: &mut Vec<OpId>,
    regions: &mut Vec<RegionId>,
    blocks: &mut Vec<crate::old_parser::ir::ids::BlockId>,
    values: &mut Vec<ValueId>,
) {
    ops.push(op);
    for &r in &module.op(op).results {
        values.push(r);
    }
    let region_ids: Vec<RegionId> = module.op(op).regions.clone();
    for r in region_ids {
        regions.push(r);
        let block_ids = module.region(r).blocks.clone();
        for b in block_ids {
            blocks.push(b);
            for &a in &module.block(b).args {
                values.push(a);
            }
            let child_ops: Vec<OpId> = module.block_ops(b).collect();
            for child in child_ops {
                collect_subtree(module, child, ops, regions, blocks, values);
            }
        }
    }
}

/// Erase a whole function: unlink its defining op, then free every op / block /
/// region / value it owned. (Interned `FuncInfo` in `module.funcs` is left —
/// that store is append-only and the orphan is harmless.)
fn erase_function(module: &mut IrModule, func_op: OpId) {
    let mut ops = Vec::new();
    let mut regions = Vec::new();
    let mut blocks = Vec::new();
    let mut values = Vec::new();
    collect_subtree(
        module,
        func_op,
        &mut ops,
        &mut regions,
        &mut blocks,
        &mut values,
    );

    // Detach the function op from the module body before freeing.
    module.unlink_op(func_op);

    for v in values {
        module.values.remove(v);
    }
    for b in blocks {
        module.blocks.remove(b);
    }
    for r in regions {
        module.regions.remove(r);
    }
    for o in ops {
        module.ops.remove(o);
    }
}

/// Erase every top-level function not reachable from `roots`. Iterates to
/// fixpoint so a function that only outlived its sole caller dies too. Returns
/// the count erased.
pub fn eliminate_dead_functions(module: &mut IrModule, roots: &[&str]) -> usize {
    let mut removed = 0;
    loop {
        // Names referenced anywhere in the module via `@name`.
        let mut referenced: AHashSet<IdentifierId> = AHashSet::new();
        for (_, op) in module.ops.iter() {
            for operand in &op.operands {
                collect_global_refs(operand, &mut referenced);
            }
        }

        // Dead = a top-level function neither referenced nor a declared root.
        let dead: Vec<OpId> = top_level_functions(module)
            .into_iter()
            .filter(|&(_, name)| {
                !referenced.contains(&name) && !roots.contains(&module.get_ident(name))
            })
            .map(|(op, _)| op)
            .collect();

        if dead.is_empty() {
            break;
        }
        for op in dead {
            erase_function(module, op);
            removed += 1;
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::compile;

    fn has_func(module: &IrModule, name: &str) -> bool {
        top_level_functions(module)
            .iter()
            .any(|&(_, n)| module.get_ident(n) == name)
    }

    #[test]
    fn removes_uncalled_non_root() {
        let mut r = compile(
            r#"
            func.def @main() -> !i32 {
                ^entry:
                    %v = func.call @used() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @used() -> !i32 {
                ^entry:
                    %c = arith.const 1 : !i32;
                    ctrl.ret %c : !i32;
            }
            func.def @dead() -> !i32 {
                ^entry:
                    %c = arith.const 9 : !i32;
                    ctrl.ret %c : !i32;
            }
            "#,
        )
        .expect("parse ok");

        let removed = eliminate_dead_functions(&mut r.module, &["main"]);
        assert_eq!(removed, 1);
        assert!(has_func(&r.module, "main"));
        assert!(has_func(&r.module, "used"));
        assert!(!has_func(&r.module, "dead"), "@dead removed");
    }

    #[test]
    fn cascades_transitively() {
        // @main is root; @orphan is reached only by @dead. Erasing @dead drops
        // its call to @orphan, so @orphan dies on the next round.
        let mut r = compile(
            r#"
            func.def @main() -> !i32 {
                ^entry:
                    %c = arith.const 0 : !i32;
                    ctrl.ret %c : !i32;
            }
            func.def @dead() -> !i32 {
                ^entry:
                    %v = func.call @orphan() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @orphan() -> !i32 {
                ^entry:
                    %c = arith.const 7 : !i32;
                    ctrl.ret %c : !i32;
            }
            "#,
        )
        .expect("parse ok");

        let removed = eliminate_dead_functions(&mut r.module, &["main"]);
        assert_eq!(removed, 2, "@dead then @orphan");
        assert!(has_func(&r.module, "main"));
        assert!(!has_func(&r.module, "dead"));
        assert!(!has_func(&r.module, "orphan"));
    }

    #[test]
    fn keeps_everything_reachable() {
        let mut r = compile(
            r#"
            func.def @main() -> !i32 {
                ^entry:
                    %v = func.call @a() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @a() -> !i32 {
                ^entry:
                    %v = func.call @b() : () -> !i32;
                    ctrl.ret %v : !i32;
            }
            func.def @b() -> !i32 {
                ^entry:
                    %c = arith.const 1 : !i32;
                    ctrl.ret %c : !i32;
            }
            "#,
        )
        .expect("parse ok");

        let removed = eliminate_dead_functions(&mut r.module, &["main"]);
        assert_eq!(removed, 0);
        assert!(has_func(&r.module, "a"));
        assert!(has_func(&r.module, "b"));
    }

    #[test]
    fn no_roots_removes_all() {
        let mut r = compile(
            r#"
            func.def @lonely() -> !i32 {
                ^entry:
                    %c = arith.const 1 : !i32;
                    ctrl.ret %c : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let removed = eliminate_dead_functions(&mut r.module, &[]);
        assert_eq!(removed, 1);
        assert!(!has_func(&r.module, "lonely"));
    }
}
