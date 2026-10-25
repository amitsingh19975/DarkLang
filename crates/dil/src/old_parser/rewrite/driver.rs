//! Greedy pattern-rewrite driver — applies a `PatternSet` to fixpoint.
//!
//! Worklist loop: pop an op, fold it away if trivially dead, else try the
//! candidate patterns (benefit order) and apply the first that reports
//! `Changed`. Every rewrite goes through the `Rewriter`, which re-enqueues the
//! ops it touches (replaced values' users, erased ops' operand-defs), so the
//! loop naturally chases the change front until nothing else fires.
//!
//! A `max_rewrites` fuel cap guards against non-converging pattern sets (two
//! patterns undoing each other); hitting it sets `converged = false` rather than
//! looping forever.

use crate::old_parser::ir::module::IrModule;

use super::pattern::{PatternResult, PatternSet};
use super::rewriter::Rewriter;

/// Knobs for the greedy driver.
pub struct GreedyConfig {
    /// Stop after this many successful rewrites (non-convergence guard).
    pub max_rewrites: usize,
    /// Also erase trivially-dead ops encountered during the walk.
    pub fold_dead: bool,
}

impl Default for GreedyConfig {
    fn default() -> Self {
        Self {
            max_rewrites: 100_000,
            fold_dead: true,
        }
    }
}

/// What the driver did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreedyStats {
    /// Pattern applications that returned `Changed`.
    pub rewrites: usize,
    /// Ops erased (DCE + pattern-driven).
    pub erased: usize,
    /// `false` if the fuel cap was hit before the worklist drained.
    pub converged: bool,
}

/// Apply `patterns` greedily over `module` until fixpoint (or fuel runs out).
pub fn apply_patterns_greedily(
    module: &mut IrModule,
    patterns: &PatternSet,
    config: GreedyConfig,
) -> GreedyStats {
    let mut rw = Rewriter::new(module);
    rw.enqueue_all();

    let mut rewrites = 0usize;
    let mut converged = true;

    while let Some(op) = rw.next() {
        if !rw.is_live(op) {
            continue;
        }

        // Cheap win first: drop dead ops, freeing their operands for more DCE.
        if config.fold_dead && rw.is_trivially_dead(op) {
            rw.erase_op(op);
            continue;
        }

        // Op name (interned 'static) + flags into locals, dropping the borrow
        // before handing `&mut rw` to a pattern.
        let (name, flags) = {
            let o = rw.op(op);
            (rw.module().get_string(o.op_name), o.flags)
        };

        let mut applied = false;
        for pat in patterns.candidates(name, flags) {
            if pat.match_and_rewrite(op, &mut rw) == PatternResult::Changed {
                rewrites += 1;
                applied = true;
                break;
            }
        }

        if applied {
            if rewrites >= config.max_rewrites {
                converged = false;
                break;
            }
            // The op may still match another pattern — revisit if it survived.
            if rw.is_live(op) {
                rw.enqueue(op);
            }
        }
    }

    GreedyStats {
        rewrites,
        erased: rw.erased_count(),
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::old_parser::ir::ids::OpId;
    use crate::old_parser::ir::operand::IrOperand;
    use crate::old_parser::rewrite::pattern::{PatternRoot, RewritePattern};
    use crate::testing::compile;

    /// Test fixture: rewrite `arith.addi %a, %b -> %r` into just `%a` — i.e.
    /// `replace_op(addi, [%a])`. Not arithmetic truth; it exercises exactly the
    /// shape a real fold uses (replace an op's result with an existing value).
    struct FoldAddiToFirst;

    impl RewritePattern for FoldAddiToFirst {
        fn root(&self) -> PatternRoot {
            PatternRoot::Exact("arith.addi")
        }
        fn match_and_rewrite(&self, op: OpId, rw: &mut Rewriter) -> PatternResult {
            let o = rw.op(op);
            if o.results.len() != 1 {
                return PatternResult::NoMatch;
            }
            let first = match o.operands.first() {
                Some(IrOperand::Ssa(v)) => *v,
                _ => return PatternResult::NoMatch,
            };
            rw.replace_op(op, &[first]);
            PatternResult::Changed
        }
    }

    fn count_named(m: &IrModule, name: &str) -> usize {
        m.ops
            .iter()
            .filter(|(_, o)| m.get_string(o.op_name) == name)
            .count()
    }

    #[test]
    fn empty_set_converges_noop() {
        let mut r = compile(
            r#"
            func.def @f(%a : !i32) -> !i32 {
                ^entry:
                    ctrl.ret %a : !i32;
            }
            "#,
        )
        .expect("parse ok");
        let set = PatternSet::new();
        let stats = apply_patterns_greedily(&mut r.module, &set, GreedyConfig::default());
        assert_eq!(stats.rewrites, 0);
        assert!(stats.converged);
    }

    #[test]
    fn fold_pattern_fires_and_reaches_fixpoint() {
        let mut r = compile(
            r#"
            func.def @f(%a : !i32, %b : !i32) -> !i32 {
                ^entry:
                    %r = arith.addi %a, %b : !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");

        let mut set = PatternSet::new();
        set.add(Box::new(FoldAddiToFirst));
        let stats = apply_patterns_greedily(&mut r.module, &set, GreedyConfig::default());

        assert!(stats.converged);
        assert_eq!(stats.rewrites, 1, "the one addi folds");
        assert_eq!(count_named(&r.module, "arith.addi"), 0, "addi erased");

        // The ret now consumes %a directly (RAUW %r -> %a).
        let ret = r
            .module
            .ops
            .iter()
            .find(|(_, o)| r.module.get_string(o.op_name) == "ctrl.ret")
            .map(|(id, _)| id)
            .unwrap();
        let a = r
            .module
            .values
            .iter()
            .find(|(_, v)| r.module.get_ident(v.name) == "a")
            .map(|(id, _)| id)
            .unwrap();
        let uses_a =
            matches!(r.module.op(ret).operands.first(), Some(IrOperand::Ssa(v)) if *v == a);
        assert!(uses_a, "ret should now read %a");
    }

    #[test]
    fn fold_then_dce_cascades() {
        // %t feeds only the addi. Folding addi -> %a drops %t's use; with
        // fold_dead on, the now-dead %t const is swept too.
        let mut r = compile(
            r#"
            func.def @f(%a : !i32) -> !i32 {
                ^entry:
                    %t = arith.const 5 : !i32;
                    %r = arith.addi %a, %t : !i32;
                    ctrl.ret %r : !i32;
            }
            "#,
        )
        .expect("parse ok");

        let mut set = PatternSet::new();
        set.add(Box::new(FoldAddiToFirst));
        let stats = apply_patterns_greedily(&mut r.module, &set, GreedyConfig::default());

        assert!(stats.converged);
        assert_eq!(count_named(&r.module, "arith.addi"), 0);
        assert_eq!(
            count_named(&r.module, "arith.const"),
            0,
            "dead feeder swept"
        );
        assert!(stats.erased >= 2);
    }
}
