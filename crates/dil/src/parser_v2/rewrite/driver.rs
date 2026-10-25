use super::{PatternSet, RewriteFailure, RewriteResult, Rewriter};

#[derive(Debug, Clone, Copy)]
pub struct GreedyConfig {
    pub max_rewrites: usize,
    pub erase_dead_ops: bool,
}

impl Default for GreedyConfig {
    fn default() -> Self {
        Self {
            max_rewrites: 100_000,
            erase_dead_ops: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreedyStats {
    pub rewrites: usize,
    pub erased: usize,
    pub converged: bool,
}

/// Apply infrastructure patterns to a fixed point. Concrete transformations
/// remain in dialect or pass modules and only register into `patterns`.
pub fn apply_patterns_greedily(
    rewriter: &mut Rewriter<'_>,
    patterns: &PatternSet,
    config: GreedyConfig,
) -> Result<GreedyStats, RewriteFailure> {
    rewriter.enqueue_all();
    let mut rewrites = 0;
    let mut converged = true;
    let mut candidates: Vec<&dyn super::RewritePattern> = Vec::new();

    while let Some(op) = rewriter.next() {
        if !rewriter.is_live(op) {
            continue;
        }
        if config.erase_dead_ops && rewriter.is_trivially_dead(op) {
            rewriter.erase_op(op);
            continue;
        }

        // Gather candidates into the reused buffer. The op name is only borrowed
        // for this call and does not outlive it, so no owned copy is needed:
        // `candidates` borrows `patterns`, not the rewriter.
        {
            let operation = rewriter.op(op).expect("worklist contains a live operation");
            let name = rewriter.module().get_string(operation.op_name);
            patterns.collect_candidates(name, operation.flags, &mut candidates);
        }
        let mut changed = false;
        for pattern in &candidates {
            if pattern.match_and_rewrite(op, rewriter)? == RewriteResult::Changed {
                changed = true;
                break;
            }
        }

        if changed {
            rewrites += 1;
            if rewrites >= config.max_rewrites {
                converged = false;
                break;
            }
            if rewriter.is_live(op) {
                rewriter.enqueue(op);
            }
        }
    }

    Ok(GreedyStats {
        rewrites,
        erased: rewriter.erased_count(),
        converged,
    })
}
