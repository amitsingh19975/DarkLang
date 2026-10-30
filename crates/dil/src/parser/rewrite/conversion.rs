//! Conversion: rewrite until a set of ops is gone.
//!
//! The greedy driver runs patterns to a fixpoint and is happy to stop whenever none applies.
//! A lowering has a goal instead: *no op of the source dialect is left*. A [`ConversionTarget`]
//! says which ops are illegal, [`apply_conversion`] runs the patterns once over the IR (no folding,
//! no dead-code cleanup: that is for the passes around it), and every illegal op that remains is
//! an error, so a missing pattern is reported where it matters instead of failing later in a
//! backend.

use crate::parser::{
    ir::{ids::OpId, walk::ops_under},
    pass::{PassCx, PassFailure, PassResult},
    rewrite::{
        driver::{GreedyConfig, apply_patterns_greedily},
        set::PatternSet,
    },
};
use dark_lang_diagnostics::errors::diganostic_error::NoLowering;

/// Which ops must be gone when a conversion ends.
#[derive(Debug, Default, Clone)]
pub struct ConversionTarget {
    illegal_dialects: Vec<String>,
    illegal_ops: Vec<String>,
    legal_ops: Vec<String>,
    /// Named in the error: what the ops were being lowered to.
    to: String,
}

impl ConversionTarget {
    pub fn new(to: &str) -> Self {
        ConversionTarget {
            to: to.to_owned(),
            ..Default::default()
        }
    }

    /// Every op of `dialect` (`"scf"`) must be gone.
    pub fn illegal_dialect(mut self, dialect: &str) -> Self {
        self.illegal_dialects.push(dialect.to_owned());
        self
    }

    pub fn illegal_op(mut self, op: &str) -> Self {
        self.illegal_ops.push(op.to_owned());
        self
    }

    /// An exception to `illegal_dialect`.
    pub fn legal_op(mut self, op: &str) -> Self {
        self.legal_ops.push(op.to_owned());
        self
    }

    pub fn is_illegal(&self, name: &str) -> bool {
        if self.legal_ops.iter().any(|o| o == name) {
            return false;
        }
        if self.illegal_ops.iter().any(|o| o == name) {
            return true;
        }
        let dialect = name.split('.').next().unwrap_or(name);
        self.illegal_dialects.iter().any(|d| d == dialect)
    }
}

/// What a conversion did.
#[derive(Debug, Clone, Default)]
pub struct ConversionResult {
    pub applications: usize,
    /// Illegal ops left over.
    pub remaining: usize,
}

/// Applies `patterns` under `root` once, with no folding and no cleanup, and returns how many
/// applied. What `target` calls illegal may well be left (a step of a lowering that goes on).
pub fn apply_patterns_once(
    cx: &mut PassCx<'_>,
    root: OpId,
    patterns: PatternSet,
) -> PassResult<usize> {
    let frozen = patterns.freeze(cx.module());
    let config = GreedyConfig {
        fold: false,
        erase_trivially_dead: false,
        reseed: false,
        ..GreedyConfig::default()
    };
    Ok(apply_patterns_greedily(cx, root, &frozen, None, &config)?.applications)
}

/// Reports (`E161`) every op under `root` that `target` calls illegal, and returns how many.
pub fn report_illegal(cx: &PassCx<'_>, root: OpId, target: &ConversionTarget) -> usize {
    let module = cx.module();
    let left: Vec<(OpId, &'static str)> = ops_under(module, root)
        .into_iter()
        .filter_map(|op| {
            let name = module.get_string(module.op(op).name);
            target.is_illegal(name).then_some((op, name))
        })
        .collect();
    for &(op, name) in &left {
        cx.diagnostics()
            .error_at(op, NoLowering::diag(name, &target.to));
    }
    left.len()
}

/// Applies `patterns` under `root` and reports every op `target` calls illegal that is still
/// there. Fails if there is one.
pub fn apply_conversion(
    cx: &mut PassCx<'_>,
    root: OpId,
    target: &ConversionTarget,
    patterns: PatternSet,
) -> PassResult<ConversionResult> {
    let applications = apply_patterns_once(cx, root, patterns)?;
    let remaining = report_illegal(cx, root, target);
    let result = ConversionResult {
        applications,
        remaining,
    };
    if remaining == 0 {
        Ok(result)
    } else {
        Err(PassFailure)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dialect_is_illegal_except_for_the_ops_made_legal() {
        let target = ConversionTarget::new("cf")
            .illegal_dialect("scf")
            .legal_op("scf.keep");
        assert!(target.is_illegal("scf.for"));
        assert!(!target.is_illegal("scf.keep"));
        assert!(!target.is_illegal("cf.br"));
    }
}
