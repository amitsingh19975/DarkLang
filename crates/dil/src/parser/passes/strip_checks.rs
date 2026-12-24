//! `strip-checks`: takes out the checks that were emitted only for `verify-contracts` to prove, in a build that leaves them out.
//!
//! A front end tags them: `debugCheck` (overflow and the like) on a `cf.assert` or on an op whose `overflowFlags` claim what the
//! assert checked, `safetyCheck` on an assertion that safety checks keep. Each tagged assert goes, and each tagged op loses its
//! flags, so what is left is what the build would have had without them: a function nothing proves must not be told that it cannot
//! overflow.

use crate::parser::{
    ir::{attr::AttrValue, ids::OpId, walk::ops_under},
    pass::{Pass, PassCx, PassResult},
};

#[derive(Clone, Default)]
pub struct StripChecksPass {
    /// Whether the `safetyCheck` ones go too; else only the `debugCheck` ones do.
    pub safety: bool,
}

impl Pass for StripChecksPass {
    fn name(&self) -> &'static str {
        "strip-checks"
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        let tagged: Vec<(OpId, bool)> = ops_under(module, target)
            .into_iter()
            .filter(|&op| {
                let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else { return false };
                let has = |key: &str| items.iter().any(|(k, _)| module.get_string(*k) == key);
                has("debugCheck") || self.safety && has("safetyCheck")
            })
            .map(|op| (op, module.get_string(module.op(op).name) == "cf.assert"))
            .collect();
        if tagged.is_empty() {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut editor = cx.edit()?;
        for (op, check) in tagged {
            if check {
                editor.erase_op(op);
            } else {
                editor.remove_attr(ctx, op, "overflowFlags");
                editor.remove_attr(ctx, op, "debugCheck");
            }
        }
        Ok(())
    }
}
