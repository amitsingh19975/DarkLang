//! `strip-checks`: takes out the checks that were emitted only for `verify-contracts` to prove, in a build that leaves them out.
//!
//! A front end tags them: `debugCheck` (overflow and the like) on a `cf.assert` or on an op whose `overflowFlags` claim what the
//! assert checked, `safetyCheck` on an assertion that safety checks keep. Each tagged assert goes, and each tagged op loses its
//! flags, so what is left is what the build would have had without them: a function nothing proves must not be told that it cannot
//! overflow. A tagged `arith.constant true` guards an `assert` the build leaves out, condition and all: it becomes `false`, so
//! the condition, which may call things, never runs. What only fed a removed assert goes with it, so a later pass that weighs a
//! function by its ops (inlining, `hl-egraph` costs) sees what the build will really run.

use crate::parser::{
    ir::{
        attr::AttrValue,
        flags::OpFlags,
        ids::{OpId, RegionId},
        loc::TokenSpanIndex,
        module::Module,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Pass, PassCx, PassResult},
    passes::simplify_cfg::simplify_region,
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
        let tagged: Vec<(OpId, String)> = ops_under(module, target)
            .into_iter()
            .filter(|&op| {
                let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else { return false };
                let has = |key: &str| items.iter().any(|(k, _)| module.get_string(*k) == key);
                has("debugCheck") || self.safety && has("safetyCheck")
            })
            .map(|op| (op, module.get_string(module.op(op).name).to_owned()))
            .collect();
        if tagged.is_empty() {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut editor = cx.edit()?;
        // the function bodies that lose a check, and may have blocks and regions left with nothing to hold
        let mut bodies = ahash::AHashSet::new();
        for (op, name) in tagged {
            if name == "cf.assert" {
                bodies.extend(body_of(editor.module(), op));
                erase_with_inputs(&mut editor, op);
            } else if name == "arith.constant" {
                let off = ctx.intern_attr(AttrValue::Bool(false, TokenSpanIndex::INVALID));
                editor.set_attr(ctx, op, "value", off);
            } else {
                editor.remove_attr(ctx, op, "overflowFlags");
                editor.remove_attr(ctx, op, "debugCheck");
            }
        }
        for region in bodies {
            simplify_region(&mut editor, &ctx, region);
        }
        Ok(())
    }
}

/// The body of the function `op` is in: the nearest region around it that is one.
fn body_of(module: &Module, op: OpId) -> Option<RegionId> {
    let mut op = op;
    loop {
        let block = module.op(op).parent;
        if !block.is_valid() {
            return None;
        }
        let region = module.block(block).parent;
        op = module.region(region).parent;
        if !op.is_valid() {
            return None;
        }
        // the op that has a symbol is the function
        if module.op(op).flags.intersects(OpFlags::SYMBOL) {
            return Some(region);
        }
    }
}

/// Erases the assert `op`, and then every op whose results nothing reads any more.
pub(crate) fn erase_with_inputs(editor: &mut Editor<'_>, op: OpId) {
    let mut work = vec![op];
    let mut first = true;
    // an input read twice is queued twice
    let mut erased = ahash::AHashSet::new();
    while let Some(op) = work.pop() {
        if erased.contains(&op) {
            continue;
        }
        let module = editor.module();
        let o = module.op(op);
        let dead = !o.flags.has_side_effects()
            && !o.flags.intersects(OpFlags::TERMINATOR | OpFlags::SYMBOL | OpFlags::SYMBOL_TABLE)
            && !o.results.is_empty()
            && o.results.iter().all(|(r, _)| editor.uses().uses_of(*r).is_empty());
        if !(first || dead) {
            continue;
        }
        first = false;
        for operand in &o.operands {
            if let ValueDef::OpResult { op: def } = module.value(operand.value).def {
                work.push(def);
            }
        }
        erased.insert(op);
        editor.erase_op(op);
    }
}
