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
        context::Context,
        flags::OpFlags,
        ids::{OpId, RegionId},
        loc::TokenSpanIndex,
        module::Module,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Pass, PassCx, PassResult},
    passes::simplify_cfg::{CHECK_GUARDS, simplify_region},
};

#[derive(Clone, Default)]
pub struct StripChecksPass {
    /// Whether the `safetyCheck` ones go too.
    pub safety: bool,
    /// Whether the `debugCheck` ones stay.
    pub keep_debug: bool,
    /// Whether contracts go: what is tagged `contractCheck`, and every region a loop's header checks in (`loopChecks`).
    pub contracts: bool,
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
                !self.keep_debug && has("debugCheck") || self.safety && has("safetyCheck") || self.contracts && has("contractCheck")
            })
            .map(|op| (op, module.get_string(module.op(op).name).to_owned()))
            .collect();
        let loops: Vec<OpId> = if self.contracts { loop_check_regions(module, ctx, target) } else { Vec::new() };
        if tagged.is_empty() && loops.is_empty() {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let mut editor = cx.edit()?;
        // the function bodies that lose a check, and may have blocks and regions left with nothing to hold
        let mut bodies = ahash::AHashSet::new();
        for op in loops {
            bodies.extend(body_of(editor.module(), op));
            editor.erase_op(op);
        }
        for (op, name) in tagged {
            // (what was inside a loop's checks went with them)
            if !editor.module().op(op).parent.is_valid() {
                continue;
            }
            if name == "cf.assert" {
                bodies.extend(body_of(editor.module(), op));
                erase_with_inputs(&mut editor, op);
            } else if name == "arith.constant" {
                let off = ctx.intern_attr(AttrValue::Bool(false, TokenSpanIndex::INVALID));
                editor.set_attr(ctx, op, "value", off);
                // (no longer a guard yet to be decided: the branch on it folds)
                for tag in CHECK_GUARDS {
                    editor.remove_attr(ctx, op, tag);
                }
                bodies.extend(body_of(editor.module(), op));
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

/// The regions under `target` that a loop's header checks its `invariant`, `decreases` and `increases` in.
fn loop_check_regions(module: &Module, ctx: &Context, target: OpId) -> Vec<OpId> {
    let marked = |op: OpId| {
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(op).attrs) else { return false };
        items.iter().any(|(k, _)| module.get_string(*k) == "loopChecks")
    };
    ops_under(module, target)
        .into_iter()
        .filter(|&op| module.get_string(module.op(op).name) == "scf.execute_region")
        .filter(|&op| {
            let first = module.op(op).regions.first().and_then(|&r| module.region(r).blocks.first()).and_then(|&b| module.block_ops(b).next());
            first.is_some_and(marked)
        })
        .collect()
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
