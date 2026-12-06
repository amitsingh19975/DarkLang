//! `target-eval`: a `target.if` is replaced by the body of the arm its target takes, and a function
//! whose `target` attribute does not hold for it is removed.

use dark_lang_adt::sync_bump::ArenaVec;

use crate::parser::{
    dialects::target::{answer_dict, answer_if, target_attribute},
    rewrite::{GreedyConfig, PatternPass, PatternSet, no_match},
};

/// Resolves each answerable `target.if`. A query that cannot be answered (an unknown key) stays,
/// for the dialect verifier to report. A `func.func` with `attributes {target = {...}}` is erased
/// when the target does not satisfy it.
pub fn target_eval() -> PatternPass {
    let mut patterns = PatternSet::new();
    add_patterns(&mut patterns);
    // `layout.size_of` and the rest of its family are queries of the target too: each becomes an `arith.constant` (what the VM
    // runs and what `simplify` folds further), once its type is concrete
    crate::parser::dialects::aggregate::add_layout_patterns(&mut patterns);
    // only the queries: what else is dead is for the passes that follow
    PatternPass::new("target-eval", patterns).with_config(GreedyConfig {
        erase_trivially_dead: false,
        reseed: false,
        ..GreedyConfig::default()
    })
}

/// The patterns of [`target_eval`], for a pass that runs them together with others.
pub(super) fn add_patterns(patterns: &mut PatternSet) {
    // the arm the target takes replaces the `target.if`; the others go with it
    patterns.on("target.if").named("target-if").run(|rw, op| {
        // inside a kernel the arm is chosen when it is launched, against the device it runs on (`vm::gpu`)
        if inside_launch(rw.module(), op) {
            return no_match();
        }
        let arm = answer_if(rw.module(), rw.ctx(), op, &rw.module().target).ok()?;
        let scratch = rw.scratch();
        let regions = ArenaVec::from_slice_in(&rw.module().op(op).regions, scratch);
        let Some(&region) = regions.get(arm) else {
            return rw.erase(op);
        };

        // one block, ending in its `target.yield`, taking no arguments: anything else is not ours
        let module = rw.module();
        let [block] = module.region(region).blocks.as_slice() else {
            return no_match();
        };
        if !module.block(*block).args.is_empty() {
            return no_match();
        }
        let mut ops = ArenaVec::new_in(scratch);
        ops.extend(module.block_ops(*block));
        let terminator = ops.pop()?;
        if module.get_string(module.op(terminator).name) != "target.yield" {
            return no_match();
        }
        for &inner in ops.as_slice() {
            rw.move_before(inner, op)?;
        }
        rw.erase(op)
    });
    patterns
        .on("func.func")
        .named("function-target")
        .filter(|m, op| target_attribute(m.module, m.ctx, op).is_some())
        .run(|rw, op| {
            let dict = target_attribute(rw.module(), rw.ctx(), op)?;
            // a function that does not apply to this target is gone before anything looks at its body
            if answer_dict(rw.module(), rw.ctx(), dict, &rw.module().target).ok()? {
                return None;
            }
            rw.erase(op)
        });
}

/// Whether `op` is somewhere inside the body of a `gpu.launch`.
pub fn inside_launch(module: &crate::parser::ir::module::Module, op: crate::parser::ir::ids::OpId) -> bool {
    let mut at = op;
    loop {
        let block = module.op(at).parent;
        if !block.is_valid() {
            return false;
        }
        let owner = module.region(module.block(block).parent).parent;
        if !owner.is_valid() {
            return false;
        }
        if module.get_string(module.op(owner).name) == "gpu.launch" {
            return true;
        }
        at = owner;
    }
}
